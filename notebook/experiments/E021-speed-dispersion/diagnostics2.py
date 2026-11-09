"""E021 part A, second pass: the spread of speed *given that the bus moved*.

The one-step PIT in `diagnostics.py` shows a pile-up at low values; a stationary bus
is observed almost exactly (the position repeats), so the observation noise sigma
matters. Here, on E019's fixed validation sample, for each ping interval: the
observed and predicted probability of standing still (position change under 25 ft),
and the mean and sd of the speed conditional on having moved at least 100 ft,
observed against predicted (the same conditioning on both sides, so it is fair).

Also, from the saved `one_step_records.npz`: elements split by the *predicted* path
(not the observed outcome), and the spread calibration per group.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs.model.chain import FTPS_PER_MPH
from aaata_gtfs.model.data import TripObservations, make_batch
from aaata_gtfs.model.forward import ForwardModel, ParameterSource
from e021lib import add_setup_args, load_setup, validation_sample  # pyrefly: ignore[missing-import]

STILL_FT, MOVED_FT = 25.0, 100.0


@torch.no_grad()
def conditional_records(model: ForwardModel, view: ParameterSource, trips: list[TripObservations], chunk: int = 4) -> dict[str, np.ndarray]:
    centres = model.centers
    dev = model.device
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("dt", "delta", "p_still", "p_moved", "cond_mean", "cond_var", "pred_mean", "sigma", "y_prev")}
    for b0 in range(0, len(trips), chunk):
        batch = make_batch(trips[b0:b0 + chunk])
        p = model._kernel(view)
        y = torch.as_tensor(batch.y, dtype=model.dtype, device=dev)
        mask = torch.as_tensor(batch.mask, device=dev)
        sched = torch.as_tensor(batch.sched_steps, dtype=torch.long, device=dev)
        state = model._initial(p, sched)
        state, _ = model._observe(p, state, y[:, 0], mask[:, 0])
        prev_y = y[:, 0].clone()
        prev_step = torch.zeros(y.shape[0], dtype=torch.long, device=dev)
        for n in range(1, y.shape[1]):
            state = model._step(p, state, n, sched)
            rows = torch.nonzero(mask[:, n]).reshape(-1)
            if len(rows) == 0:
                continue
            q = model._positions(state)[rows]
            q = q / q.sum(1, keepdim=True)
            d = centres[None] - prev_y[rows][:, None]  # the move from the previous ping, per cell
            still = (d.abs() < STILL_FT).to(q.dtype)
            moved = (d >= MOVED_FT).to(q.dtype)
            p_moved = (q * moved).sum(1)
            cond = q * moved / p_moved.clamp(min=1e-12)[:, None]
            cmean = (cond * d).sum(1)
            cols["dt"].append((n - prev_step[rows]).cpu().numpy().astype(float))
            cols["delta"].append((y[rows, n] - prev_y[rows]).cpu().numpy())
            cols["p_still"].append((q * still).sum(1).cpu().numpy())
            cols["p_moved"].append(p_moved.cpu().numpy())
            cols["cond_mean"].append(cmean.cpu().numpy())
            cols["cond_var"].append((cond * (d - cmean[:, None]) ** 2).sum(1).cpu().numpy())
            cols["pred_mean"].append((q * d).sum(1).cpu().numpy())
            cols["sigma"].append(np.full(len(rows), float(p["sigma_ft"])))
            cols["y_prev"].append(prev_y[rows].cpu().numpy())
            state, _ = model._observe(p, state, y[:, n], mask[:, n])
            prev_y[rows] = y[rows, n]
            prev_step[rows] = n
    return {k: np.concatenate(v) for k, v in cols.items()}


def by_speed(r: dict[str, np.ndarray]) -> list[dict[str, float | str | int]]:
    dt = r["dt"]
    ok = (dt >= 15) & (dt <= 60)
    pred_speed = r["pred_mean"] / dt / FTPS_PER_MPH
    edges = [-1e9, 5, 10, 15, 20, 25, 30, 1e9]
    labels = ["<5", "5-10", "10-15", "15-20", "20-25", "25-30", ">=30"]
    out: list[dict[str, float | str | int]] = []
    for lo, hi, name in zip(edges[:-1], edges[1:], labels):
        s = ok & (pred_speed >= lo) & (pred_speed < hi)
        if s.sum() < 200:
            continue
        moved = s & (r["delta"] >= MOVED_FT)
        obs_speed = r["delta"][moved] / dt[moved] / FTPS_PER_MPH
        pred_cond_speed = r["cond_mean"][moved] / dt[moved] / FTPS_PER_MPH
        # Predicted variance of speed given moved: the mean conditional variance (+ noise),
        # plus the spread of the conditional means over intervals.
        pred_var = np.mean((r["cond_var"][moved] + r["sigma"][moved] ** 2) / dt[moved] ** 2) / FTPS_PER_MPH ** 2 + float(np.var(pred_cond_speed))
        out.append({"pred_mph_bin": name, "n": int(s.sum()),
                    "still_obs": float(np.mean(np.abs(r["delta"][s]) < STILL_FT)), "still_pred": float(np.mean(r["p_still"][s])),
                    "moved_obs": float(np.mean(r["delta"][s] >= MOVED_FT)), "moved_pred": float(np.mean(r["p_moved"][s])),
                    "n_moved": int(moved.sum()),
                    "speed_given_moved_mean_obs": float(obs_speed.mean()), "speed_given_moved_mean_pred": float(pred_cond_speed.mean()),
                    "speed_given_moved_sd_obs": float(obs_speed.std()), "speed_given_moved_sd_pred": float(np.sqrt(pred_var)),
                    "speed_given_moved_sd_pred_no_noise": float(np.sqrt(np.mean(r["cond_var"][moved] / dt[moved] ** 2) / FTPS_PER_MPH ** 2 + float(np.var(pred_cond_speed))))})
    return out


def records_tables(z: dict[str, np.ndarray], layouts: dict[str, np.ndarray] | None) -> dict[str, object]:
    """From `one_step_records.npz`: spread calibration per group."""
    dt = z["dt"]
    ok = (dt >= 15) & (dt <= 60)
    resid = (z["y"] - z["pred_pos_mean"]) / dt
    var = (z["pred_pos_var"] + z["sigma"] ** 2) / dt ** 2
    g = z["group"]
    rows = []
    for gid in np.unique(g[ok]):
        s = ok & (g == gid)
        if s.sum() >= 100:
            rows.append((float(np.mean(resid[s] ** 2) / np.mean(var[s])), float(np.mean(z["pred_pos_mean"][s] - z["y_prev"][s]) / np.mean(dt[s]) / FTPS_PER_MPH), int(s.sum())))
    ratio, speed, n = (np.array(c) for c in zip(*rows))
    qs = [5, 25, 50, 75, 95]
    bins = np.digitize(speed, [5, 10, 15, 20, 25, 30])
    names = ["<5", "5-10", "10-15", "15-20", "20-25", "25-30", ">=30"]
    return {"groups_with_100_intervals": len(rows), "mse_over_pred_var_percentiles": dict(zip(map(str, qs), np.percentile(ratio, qs).round(2).tolist())),
            "share_groups_ratio_gt_1_5": float(np.mean(ratio > 1.5)), "share_groups_ratio_lt_0_67": float(np.mean(ratio < 0.67)),
            "median_ratio_by_group_speed": {names[b]: float(np.median(ratio[bins == b])) for b in np.unique(bins)},
            "n_groups_by_speed": {names[b]: int((bins == b).sum()) for b in np.unique(bins)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_setup_args(parser)
    parser.add_argument("--records", type=Path, required=True, help="one_step_records.npz from diagnostics.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    z = dict(np.load(args.records))
    per_group = records_tables(z, None)
    print(json.dumps(per_group, indent=1), flush=True)
    setup = load_setup(args.data_path, args.init, args.device, args.max_gpu_gb)
    sample = validation_sample(setup.data, 500)
    all_rec: dict[str, list[np.ndarray]] = {}
    for i, d in enumerate(setup.data):
        if not sample.get(i):
            continue
        rec = conditional_records(d.model, d.view, sample[i])
        for k, v in rec.items():
            all_rec.setdefault(k, []).append(v)
    records = {k: np.concatenate(v) for k, v in all_rec.items()}
    table = by_speed(records)
    print(json.dumps(table, indent=1), flush=True)
    args.out.write_text(json.dumps({"per_group": per_group, "by_speed": table}, indent=1))


if __name__ == "__main__":
    main()
