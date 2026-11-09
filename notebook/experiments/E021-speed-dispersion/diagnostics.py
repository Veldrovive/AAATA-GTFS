"""E021 part A: what the E019 reference implies for speed spread, against the data.

1. Per group, the fitted movement: mean and variance of the cells advanced per
   second and the exact mean and variance of the distance covered in 30 s and
   300 s on a road with only that group's movement and queue (no elements).
2. Forward filter over validation-day trips (whole-of-network shapes), and at
   each ping the *one-step predictive* for the next ping (position distribution
   given everything so far, plus observation noise): predicted mean, variance
   and PIT against the observed position. Aggregated per group, by predicted
   speed, by intervals with and without stops or lights, and the autocorrelation
   of the standardised residuals of consecutive intervals of a trip.
3. Forecast spread against realised error at 60 / 300 / 600 / 900 s on E019's
   fixed validation sample (the numbers E019 reported, reproduced).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs.model.chain import FTPS_PER_MPH
from aaata_gtfs.model.data import TripObservations, make_batch
from aaata_gtfs.model.forward import ForwardModel, ParameterSource
from e021lib import HORIZONS, Setup, TripScores, add_setup_args, load_setup, score_shapes, validation_sample  # pyrefly: ignore[missing-import]


def road_moments(p: np.ndarray, a: float, r: float, T: int) -> tuple[float, float]:
    """Mean and variance of the distance (cells) in `T` s on an endless road with
    advance probabilities `p`, queue entry `a` and exit `r`, from the stationary
    mixture of moving and queued."""
    j = np.arange(len(p))
    mu, m2 = float(p @ j), float(p @ j ** 2)
    pi_q = a / (a + r) if a + r > 0 else 0.0
    f1, f2 = np.zeros(2), np.zeros(2)  # E[S], E[S²] from (moving, queued)
    for _ in range(T):
        f1m = a * f1[1] + (1 - a) * (mu + f1[0])
        f2m = a * f2[1] + (1 - a) * (m2 + 2 * mu * f1[0] + f2[0])
        f1q = (1 - r) * f1[1] + r * (mu + f1[0])
        f2q = (1 - r) * f2[1] + r * (m2 + 2 * mu * f1[0] + f2[0])
        f1, f2 = np.array([f1m, f1q]), np.array([f2m, f2q])
    mean = (1 - pi_q) * f1[0] + pi_q * f1[1]
    second = (1 - pi_q) * f2[0] + pi_q * f2[1]
    return mean, second - mean * mean


def movement_table(setup: Setup) -> dict[str, np.ndarray]:
    c = {k: v.detach().cpu().numpy() for k, v in setup.params.constrained().items()}
    p = c["move_probs"]  # [g, K+1]
    a, r = c["queue_entry"], float(c["queue_exit"])
    j = np.arange(p.shape[1])
    mu, v = (p * j).sum(1), (p * j ** 2).sum(1) - ((p * j).sum(1)) ** 2
    frac = mu - np.floor(mu)
    vmin = frac * (1 - frac)
    vmax = mu * (p.shape[1] - 1 - mu)
    out = {"mu_cells": mu, "v_cells2": v, "vmin": vmin, "vmax": vmax, "p0": p[:, 0], "p_top": p[:, -1], "queue_entry": a,
           "queue_exit": np.full(len(a), r)}
    for T in (30, 300):
        m, s2 = np.array([road_moments(p[g], float(a[g]), r, T) for g in range(len(a))]).T
        out[f"road_mean_{T}"] = m
        out[f"road_var_{T}"] = s2
    return out


@torch.no_grad()
def one_step_records(model: ForwardModel, view: ParameterSource, trips: list[TripObservations], chunk: int = 4) -> dict[str, np.ndarray]:
    """Per consecutive ping pair: from filtered state at the first ping, the
    predictive for the second (`[n]` arrays, see `main`)."""
    centres = model.centers
    dtype, dev = model.dtype, model.device
    layout = model.layout
    segment = model.segment.cpu().numpy()
    cols: dict[str, list[np.ndarray]] = {k: [] for k in
        ("y_prev", "y", "dt", "pos_mean_prev", "pred_pos_mean", "pred_pos_var", "pit", "log_c", "seg_origin", "trip", "step", "sigma", "origin_var")}
    for b0 in range(0, len(trips), chunk):
        part = trips[b0:b0 + chunk]
        batch = make_batch(part)
        p = model._kernel(view)
        y = torch.as_tensor(batch.y, dtype=dtype, device=dev)
        mask = torch.as_tensor(batch.mask, device=dev)
        sched = torch.as_tensor(batch.sched_steps, dtype=torch.long, device=dev)
        sigma, eps = p["sigma_ft"], p["outlier"]
        length = model.length_ft
        state = model._initial(p, sched)
        state, _ = model._observe(p, state, y[:, 0], mask[:, 0])
        b = y.shape[0]
        idx = torch.arange(b, device=dev)
        prev_step = torch.zeros(b, dtype=torch.long, device=dev)
        pos = model._positions(state)
        pos = pos / pos.sum(1, keepdim=True)
        prev_mean = (pos * centres).sum(1)
        prev_var = (pos * (centres - prev_mean[:, None]) ** 2).sum(1)
        prev_cell = pos.argmax(1)
        prev_y = y[:, 0].clone()
        for n in range(1, y.shape[1]):
            state = model._step(p, state, n, sched)
            rows = torch.nonzero(mask[:, n]).reshape(-1)
            if len(rows) == 0:
                continue
            q = model._positions(state)[rows]
            q = q / q.sum(1, keepdim=True)
            yn = y[rows, n]
            mean = (q * centres).sum(1)
            var = (q * (centres - mean[:, None]) ** 2).sum(1)
            z = (yn[:, None] - centres[None]) / sigma
            normal_cdf = 0.5 * (1 + torch.erf(z / (2 ** 0.5)))
            cdf = (1 - eps) * (q * normal_cdf).sum(1) + eps * (yn / length).clamp(0, 1)
            state, log_c = model._observe(p, state, y[:, n], mask[:, n])
            log_c_rows = log_c[rows]
            cols["y_prev"].append(prev_y[rows].cpu().numpy())
            cols["y"].append(yn.cpu().numpy())
            cols["dt"].append((n - prev_step[rows]).cpu().numpy().astype(float))
            cols["pos_mean_prev"].append(prev_mean[rows].cpu().numpy())
            cols["pred_pos_mean"].append(mean.cpu().numpy())
            cols["pred_pos_var"].append(var.cpu().numpy())
            cols["pit"].append(cdf.cpu().numpy())
            cols["log_c"].append(log_c_rows.cpu().numpy())
            cols["seg_origin"].append(segment[prev_cell[rows].cpu().numpy()])
            cols["trip"].append((idx[rows] + b0).cpu().numpy())
            cols["step"].append(np.full(len(rows), n))
            cols["sigma"].append(np.full(len(rows), float(sigma)))
            cols["origin_var"].append(prev_var[rows].cpu().numpy())
            # After observing, the new "previous".
            pos = model._positions(state)[rows]
            pos = pos / pos.sum(1, keepdim=True)
            new_mean = (pos * centres).sum(1)
            prev_mean[rows] = new_mean
            prev_var[rows] = (pos * (centres - new_mean[:, None]) ** 2).sum(1)
            prev_cell[rows] = pos.argmax(1)
            prev_y[rows] = yn
            prev_step[rows] = n
    out = {k: np.concatenate(v) for k, v in cols.items()}
    cells = layout.cell_ft
    cross = (out["y"] // cells).astype(int), (out["y_prev"] // cells).astype(int)
    elems = np.array(sorted(e.cell for e in layout.elements), dtype=float)
    lo, hi = np.minimum(cross[0], cross[1]), np.maximum(cross[0], cross[1])
    out["n_elements"] = (np.searchsorted(elems, hi, side="right") - np.searchsorted(elems, lo, side="right")).astype(float)
    return out


def summarize(records: dict[str, np.ndarray], group_of_record: np.ndarray, n_groups: int) -> dict[str, object]:
    """Tables over the one-step records (speeds in ft/s; variances of speed)."""
    dt = records["dt"]
    sigma2 = records["sigma"] ** 2
    obs_speed = (records["y"] - records["y_prev"]) / dt
    pred_speed = (records["pred_pos_mean"] - records["y_prev"]) / dt
    pred_var_speed = (records["pred_pos_var"] + sigma2) / dt ** 2
    resid = obs_speed - pred_speed
    z = resid / np.sqrt(pred_var_speed)
    m = (dt >= 15) & (dt <= 60)
    out: dict[str, object] = {"n_intervals": int(m.sum()), "dt_median": float(np.median(dt[m]))}
    out["overall"] = {
        "residual_rms_ftps": float(np.sqrt(np.mean(resid[m] ** 2))),
        "pred_sd_ftps": float(np.sqrt(np.mean(pred_var_speed[m]))),
        "ratio_mse_to_pred_var": float(np.mean(resid[m] ** 2) / np.mean(pred_var_speed[m])),
        "mean_resid_ftps": float(np.mean(resid[m])),
        "z_sd": float(np.std(z[m])),
        "z_mean": float(np.mean(z[m])),
        "z_kurtosis": float(np.mean(z[m] ** 4) / np.mean(z[m] ** 2) ** 2),
        "pit_hist": np.histogram(records["pit"][m], bins=10, range=(0, 1))[0].tolist(),
        "share_abs_z_gt_3": float(np.mean(np.abs(z[m]) > 3)),
    }

    def add_table(name: str, key: np.ndarray, labels: list[str]) -> None:
        rows = []
        for v, label in enumerate(labels):
            s = m & (key == v)
            if s.sum() < 200:
                continue
            rows.append({"bin": label, "n": int(s.sum()), "mean_pred_mph": float(np.mean(pred_speed[s]) / FTPS_PER_MPH),
                         "mean_obs_mph": float(np.mean(obs_speed[s]) / FTPS_PER_MPH),
                         "obs_var_mph2": float(np.var(obs_speed[s]) / FTPS_PER_MPH ** 2),
                         "pred_var_mph2": float((np.mean(pred_var_speed[s]) + np.var(pred_speed[s])) / FTPS_PER_MPH ** 2),
                         "resid_rms_mph": float(np.sqrt(np.mean(resid[s] ** 2)) / FTPS_PER_MPH),
                         "pred_sd_mph": float(np.sqrt(np.mean(pred_var_speed[s])) / FTPS_PER_MPH),
                         "z_sd": float(np.std(z[s])),
                         "pit_hist": np.histogram(records["pit"][s], bins=10, range=(0, 1))[0].tolist()})
        out[name] = rows

    bins = np.digitize(pred_speed / FTPS_PER_MPH, [5, 10, 15, 20, 25, 30, 40])
    add_table("by_pred_speed", bins, ["<5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-40", ">=40"])
    add_table("by_elements", np.minimum(records["n_elements"].astype(int), 3), ["0", "1", "2", ">=3"])

    # Per group: origin-group means of squared residual and predicted variance.
    per_group = []
    for g in range(n_groups):
        s = m & (group_of_record == g)
        if s.sum() < 30:
            continue
        per_group.append([g, int(s.sum()), float(np.mean(pred_speed[s])), float(np.mean(obs_speed[s])),
                          float(np.var(obs_speed[s])), float(np.mean(pred_var_speed[s]) + np.var(pred_speed[s])),
                          float(np.mean(resid[s] ** 2) / np.mean(pred_var_speed[s]))])
    out["per_group_columns"] = ["group", "n", "pred_ftps", "obs_ftps", "obs_var", "pred_var", "ratio_mse_to_pred_var"]
    out["per_group"] = per_group

    # Autocorrelation of standardised residuals within trip (from consecutive intervals).
    keys = records["trip_uid"]
    order = np.lexsort((records["step"], keys))
    z_o, trip_o = z[order], keys[order]
    ok_o = m[order]
    def lag_corr(k: int) -> tuple[float, int]:
        same = (trip_o[k:] == trip_o[:-k]) & ok_o[k:] & ok_o[:-k]
        return float(np.mean(z_o[k:][same] * z_o[:-k][same])), int(same.sum())

    out["autocorr_z"] = {str(k): lag_corr(k) for k in (1, 2, 3, 4, 6, 8)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_setup_args(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val-trips-only", action="store_true", help="only the one-step part on a small sample (debug)")
    args = parser.parse_args()
    setup = load_setup(args.data_path, args.init, args.device, args.max_gpu_gb)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. The fitted movement.
    table = movement_table(setup)
    np.savez_compressed(args.out / "movement.npz", allow_pickle=False, **table)
    mu, v = table["mu_cells"], table["v_cells2"]
    qs = [0, 10, 25, 50, 75, 90, 100]
    print("per group: mean advance (mph)", np.percentile(mu * 25 / FTPS_PER_MPH, qs).round(1).tolist(), "percentiles", qs)
    print("per group: per-second advance var (cells²)", np.percentile(v, qs).round(3).tolist())
    print("per group: v / vmax", np.percentile(v / np.maximum(table["vmax"], 1e-9), qs).round(2).tolist())
    print("per group: v / vmin (above 1 means room to narrow)", np.percentile(v / np.maximum(table["vmin"], 1e-9), qs).round(2).tolist())
    print("per group: P(advance 0)", np.percentile(table["p0"], qs).round(3).tolist(), "P(top advance)", np.percentile(table["p_top"], qs).round(3).tolist())
    print("queue exit", float(table["queue_exit"][0]), "per-group queue entry", np.percentile(table["queue_entry"], qs).round(3).tolist())
    for T in (30, 300):
        sd = np.sqrt(table[f"road_var_{T}"]) * 25
        print(f"road displacement over {T} s (ft): mean {np.percentile(table[f'road_mean_{T}'] * 25, qs).round(0).tolist()}, "
              f"sd {np.percentile(sd, qs).round(0).tolist()}; iid moves alone sd {np.percentile(np.sqrt(T * v) * 25, qs).round(0).tolist()}")

    # 2. One-step predictive per ping interval, all validation trips, all shapes.
    all_records: dict[str, list[np.ndarray]] = {}
    group_of_rec: list[np.ndarray] = []
    trip_uid_base = 0
    for i, d in enumerate(setup.data):
        if not d.val:
            continue
        recs = one_step_records(d.model, d.view, d.val)
        group_of_rec.append(np.asarray(setup.layouts[d.key].segment_group)[recs["seg_origin"]])
        recs["trip_uid"] = recs["trip"] + trip_uid_base
        trip_uid_base += len(d.val)
        for k, v in recs.items():
            all_records.setdefault(k, []).append(v)
        print(f"{d.key}: {len(recs['y'])} intervals", flush=True)
    records = {k: np.concatenate(v) for k, v in all_records.items()}
    groups = np.concatenate(group_of_rec)
    summary = summarize(records, groups, setup.rows.n_groups)
    (args.out / "one_step_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_group",)}, indent=1), flush=True)
    np.savez_compressed(args.out / "one_step_records.npz", allow_pickle=False, group=groups, **records)

    # 3. Forecast spread at horizons, on E019's fixed validation sample.
    sample = validation_sample(setup.data, 500)
    ids = [i for i in range(len(setup.data)) if sample.get(i)]
    sigma = float(setup.params.constrained()["sigma_ft"].detach())
    scores: TripScores = score_shapes(setup, ids, sample, lambda i: setup.data[i].model, lambda i: setup.data[i].view, HORIZONS, sigma_ft=sigma)
    print("E019 reference on its validation sample (reproducing the log's numbers):")
    print("  log-lik per observation", scores.log_lik_mean())
    t = scores.table()
    for k in ("n", "crps", "median_abs", "bias", "coverage", "var_ratio"):
        print(f"  {k}: {np.array(t[k]).round(3).tolist()}")
    np.savez_compressed(args.out / "reference_val_sample.npz", allow_pickle=False, **{k: getattr(scores, k) for k in
                        ("shape_of_trip", "log_lik", "n_obs", "trip_of_row", "crps", "median_error", "inside", "pred_var", "error_sq")})


if __name__ == "__main__":
    main()
