"""E020 stage 1: diagnose E019's validation errors and bound what explanatory
structures could recover, from the reference forecasts' saved quantiles.

For each structure (a categorical label of a forecast: hour of its middle ×
day type, route, position along the route, ...) a correction per label is the
mean forecast error of a training sample's forecasts (shrunk to 0 by k/(n+k),
k = 20 forecasts), applied to validation days by shifting each forecast's quantiles;
the "oracle" is the validation trips' own mean error per label (no shrinkage):
the most any correction of this structure could recover in-sample (optimistic).

CRPS here is 2 × mean pinball loss over 19 quantile levels: an approximation,
compared only with itself. Three corrections: subtract the mean or median error
per label, or multiply the forecast advance from the origin by the factor minimising
the pinball loss per label (what a speed offset does); all clipped to the route. Usage: uv run python .../ceiling.py
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from e020_common import (  # pyrefly: ignore[missing-import]
    HORIZONS, QUANTILES, Prepared, Records, TripTable, clocks, load_records, prepare, train_sample, trip_table, val_sample,
)

R = Path(__file__).parent / "runs"


def covariates(prepared: Prepared, per_shape: list, records: Records) -> dict[str, np.ndarray]:
    """Per-record categorical covariates, using each forecast's middle of [origin, origin + lag]."""
    # Trips in scoring order: per shape, skipping shapes with no trips.
    order = [t for trips in per_shape for t in trips]
    c = clocks(order, torch.device("cpu"))
    clock_by_trip = c.clock_s.numpy()
    types = c.day_type.numpy()
    mid_s = clock_by_trip[records.trip] + records.origin_step + records.lag / 2.0
    hour = ((mid_s // 3600).astype(int)) % 24
    day = types[records.trip]
    # Position bin (quarter of the route) of the origin.
    length_by_shape = np.array([s.nl.layout.n_cells * s.nl.layout.cell_ft for s in prepared.shapes])
    pos = np.minimum((records.origin_dist_ft / length_by_shape[records.shape] * 4).astype(int), 3)
    route_of_shape = np.array([s.route for s in prepared.shapes])
    route = np.unique(route_of_shape[records.shape], return_inverse=True)[1]
    return {"hour": hour, "day": day, "pos": pos, "route": route, "shape": records.shape}


def pinball(quant: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """2 × mean pinball loss per forecast: an approximation of CRPS on these 19 quantile levels."""
    d = truth[:, None] - quant
    return 2 * np.mean(np.maximum(QUANTILES * d, (QUANTILES - 1) * d), axis=1)


def print_tables(prepared: Prepared, per_shape: list, val: Records, cov: dict[str, np.ndarray], n_trips: int) -> None:
    table_hours: list[str] = []

    def by(labels: np.ndarray, names: Callable[[int], str], title: str) -> None:
        print(f"\n{title}")
        print(f"{'':<12}" + "".join(f"{f'crps@{h}':>10}{f'bias@{h}':>10}" for h in HORIZONS) + f"{'n@600':>8}")
        for lab in sorted(set(labels.tolist())):
            m = labels == lab
            row = []
            for k in range(4):
                mk = m & (val.k == k)
                row.append(f"{val.crps[mk].mean() if mk.any() else float('nan'):10.0f}"
                           f"{val.err[mk].mean() if mk.any() else float('nan'):10.0f}")
            print(f"{names(lab):<12}" + "".join(row) + f"{int((m & (val.k == 2)).sum()):8d}")
        table_hours.append(title)

    days = ["weekday", "Saturday", "Sunday"]
    routes = sorted({s.route for s in prepared.shapes})
    by(cov["day"], lambda d: days[d], "by day type")
    weekday = cov["day"] == 0
    hour = cov["hour"]
    by(np.where(weekday, hour, 90 + cov["day"]),
       lambda h: f"h{h:02d}" if h < 90 else days[h - 90], "by hour (weekday), other days pooled")
    by(cov["pos"], lambda p: f"Q{p + 1}", "by position (quarter of route at origin)")
    # Routes with the most forecasts.
    counts = np.bincount(cov["route"])
    top = np.argsort(-counts)[:10]
    rt = np.where(np.isin(cov["route"], top), cov["route"], 9999)
    by(rt, lambda r: routes[r] if r != 9999 else "others", "by route (top 10 by forecasts)")


def main() -> None:
    prepared = prepare()
    val_rec, val_ll, _nobs, _ = load_records(R / "reference_val533.npz")
    train_rec, _, _, _ = load_records(R / "reference_train1200.npz")
    val_order = val_sample(prepared)
    train_order = train_sample(prepared, 1200)
    n_val, n_train = sum(len(t) for t in val_order), sum(len(t) for t in train_order)
    print(f"validation records {len(val_rec)} ({n_val} trips), training records {len(train_rec)} ({n_train} trips)")
    val_cov = covariates(prepared, val_order, val_rec)
    train_cov = covariates(prepared, train_order, train_rec)
    print_tables(prepared, val_order, val_rec, val_cov, n_val)

    base = trip_table(val_rec, n_val, values=pinball(val_rec.quant.astype(float), val_rec.truth))
    base_crps = base.sum_crps.sum(0) / base.count.sum(0)
    print("\n19-quantile CRPS approximation (baseline): " + ", ".join(f"{h}s {v:.0f}" for h, v in zip(HORIZONS, base_crps)))
    print("exact CRPS (saved):                         " +
          ", ".join(f"{h}s {val_rec.crps[val_rec.k == k].mean():.0f}" for k, h in enumerate(HORIZONS)))
    structures: list[tuple[str, tuple[str, ...]]] = [
        ("overall (per horizon)", ()),
        ("day type", ("day",)),
        ("route", ("route",)),
        ("hour", ("hour",)),
        ("hour×day", ("hour", "day")),
        ("hour×day×route", ("hour", "day", "route")),
        ("hour×day×pos", ("hour", "day", "pos")),
        ("hour×day×route×pos", ("hour", "day", "route", "pos")),
        ("hour×day×shape", ("hour", "day", "shape")),
    ]
    def shrink_key(cov: dict[str, np.ndarray], rec: Records, names: tuple[str, ...]) -> np.ndarray:
        # A key that is consistent between train and val: the same multipliers from fixed sizes.
        sizes = {"hour": 24, "day": 3, "pos": 4, "route": int(max(val_cov["route"].max(), train_cov["route"].max())) + 1,
                 "shape": len(prepared.shapes)}
        key = rec.k * 10_000_000
        mult = 1
        for name in names:
            key = key + cov[name] * mult
            mult *= sizes[name]
        return key

    lengths = np.array([s.nl.layout.n_cells * s.nl.layout.cell_ft for s in prepared.shapes])

    def fitted_quant(rec: Records, method: str, value: np.ndarray) -> np.ndarray:
        """Quantiles after a correction: `shift` subtracts `value` ft; `scale` multiplies the advance from the origin."""
        q = rec.quant.astype(float)
        end = lengths[rec.shape][:, None]
        if method == "shift":
            q = q - value[:, None]
        else:
            start = rec.origin_dist_ft[:, None]
            q = start + (q - start) * value[:, None]
        return np.clip(q, 0.0, end)

    def score_of(rec: Records, method: str, value: np.ndarray, n_trips: int) -> TripTable:
        moved = fitted_quant(rec, method, value)
        inside = (moved[:, 1] <= rec.truth) & (rec.truth <= moved[:, 17])
        return trip_table(rec, n_trips, values=pinball(moved, rec.truth), err=moved[:, 9] - rec.truth, inside=inside)

    def per_cell(key: np.ndarray, rec: Records, method: str, shrink: float) -> dict[int, float]:
        """Per key: for `mean` / `median` a shift (ft), for `scale` the advance multiplier minimising pinball."""
        u, inv = np.unique(key, return_inverse=True)
        if method == "mean":
            s = np.bincount(inv, rec.err) / (np.bincount(inv) + shrink)
            return {int(a): float(v) for a, v in zip(u, s)}
        if method == "median":
            out = {}
            order = np.argsort(inv, kind="stable")
            for a, idx in zip(u, np.split(order, np.cumsum(np.bincount(inv))[:-1])):
                n = len(idx)
                out[int(a)] = float(np.median(rec.err[idx])) * n / (n + shrink)
            return out
        grid = np.arange(0.6, 1.5001, 0.02)
        losses = np.zeros((len(grid), len(u)))
        for j, rho in enumerate(grid):
            moved = fitted_quant(rec, "scale", np.full(len(rec.crps), rho))
            losses[j] = np.bincount(inv, pinball(moved, rec.truth), minlength=len(u))
        best = grid[losses.argmin(0)]
        counts = np.bincount(inv)
        shrunk = 1 + (best - 1) * counts / (counts + shrink)
        return {int(a): float(v) for a, v in zip(u, shrunk)}

    for method in ("mean", "median", "scale"):
        kind = "scale" if method == "scale" else "shift"
        neutral = 1.0 if method == "scale" else 0.0
        base_m = score_of(val_rec, kind, np.full(len(val_rec.crps), neutral), n_val)
        base_c = base_m.sum_crps.sum(0) / base_m.count.sum(0)
        print(f"\ncorrection: {method}; positive = CRPS reduced. Baseline (with clipping to the route): "
              + ", ".join(f"{h}s {v:.0f}" for h, v in zip(HORIZONS, base_c)))
        print(f"{'structure':<24}" + "".join(f"{'train-fit %' + str(h):>13}{'oracle %' + str(h):>13}" for h in HORIZONS))
        for name, keys in structures:
            tkey, vkey = shrink_key(train_cov, train_rec, keys), shrink_key(val_cov, val_rec, keys)
            fit_cells = per_cell(tkey, train_rec, method, 20.0)
            oracle_cells = per_cell(vkey, val_rec, method, 0.0)
            fit_v = np.array([fit_cells.get(int(k), neutral) for k in vkey])
            ora_v = np.array([oracle_cells[int(k)] for k in vkey])
            fitted, oracle = score_of(val_rec, kind, fit_v, n_val), score_of(val_rec, kind, ora_v, n_val)
            fit_pct = 100 * (1 - (fitted.sum_crps.sum(0) / fitted.count.sum(0)) / base_c)
            ora_pct = 100 * (1 - (oracle.sum_crps.sum(0) / oracle.count.sum(0)) / base_c)
            print(f"{name:<24}" + "".join(f"{fit_pct[k]:13.1f}{ora_pct[k]:13.1f}" for k in range(4)), flush=True)
    print("\n(CRPS reduction: fitted on the training sample's forecasts, oracle on the validation forecasts themselves)")


if __name__ == "__main__":
    main()
