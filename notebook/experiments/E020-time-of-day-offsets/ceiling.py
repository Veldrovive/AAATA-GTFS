"""E020 stage 1: diagnose E019's validation errors and bound what explanatory
structures could recover, from the reference forecasts' saved quantiles.

For each structure (a categorical label of a forecast: hour of its middle ×
day type, route, position along the route, ...) a correction per label is the
mean forecast error of a training sample's forecasts (shrunk to 0 by k/(n+k),
k = 20 forecasts), applied to validation days by shifting each forecast's quantiles;
the "oracle" is the validation trips' own mean error per label (no shrinkage):
the most any correction of this structure could recover in-sample (optimistic).

CRPS here is 2 × mean pinball loss over 19 quantile levels: an approximation,
compared only with itself. Usage: uv run python .../ceiling.py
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


def shifted_score(rec: Records, shift: np.ndarray, n_trips: int) -> TripTable:
    """Trip table after moving each forecast's quantiles by `-shift` (forecast − error)."""
    moved = rec.quant.astype(float) - shift[:, None]
    new_err = rec.err - shift
    # Inside the central 80% (quantile levels 0.05 ... 0.95 at index 1 and 17 of 19: 10%, 90%).
    inside = (moved[:, 1] <= rec.truth) & (rec.truth <= moved[:, 17])
    return trip_table(rec, n_trips, values=pinball(moved, rec.truth), err=new_err, inside=inside)


def group_means(key: np.ndarray, values: np.ndarray, shrink: float) -> dict[int, float]:
    """Mean of `values` per key with shrinkage by count/(count + shrink)."""
    u, inv = np.unique(key, return_inverse=True)
    sums = np.bincount(inv, values)
    counts = np.bincount(inv)
    return {int(a): float(s / (n + shrink)) for a, s, n in zip(u, sums, counts)}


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

    print(f"\n{'structure':<24}" + "".join(f"{'train-fit %' + str(h):>13}{'oracle %' + str(h):>13}" for h in HORIZONS))
    for name, keys in structures:
        tkey = shrink_key(train_cov, train_rec, keys)
        vkey = shrink_key(val_cov, val_rec, keys)
        train_mean = group_means(tkey, train_rec.err, shrink=20.0)
        shift = np.array([train_mean.get(int(k), 0.0) for k in vkey])
        fitted = shifted_score(val_rec, shift, n_val)
        oracle_mean = group_means(vkey, val_rec.err, shrink=0.0)
        oracle_shift = np.array([oracle_mean[int(k)] for k in vkey])
        oracle = shifted_score(val_rec, oracle_shift, n_val)
        fit_pct = 100 * (1 - (fitted.sum_crps.sum(0) / fitted.count.sum(0)) / base_crps)
        ora_pct = 100 * (1 - (oracle.sum_crps.sum(0) / oracle.count.sum(0)) / base_crps)
        print(f"{name:<24}" + "".join(f"{fit_pct[k]:13.1f}{ora_pct[k]:13.1f}" for k in range(4)))
    print("\n(percent CRPS reduction: fitted on the training sample's forecast errors, oracle on the validation errors)")


if __name__ == "__main__":
    main()
