"""E013: how much of the long-horizon forecast error is between trips, and is a trip's
pace so far informative?

For each fit, from its held-out forecasts (`score_fits.held_out_errors`), targets on the
way only:
1. Variance of the forecast-median error at each horizon, split into between trips (the
   per-trip mean) and within trips.
2. "Oracle": mean |error| after removing each trip's own mean error (an upper bound on
   what a per-trip pace could give).
3. Pace so far: the model's expected-time profile T(x) (`segment_summary`, holds left
   out) gives a point forecast T⁻¹(T(y0) + h). With the trip's pace over the last
   `--window` s, r = (T(y0) − T(y_past)) / elapsed, shrunk halfway to 1, the paced
   forecast is T⁻¹(T(y0) + r h). Compares their mean |error|, from origins with at
   least `--min-history` s of the trip behind them.

usage (repo root): uv run python notebook/experiments/E013-between-trip-error/analysis/between_trips.py \
    --device cuda:0 E009 E010
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
import score_fits  # pyrefly: ignore[missing-import]  (scripts/ is on sys.path at run time)

from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, db_path
from aaata_gtfs.model.runs import FitData, fit_paths, run_name
from aaata_gtfs.model.simulate import ping_targets
from aaata_gtfs.model.summary import load_fit, segment_summary
from aaata_gtfs.osm import latest_signals_blob, load_signals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--match", default="best,segments-queue",
                        help="Comma-separated: keep runs whose name contains any (default: best,segments-queue)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--window", type=int, default=600)
    parser.add_argument("--min-history", type=int, default=300)
    parser.add_argument("--shrink", type=float, default=0.5)
    args = parser.parse_args()
    horizons = np.array([300, 600, 900])
    blob = latest_signals_blob(DATA_PATH)
    assert blob is not None
    data = FitData(db.connect(db_path(DATA_PATH), read_only=True), DATA_PATH, load_signals(blob))
    keys = args.match.split(",")
    for path in fit_paths(args.runs, score_fits.EXPERIMENTS):
        name = run_name(path)
        if not any(k in name and not name.endswith("-lq") for k in keys):
            continue
        fit = load_fit(path)
        inputs = data.inputs(fit)
        with torch.no_grad():
            errors, groups, origins = score_fits.held_out_errors(inputs, horizons, args.device, 2)
        test, _ = inputs.split("test")
        layout = inputs.layout
        end_ft = float(layout.cell_centers_ft()[-1])
        on_way = groups["target on the way"] & np.isfinite(errors.median_error_ft)

        # The model's expected time to reach each distance (piecewise linear over segments).
        seg = segment_summary(fit.params, layout)
        knots = np.append(seg.start_ft, seg.end_ft[-1])
        times = np.append(0.0, np.cumsum(seg.time_s))
        keep = np.append(True, np.diff(knots) > 0)
        knots, times = knots[keep], times[keep]

        def t_of(x: np.ndarray) -> np.ndarray:
            return np.interp(x, knots, times)

        def x_of(t: np.ndarray) -> np.ndarray:
            return np.interp(t, times, knots)

        # Pace over the last `window` s before each origin.
        pace = np.full(len(origins.trip), np.nan)
        for r, (b, n, y0) in enumerate(zip(origins.trip, origins.step, origins.dist_ft)):
            t = test[b]
            if n < args.min_history:
                continue
            past = np.flatnonzero(t.steps >= n - args.window)[0]
            elapsed = n - t.steps[past]
            y_past = np.maximum.accumulate(t.dist_ft)[past]
            if elapsed > 0:
                pace[r] = (t_of(np.array([y0]))[0] - t_of(np.array([y_past]))[0]) / elapsed
        lags, truth, scored = ping_targets(test, origins.trip, origins.step, horizons, end_ft)

        print(f"\n{name}")
        for k, h in enumerate(horizons):
            m = on_way[:, k]
            err = errors.median_error_ft[m, k]
            trip = origins.trip[m]
            means = {b: err[trip == b].mean() for b in np.unique(trip)}
            trip_mean = np.array([means[b] for b in trip])
            between = np.var(trip_mean)
            total = np.var(err)
            oracle = np.abs(err - trip_mean).mean()
            # Paced vs unpaced expected-time forecasts, where the pace is known.
            p = m & np.isfinite(pace) & scored[:, k]
            y0 = origins.dist_ft[p]
            lag = lags[p, k]
            r = 1 + args.shrink * (np.clip(pace[p], 0.25, 4) - 1)
            plain = np.minimum(x_of(t_of(y0) + lag), end_ft)
            paced = np.minimum(x_of(t_of(y0) + r * lag), end_ft)
            target = truth[p, k]
            print(f"  {h:4d} s: n {m.sum():5d}, mean |err| {np.abs(err).mean():6.0f} ft; between-trip share of "
                  f"variance {between / total:5.1%}; oracle (per-trip mean removed) {oracle:6.0f} ft "
                  f"({oracle / np.abs(err).mean() - 1:+.0%}) | expected-time forecast, n {p.sum()}: "
                  f"plain {np.abs(plain - target).mean():6.0f} ft, paced {np.abs(paced - target).mean():6.0f} ft "
                  f"({np.abs(paced - target).mean() / np.abs(plain - target).mean() - 1:+.0%}); "
                  f"model median on these {np.abs(errors.median_error_ft[p, k]).mean():6.0f} ft")


if __name__ == "__main__":
    main()
