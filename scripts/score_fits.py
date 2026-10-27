"""
Scores saved fits' held-out forecasts, broken down by where the forecast starts.

Rebuilds each fit's held-out trips (as `fit_shape.py` split them) and forecasts
from every held-out ping, scored against the later ping nearest each horizon (a
bus that has arrived is scored at the end), as `fit_shape.py` does. Then splits
the scores by the origin's position along the route (quarters), by whether a
timepoint with a later scheduled departure is still ahead, and by whether the
target is at the end of the route (arrived) or on the way. Prints CRPS, mean
bias (forecast median − observed) and 80% coverage per group and horizon, and
saves them all with `--out` (JSON). Needs the `model` extra.
"""
import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, db_path
from aaata_gtfs.model.chain import NO_HOLD
from aaata_gtfs.model.data import TripObservations, make_batch
from aaata_gtfs.model.forward import ForwardModel, parameters_for
from aaata_gtfs.model.runs import FitData, FitInputs, fit_paths, run_name, shape_label
from aaata_gtfs.model.simulate import ForecastErrors, forecast_errors, ping_targets
from aaata_gtfs.model.summary import load_fit
from aaata_gtfs.osm import latest_signals_blob, load_signals

EXPERIMENTS = Path(__file__).resolve().parents[1] / "notebook" / "experiments"


@dataclass(frozen=True)
class Origins:
    """Where each forecast starts, `[R]`."""

    trip: np.ndarray  # index into the fit's held-out trips (`FitInputs.split()`)
    step: np.ndarray
    dist_ft: np.ndarray


def held_out_errors(inputs: FitInputs, horizons: np.ndarray, device: str, chunk: int
                    ) -> tuple[ForecastErrors, dict[str, np.ndarray], Origins]:
    """Every held-out forecast's errors `[R, H]`, groups of forecasts (boolean
    `[R]` or `[R, H]`), and where each starts."""
    test, test_full = inputs.split("test")
    layout = inputs.layout
    model = ForwardModel(layout, device=device)
    theta = parameters_for(layout, inputs.fit.params).to(device)
    centres = layout.cell_centers_ft()
    end_ft = float(centres[-1])
    length = layout.n_cells * layout.cell_ft
    stops_ft = np.array([s.dist_ft for s in inputs.full_layout.stops])
    parts: list[ForecastErrors] = []
    origin_ft: list[np.ndarray] = []
    ahead: list[np.ndarray] = []
    at_end: list[np.ndarray] = []
    trips: list[np.ndarray] = []
    steps: list[np.ndarray] = []
    for i in range(0, len(test), chunk):
        part: list[TripObservations] = test[i:i + chunk]
        full = test_full[i:i + chunk]
        trip = np.concatenate([np.full(len(t.steps), b) for b, t in enumerate(part)])
        step = np.concatenate([t.steps for t in part])
        lags, _, scored = ping_targets(part, trip, step, horizons, end_ft)
        needed = np.unique(lags[scored])
        if not len(needed):
            continue
        fc = model.forecast(theta, make_batch(part), needed.tolist())
        lags, truth, scored = ping_targets(part, fc.trip, fc.origin_step, horizons, end_ft)
        at = np.searchsorted(fc.horizons, np.where(scored, lags, fc.horizons[0]))
        probs = fc.probs[np.arange(len(fc.trip))[:, None], at]
        parts.append(forecast_errors(probs, centres, truth, scored))
        y0 = np.array([part[b].dist_ft[part[b].steps == n][0] for b, n in zip(fc.trip, fc.origin_step)])
        origin_ft.append(y0)
        trips.append(fc.trip + i)
        steps.append(fc.origin_step)
        ahead.append(np.array([
            bool(((full[b].sched_steps != NO_HOLD) & (full[b].sched_steps > n) & (stops_ft > y0[r])).any())
            for r, (b, n) in enumerate(zip(fc.trip, fc.origin_step))]))
        at_end.append(scored & (truth >= end_ft))
    errors = ForecastErrors(*(np.concatenate([getattr(e, f) for e in parts])
                              for f in ("crps_ft", "median_error_ft", "inside")))
    frac = np.concatenate(origin_ft) / length
    timepoint = np.concatenate(ahead)
    arrived = np.concatenate(at_end)
    groups: dict[str, np.ndarray] = {"all": np.ones(len(frac), dtype=bool)}
    for q in range(4):
        groups[f"origin {25 * q}–{25 * (q + 1)}% of route"] = (frac >= q / 4) & ((frac < (q + 1) / 4) | (q == 3))
    groups["timepoint ahead"] = timepoint
    groups["no timepoint ahead"] = ~timepoint
    groups["target on the way"] = ~arrived
    groups["target at the end"] = arrived
    return errors, groups, Origins(np.concatenate(trips), np.concatenate(steps), np.concatenate(origin_ft))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score saved fits' held-out forecasts by where they start.")
    parser.add_argument("runs", nargs="+", help="Fits (.npz), folders of them, or notebook experiment ids (E009)")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help=f"Data directory (default: {DATA_PATH})")
    parser.add_argument("--shape-id", nargs="+", help="Only runs on these GTFS shape ids")
    parser.add_argument("--match", help="Only runs whose name contains this")
    parser.add_argument("--horizons", default="60,300,600,900", help="Horizons, s (default: 60,300,600,900)")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cuda:0 (default: cpu)")
    parser.add_argument("--chunk", type=int, default=2, help="Held-out trips forecast at once (default: 2)")
    parser.add_argument("--out", type=Path, help="Save every score as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    horizons = np.array([int(h) for h in args.horizons.split(",")])

    try:
        paths = fit_paths(args.runs, EXPERIMENTS)
    except ValueError as e:
        sys.exit(str(e))
    path = db_path(args.data_path)
    blob = latest_signals_blob(args.data_path)
    if not path.exists() or blob is None:
        sys.exit("needs the database and an OSM signals blob")
    data = FitData(db.connect(path, read_only=True), args.data_path, load_signals(blob))

    results = []
    for p in paths:
        name = run_name(p)
        fit = load_fit(p)
        if args.match and args.match not in name:
            continue
        if args.shape_id and shape_label(fit.layout_key) not in args.shape_id:
            continue
        try:
            inputs = data.inputs(fit)
        except ValueError as e:
            print(f"skipping {name}: {e}")
            continue
        with torch.no_grad():
            errors, groups, _ = held_out_errors(inputs, horizons, args.device, args.chunk)
        print(f"\n{name}: CRPS / mean bias (ft) / 80% coverage, by horizon")
        print(f"{'':<30}" + "".join(f"{h:>22d}" for h in horizons) + "  n (first horizon)")
        rows = {}
        for group, mask in groups.items():
            scores = errors.summarise(horizons, mask)
            rows[group] = [asdict(s) for s in scores]
            print(f"{group:<30}" + "".join(
                f"{s.crps_ft:7.0f} {s.median_bias_ft:+6.0f} {s.coverage:5.2f}".rjust(22) for s in scores)
                + f"{scores[0].n:7d}")
        results.append({"run": name, "path": str(p), "shape": shape_label(fit.layout_key), "scores": rows})
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
        print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
