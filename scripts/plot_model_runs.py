"""
Writes an HTML map of what fitted runs of the bus position model learned, to
compare runs with each other and with the pings.

Runs are `fit_shape.py --out` files, given as files, folders, or notebook
experiment ids (`E009` = every fit in notebook/experiments/E009-*/runs). The
map has one layer per run (segments colored by mean speed with waits included,
stops and lights sized by mean delay; hover for the numbers) and one "observed"
layer per route, measured the same way from the trips (trimmed of terminal
layovers). A panel lists each run's scores (from its log next to the fit) and
plots speed and cumulative time along each route, every run against the
observed (the plot needs matplotlib, in the `model` extra).
"""
import argparse
import io
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, db_path
from aaata_gtfs.model.chain import NO_HOLD
from aaata_gtfs.model.data import trim_terminal_waits
from aaata_gtfs.model.runs import FitData, fit_paths, run_name, shape_label
from aaata_gtfs.model.summary import SavedFit, load_fit, observed_segments, parse_fit_log
from aaata_gtfs.osm import latest_signals_blob, load_signals
from aaata_gtfs.visualization.model_runs import ObservedDrawing, RunDrawing, plot_model_runs
from aaata_gtfs.visualization.serve import DEFAULT_SERVE_PORT, serve

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO / "notebook" / "experiments"
#: Line colors for runs on one route, in this fixed order (reference categorical palette).
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OBSERVED_COLOR = "#0b0b0b"


def profile_figure(runs: list[RunDrawing], observed: dict[str, ObservedDrawing]) -> bytes | None:
    """Speed and cumulative expected time along each route, every run against the pings."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib isn't installed (uv sync --extra model): no profile plots")
        return None
    by_shape: dict[str, list[RunDrawing]] = defaultdict(list)
    for r in runs:
        by_shape[r.layout.key].append(r)
    fig, axes = plt.subplots(2 * len(by_shape), 1, figsize=(11, 5.2 * len(by_shape)), squeeze=False)
    for k, (key, shape_runs) in enumerate(by_shape.items()):
        speed_ax, time_ax = axes[2 * k, 0], axes[2 * k + 1, 0]
        obs = observed.get(key)
        lines: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
        for i, r in enumerate(shape_runs):
            seg = r.segments
            lines.append((r.name, RUN_COLORS[i % len(RUN_COLORS)], seg.start_ft, seg.end_ft, seg.time_s))
        if obs is not None:
            seg = obs.segments
            lines.append((f"observed ({obs.n_trips} trips)", OBSERVED_COLOR, seg.start_ft, seg.end_ft,
                          seg.mean_time_s))
        for name, color, start, end, time_s in lines:
            keep = end > start
            with np.errstate(invalid="ignore", divide="ignore"):
                mph = (end - start)[keep] / time_s[keep] / (5280 / 3600)
            edges = np.append(start[keep], end[keep][-1]) / 5280
            dashed = color == OBSERVED_COLOR
            speed_ax.stairs(mph, edges, color=color, linewidth=1.6 if dashed else 1.2,
                            linestyle="--" if dashed else "-", label=name)
            time_ax.plot(np.append(0, end[keep]) / 5280, np.append(0, np.cumsum(np.nan_to_num(time_s[keep]))) / 60,
                         color=color, linewidth=1.6 if dashed else 1.2, linestyle="--" if dashed else "-",
                         label=name)
        for ax in (speed_ax, time_ax):
            ax.grid(color="#e0dfdb", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors="#52514e", labelsize=8)
        speed_ax.set_title(f"{shape_label(key)}: mean speed over each segment, waits included", fontsize=10,
                           loc="left")
        speed_ax.set_ylabel("mph", fontsize=9)
        speed_ax.set_ylim(0, None)
        time_ax.set_title(f"{shape_label(key)}: cumulative time along the route (the model's leaves out "
                          "timepoint holds; the observed includes them)", fontsize=10, loc="left")
        time_ax.set_ylabel("minutes", fontsize=9)
        time_ax.set_xlabel("miles along the shape", fontsize=9)
        time_ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Map what fitted runs of the bus position model learned.")
    parser.add_argument("runs", nargs="+", help="Fits (.npz), folders of them, or notebook experiment ids (E009)")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help=f"Data directory (default: {DATA_PATH})")
    parser.add_argument("--output", type=Path, help="HTML file (default: model_runs.html in the data directory)")
    parser.add_argument("--shape-id", nargs="+", help="Only runs on these GTFS shape ids")
    parser.add_argument("--match", help="Only runs whose name contains this")
    parser.add_argument("--start-values", action="store_true", help="Plot each run's starting values, not its fit")
    parser.add_argument("--cell-ft", type=float,
                        help="Cell size for fits that don't record theirs (default: judged from their starting "
                        "speeds, 25 or 12.5 ft)")
    parser.add_argument("--serve", nargs="?", type=int, const=DEFAULT_SERVE_PORT, metavar="PORT",
                        help=f"After writing, serve the map over HTTP (default port: {DEFAULT_SERVE_PORT})")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        paths = fit_paths(args.runs, EXPERIMENTS)
    except ValueError as e:
        sys.exit(str(e))
    fits: list[tuple[str, SavedFit]] = []
    for path in paths:
        name = run_name(path) + (" (start)" if args.start_values else "")
        if args.match and args.match not in name:
            continue
        fit = load_fit(path, "start" if args.start_values else "fitted")
        if args.shape_id and shape_label(fit.layout_key) not in args.shape_id:
            continue
        fits.append((name, fit))
    if not fits:
        sys.exit("no runs to plot")

    path = db_path(args.data_path)
    if not path.exists():
        sys.exit(f"no database at {path}")
    blob = latest_signals_blob(args.data_path)
    if blob is None:
        sys.exit("no OSM signals; run scripts/fetch_osm_signals.py first")
    data = FitData(db.connect(path, read_only=True), args.data_path, load_signals(blob))

    runs: list[RunDrawing] = []
    observed: dict[str, ObservedDrawing] = {}
    for name, fit in fits:
        try:
            inputs = data.inputs(fit, args.cell_ft)
        except ValueError as e:
            print(f"skipping {name}: {e}")
            continue
        timepoints = frozenset(int(j) for t in inputs.trips for j in np.flatnonzero(t.sched_steps != NO_HOLD))
        runs.append(RunDrawing(name, fit, parse_fit_log(fit.path.with_suffix(".log")), inputs.layout,
                               inputs.geometry, timepoints))
        if fit.layout_key not in observed:
            # Observed on the trimmed trips, whether or not this fit was trimmed.
            layout, trips = data.layout(fit.layout_key, inputs.full_layout.cell_ft, fit.max_advance)
            trips = trim_terminal_waits(trips, end_ft=layout.n_cells * layout.cell_ft)
            observed[fit.layout_key] = ObservedDrawing(
                f"{shape_label(fit.layout_key)} ({len(trips)} trips, trimmed)", layout, inputs.geometry,
                observed_segments(layout, trips), len(trips))
    if not runs:
        sys.exit("no runs could be drawn")

    output: Path = args.output or args.data_path / "model_runs.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    fmap = plot_model_runs(runs, list(observed.values()), profile_figure(runs, observed))
    fmap.save(str(output))
    print(f"Wrote {len(runs)} runs on {len(observed)} shapes to {output}")
    if args.serve is not None:
        serve(output, args.serve)


if __name__ == "__main__":
    main()
