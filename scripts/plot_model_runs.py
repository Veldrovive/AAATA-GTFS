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
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, db_path
from aaata_gtfs.geometry import ShapeGeometry
from aaata_gtfs.model.chain import NO_HOLD
from aaata_gtfs.model.data import TripObservations, observed_segment_speeds, trim_terminal_waits, trip_observations
from aaata_gtfs.model.layout import CELL_FT, Layout, build_layout
from aaata_gtfs.model.summary import SavedFit, load_fit, observed_segments, parse_fit_log, saved_params
from aaata_gtfs.osm import latest_signals_blob, lights_on_shape, load_signals
from aaata_gtfs.queries import data_time_range
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs
from aaata_gtfs.trips import Trajectory, reconstruct_from_db
from aaata_gtfs.visualization.model_runs import ObservedDrawing, RunDrawing, plot_model_runs
from aaata_gtfs.visualization.serve import DEFAULT_SERVE_PORT, serve

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO / "notebook" / "experiments"
#: Line colors for runs on one route, in this fixed order (reference categorical palette).
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OBSERVED_COLOR = "#0b0b0b"


def fit_paths(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_file():
            paths.append(p)
        elif p.is_dir():
            paths += sorted(p.glob("*.npz")) + sorted(p.glob("runs/*.npz"))
        elif item.upper().startswith("E") and item[1:].isdigit():
            found = sorted(EXPERIMENTS.glob(f"E{int(item[1:]):03d}-*/runs/*.npz"))
            if not found:
                sys.exit(f"no fits for experiment {item} under {EXPERIMENTS}")
            paths += found
        else:
            sys.exit(f"not a fit, folder or experiment id: {item}")
    return list(dict.fromkeys(paths))


def run_name(path: Path) -> str:
    """`E010 shp-4-55-segments` for a fit in the notebook, else the file's stem."""
    parts = path.resolve().parts
    if "experiments" in parts and path.parent.name == "runs":
        return f"{path.parent.parent.name.split('-')[0]} {path.stem}"
    return path.stem


def shape_label(key: str) -> str:
    return key.rsplit(":", 1)[-1]


def main_geometries(trajectories: list[Trajectory]) -> dict[str, tuple[ShapeGeometry, list[Trajectory]]]:
    """Per geometry key, the trajectories with its most common stop list (as
    `fit_shape.py` picks the largest group)."""
    groups: dict[tuple[str, tuple[str, ...]], list[Trajectory]] = defaultdict(list)
    for t in trajectories:
        groups[(t.geometry.key, tuple(s.stop_id for s in t.geometry.stops))].append(t)
    out: dict[str, tuple[ShapeGeometry, list[Trajectory]]] = {}
    for (key, _), group in sorted(groups.items(), key=lambda g: -len(g[1])):
        out.setdefault(key, (group[0].geometry, group))
    return out


def guess_cell_ft(fit: SavedFit, layout: Layout, trips: list[TripObservations]) -> float:
    """The cell size of a fit that doesn't record it: of 25 and 12.5 ft, the one
    that makes its starting speeds (set from the pings) match the pings' speeds."""
    with np.load(fit.path) as f:
        start = saved_params(f, "start")
    cells_per_s = float(np.median(start.move_probs @ np.arange(start.move_probs.shape[1])))
    ftps = float(np.median(observed_segment_speeds(layout, trips)))
    return min((CELL_FT, CELL_FT / 2), key=lambda c: abs(np.log(cells_per_s * c / ftps)))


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

    fits: list[tuple[str, SavedFit]] = []
    for path in fit_paths(args.runs):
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
    session = db.connect(path, read_only=True)
    data_range = data_time_range(session)
    if data_range is None:
        sys.exit("no positions in the database")
    static = StaticGtfs(session)
    trajectories = reconstruct_from_db(session, GeometryResolver(session, static, args.data_path),
                                       *data_range).trajectories
    geometries = main_geometries(trajectories)
    signals = load_signals(blob)

    layouts: dict[tuple[str, float, int], tuple[Layout, list[TripObservations]]] = {}
    runs: list[RunDrawing] = []
    observed: dict[str, ObservedDrawing] = {}

    def layout_for(key: str, cell_ft: float, max_advance: int) -> tuple[Layout, list[TripObservations]]:
        """The layout `fit_shape.py` builds for this shape, and its trimmed trips."""
        if (key, cell_ft, max_advance) not in layouts:
            geometry, group = geometries[key]
            layout = build_layout(geometry, lights_on_shape(geometry, signals), cell_ft, max_advance)
            trips = [trip_observations(t, layout, static) for t in group]
            layouts[key, cell_ft, max_advance] = layout, trim_terminal_waits(trips, end_ft=layout.n_cells * cell_ft)
        return layouts[key, cell_ft, max_advance]

    for name, fit in fits:
        if fit.layout_key not in geometries:
            print(f"skipping {name}: no trips on {fit.layout_key} in this data")
            continue
        geometry = geometries[fit.layout_key][0]
        cell_ft = fit.cell_ft
        if cell_ft is None:
            if args.cell_ft is not None:
                cell_ft = args.cell_ft
            else:
                layout, trips = layout_for(fit.layout_key, CELL_FT, fit.max_advance)
                cell_ft = guess_cell_ft(fit, layout, trips)
                print(f"{name}: {cell_ft:g} ft cells, judged from its starting speeds (the fit doesn't record it)")
        layout, trips = layout_for(fit.layout_key, cell_ft, fit.max_advance)
        timepoints = frozenset(int(j) for t in trips for j in np.flatnonzero(t.sched_steps != NO_HOLD)
                               if fit.holds)
        layout = layout.keep_elements(fit.kinds)
        p = fit.params
        if p.move_probs.shape[0] != layout.n_segments or len(p.p_stop) != len(layout.stops):
            print(f"skipping {name}: its parameters don't fit the layout rebuilt from this data "
                  f"({p.move_probs.shape[0]} segments vs {layout.n_segments}; a different cell size? "
                  f"try --cell-ft)")
            continue
        runs.append(RunDrawing(name, fit, parse_fit_log(fit.path.with_suffix(".log")), layout, geometry, timepoints))
        if fit.layout_key not in observed:
            observed[fit.layout_key] = ObservedDrawing(
                f"{shape_label(fit.layout_key)} ({len(trips)} trips, trimmed)", layout, geometry,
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
