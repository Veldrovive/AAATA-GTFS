"""Saved fits back on their data: the layout and trips `fit_shape.py` fitted on.

Used by the scripts that look at fits after the fact (`plot_model_runs.py`,
`score_fits.py`). `FitData` reconstructs trips once and rebuilds, for each saved
fit, the layout and trips exactly as `fit_shape.py` did: the shape's largest
group of trajectories, its cell size, trimmed of terminal layovers if the fit
was, with the fit's elements and holds.
"""

import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlmodel import Session

from aaata_gtfs.geometry import ShapeGeometry
from aaata_gtfs.model.data import (
    TripObservations, keep_elements, observed_segment_speeds, trim_terminal_waits, trip_observations,
)
from aaata_gtfs.model.layout import CELL_FT, Layout, build_layout
from aaata_gtfs.model.summary import SavedFit, saved_params
from aaata_gtfs.osm import Signal, lights_on_shape
from aaata_gtfs.queries import data_time_range
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs
from aaata_gtfs.trips import Trajectory, reconstruct_from_db

log = logging.getLogger(__name__)


def fit_paths(inputs: Sequence[str], experiments: Path) -> list[Path]:
    """Saved fits named by file, folder (its `*.npz` and `runs/*.npz`), or
    notebook experiment id (`E009`: every fit in `experiments/E009-*/runs`)."""
    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_file():
            paths.append(p)
        elif p.is_dir():
            paths += sorted(p.glob("*.npz")) + sorted(p.glob("runs/*.npz"))
        elif item.upper().startswith("E") and item[1:].isdigit():
            found = sorted(experiments.glob(f"E{int(item[1:]):03d}-*/runs/*.npz"))
            if not found:
                raise ValueError(f"no fits for experiment {item} under {experiments}")
            paths += found
        else:
            raise ValueError(f"not a fit, folder or experiment id: {item}")
    return list(dict.fromkeys(paths))


def run_name(path: Path) -> str:
    """`E010 shp-4-55-segments` for a fit in the notebook, else the file's stem."""
    if "experiments" in path.resolve().parts and path.parent.name == "runs":
        return f"{path.parent.parent.name.split('-')[0]} {path.stem}"
    return path.stem


def shape_label(key: str) -> str:
    return key.rsplit(":", 1)[-1]


@dataclass(frozen=True)
class FitInputs:
    """A saved fit with the layout and trips it was fitted on."""

    fit: SavedFit
    geometry: ShapeGeometry
    #: The shape's full layout (all elements) and trips (trimmed if the fit was), as
    #: `by_layout` builds them: their `sched_steps` index `full_layout.stops`.
    full_layout: Layout
    full_trips: list[TripObservations]
    #: The fit's own layout and trips (`keep_elements`).
    layout: Layout
    trips: list[TripObservations]

    def split(self, which: str = "test") -> tuple[list[TripObservations], list[TripObservations]]:
        """The fit's held-out (or `train`) trips: (model's, full) in the same order."""
        with np.load(self.fit.path) as f:
            ids = set(zip(f[f"{which}_trip_id"].tolist(), f[f"{which}_service_date"].tolist()))
        keep = [i for i, t in enumerate(self.trips) if (t.trip_id, t.service_date) in ids]
        return [self.trips[i] for i in keep], [self.full_trips[i] for i in keep]


class FitData:
    """Trips reconstructed once from the database, to rebuild saved fits' inputs."""

    def __init__(self, session: Session, data_path: Path, signals: Sequence[Signal]) -> None:
        data_range = data_time_range(session)
        if data_range is None:
            raise ValueError("no positions in the database")
        self.static = StaticGtfs(session)
        resolver = GeometryResolver(session, self.static, data_path)
        trajectories = reconstruct_from_db(session, resolver, *data_range).trajectories
        groups: dict[tuple[str, tuple[str, ...]], list[Trajectory]] = defaultdict(list)
        for t in trajectories:
            groups[(t.geometry.key, tuple(s.stop_id for s in t.geometry.stops))].append(t)
        # Per geometry key, its largest group (as `fit_shape.py` picks).
        self.groups: dict[str, list[Trajectory]] = {}
        for (key, _), group in sorted(groups.items(), key=lambda g: -len(g[1])):
            self.groups.setdefault(key, group)
        self.signals = signals
        self._layouts: dict[tuple[str, float, int], tuple[Layout, list[TripObservations]]] = {}

    def layout(self, key: str, cell_ft: float, max_advance: int) -> tuple[Layout, list[TripObservations]]:
        """A shape's full layout and its (untrimmed) trips."""
        if (key, cell_ft, max_advance) not in self._layouts:
            geometry = self.groups[key][0].geometry
            layout = build_layout(geometry, lights_on_shape(geometry, self.signals), cell_ft, max_advance)
            trips = [trip_observations(t, layout, self.static) for t in self.groups[key]]
            self._layouts[key, cell_ft, max_advance] = layout, trips
        return self._layouts[key, cell_ft, max_advance]

    def guess_cell_ft(self, fit: SavedFit) -> float:
        """The cell size of a fit that doesn't record it: of 25 and 12.5 ft, the one
        that makes its starting speeds (set from the pings) match the pings' speeds."""
        layout, trips = self.layout(fit.layout_key, CELL_FT, fit.max_advance)
        with np.load(fit.path) as f:
            start = saved_params(f, "start")
        cells_per_s = float(np.median(start.move_probs @ np.arange(start.move_probs.shape[1])))
        ftps = float(np.median(observed_segment_speeds(layout, trips)))
        return min((CELL_FT, CELL_FT / 2), key=lambda c: abs(np.log(cells_per_s * c / ftps)))

    def inputs(self, fit: SavedFit, cell_ft: float | None = None, trimmed: bool = True) -> FitInputs:
        """The fit's inputs. `cell_ft` and `trimmed` are for fits that don't record
        theirs (else the cell size is judged from the fit's starting speeds).
        Raises `ValueError` if the shape isn't in the data or the parameters
        don't fit the rebuilt layout."""
        if fit.layout_key not in self.groups:
            raise ValueError(f"no trips on {fit.layout_key} in this data")
        if fit.cell_ft is not None:
            cell_ft = fit.cell_ft
        elif cell_ft is None:
            cell_ft = self.guess_cell_ft(fit)
            log.info("%s: %g ft cells, judged from its starting speeds", fit.path.name, cell_ft)
        full_layout, trips = self.layout(fit.layout_key, cell_ft, fit.max_advance)
        if fit.trim_terminals if fit.trim_terminals is not None else trimmed:
            trips = trim_terminal_waits(trips, end_ft=full_layout.n_cells * cell_ft)
        layout, model_trips = keep_elements(full_layout, trips, fit.kinds, fit.holds)
        p = fit.params
        if p.move_probs.shape[0] != layout.n_segments or len(p.p_stop) != len(layout.stops):
            raise ValueError(f"its parameters don't fit the layout rebuilt from this data ({p.move_probs.shape[0]} "
                             f"segments vs {layout.n_segments}; a different cell size?)")
        return FitInputs(fit, self.groups[fit.layout_key][0].geometry, full_layout, trips, layout, model_trips)
