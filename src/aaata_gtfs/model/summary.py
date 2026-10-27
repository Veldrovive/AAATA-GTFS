"""What a fitted model says about a route, in physical units, next to what the pings say.

For plotting and checking fits (`scripts/plot_model_runs.py`): saved fits
(`fit_shape.py --out`) and their logs are read back (`load_fit`,
`parse_fit_log`), the parameters are turned into per-segment speeds and times
and per-element delays (`segment_summary`, `element_summary`), and the same
quantities are measured from the trips (`observed_segments`).

Segment `s` runs from its first cell's start to the next segment's; an element
(stop or light) sits in the first cell of the segment after it, so the time a
bus waits there counts towards that segment, in the model and in the pings.
Timepoint holds depend on the schedule, so the model's times leave them out;
the observed times include them.
"""

import re
import shlex
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from aaata_gtfs.model.chain import FTPS_PER_MPH, ModelParams
from aaata_gtfs.model.data import TripObservations
from aaata_gtfs.model.layout import CELL_FT, Layout
from aaata_gtfs.model.simulate import mean_phase_duration_s


#: `fit_shape.py --elements` values: the element kinds each keeps.
KINDS = {"all": ("stop", "light"), "stops": ("stop",), "lights": ("light",), "none": ()}


@dataclass(frozen=True)
class SavedFit:
    """A `fit_shape.py --out` file."""

    path: Path
    params: ModelParams
    layout_key: str
    #: The fit's cell size and whether it dropped stops and lights; from the
    #: file, else its command, else `None` (files saved before these were).
    cell_ft: float | None
    #: The element kinds the model has, and whether its stops hold at timepoints.
    kinds: tuple[str, ...]
    holds: bool
    trim_terminals: bool | None
    command: str | None
    code_version: str | None
    n_train: int
    n_test: int

    @property
    def segments_only(self) -> bool:
        return not self.kinds

    @property
    def max_advance(self) -> int:
        return self.params.move_probs.shape[1] - 1


def saved_params(arrays: "np.lib.npyio.NpzFile", prefix: str = "fitted") -> ModelParams:
    """The `ModelParams` saved under `prefix` (`fitted` or `start`)."""
    floats = {"sigma_ft", "outlier", "queue_exit", "light_queue_exit", "light_queue_ft"}
    values: dict[str, Any] = {}
    for field in fields(ModelParams):
        key = f"{prefix}_{field.name}"
        if key in arrays:
            values[field.name] = float(arrays[key]) if field.name in floats else arrays[key]
    return ModelParams(**values)


def load_fit(path: Path, prefix: str = "fitted") -> SavedFit:
    with np.load(path) as f:
        params = saved_params(f, prefix)
        command = str(f["command"]) if "command" in f else None
        args = shlex.split(command) if command else []

        def option(name: str) -> str | None:
            return args[args.index(name) + 1] if name in args[:-1] else None

        if "cell_ft" in f:
            cell_ft: float | None = float(f["cell_ft"])
        elif command is not None:
            cell_ft = float(option("--cell-ft") or CELL_FT)
        else:
            cell_ft = None
        trim = bool(f["trim_terminals"]) if "trim_terminals" in f else (
            "--trim-terminals" in args if command is not None else None)
        return SavedFit(
            path=path,
            params=params,
            layout_key=str(f["layout_key"]),
            cell_ft=cell_ft,
            # Else judged from the parameters: a model without stops or lights has none.
            kinds=(KINDS[str(f["elements"])] if "elements" in f
                   else tuple(k for k, n in (("stop", len(params.p_stop)), ("light", len(params.p_red))) if n)),
            holds=bool(f["holds"]) if "holds" in f else len(params.p_stop) > 0,
            trim_terminals=trim,
            command=command,
            code_version=str(f["code_version"]) if "code_version" in f else None,
            n_train=len(f["train_trip_id"]) if "train_trip_id" in f else 0,
            n_test=len(f["test_trip_id"]) if "test_trip_id" in f else 0,
        )


@dataclass(frozen=True)
class FitScores:
    """Scores printed in a `fit_shape.py` log."""

    train_ll: float | None = None
    test_ll: float | None = None
    start_test_ll: float | None = None
    #: Held-out forecast CRPS (ft) by horizon (s): the fitted model's and the constant-speed baseline's.
    crps_ft: dict[int, float] | None = None
    constant_crps_ft: dict[int, float] | None = None


_LL_ROW = re.compile(r"^\s+(start|fitted)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
#: `h n  |err| (coverage) CRPS` for fitted, start, then constant speed.
_FORECAST_ROW = re.compile(r"^\s*(\d+)\s+\d+\s+\d+\s+\([\d.na ]+\)\s+(\d+)\s+\d+\s+\([\d.na ]+\)\s+\d+"
                           r"\s+\d+\s+\([\d.na ]+\)\s+(\d+)\s*$")


def parse_fit_log(path: Path) -> FitScores:
    """The log-likelihoods and forecast scores in a fit's log (empty if missing)."""
    if not path.exists():
        return FitScores()
    lls: dict[str, tuple[float, float]] = {}
    crps: dict[int, float] = {}
    constant: dict[int, float] = {}
    for line in path.read_text(errors="replace").splitlines():
        if m := _LL_ROW.match(line):
            lls[m[1]] = (float(m[2]), float(m[3]))
        elif m := _FORECAST_ROW.match(line):
            crps[int(m[1])] = float(m[2])
            constant[int(m[1])] = float(m[3])
    fitted = lls.get("fitted")
    return FitScores(
        train_ll=fitted[0] if fitted else None,
        test_ll=fitted[1] if fitted else None,
        start_test_ll=lls["start"][1] if "start" in lls else None,
        crps_ft=crps or None,
        constant_crps_ft=constant or None,
    )


@dataclass(frozen=True)
class ElementSummary:
    kind: str  # "stop" or "light"
    ref: str
    dist_ft: float
    segment: int  # the segment it starts
    p_wait: float  # P(stop) or P(red)
    mean_wait_s: float  # given that it waits
    #: Mean delay per pass (s): 0 for the first stop, which a trip starts at.
    delay_s: float
    p_hold: float | None  # P(hold | early), timepoints of soft-hold fits only


@dataclass(frozen=True)
class SegmentSummary:
    """Per-segment arrays, `[n_segments]`."""

    start_ft: np.ndarray
    end_ft: np.ndarray
    #: Mean advance per step while free to move (0-cell steps included), as a speed.
    moving_mph: np.ndarray
    p_halt: np.ndarray  # P(advance 0 cells) per step while moving
    queue_entry: np.ndarray  # mean over the segment's cells (0 without a queue)
    queue_share: np.ndarray  # long-run share of time queued, away from elements
    #: Expected time to cross (s): moving and queueing, plus the wait at the
    #: element starting it; holds left out.
    time_s: np.ndarray
    element_delay_s: np.ndarray

    @property
    def length_ft(self) -> np.ndarray:
        return self.end_ft - self.start_ft

    @property
    def overall_mph(self) -> np.ndarray:
        """Length over expected time: the mean speed, waits included (NaN if empty)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.length_ft > 0, self.length_ft / self.time_s / FTPS_PER_MPH, np.nan)


def segment_bounds_ft(layout: Layout) -> tuple[np.ndarray, np.ndarray]:
    """Each segment's start and end (ft). A segment can be empty (an element in
    the first cell leaves segment 0 with none)."""
    cells = np.sort(np.array([e.cell for e in layout.elements] + list(layout.boundaries), dtype=int))
    starts = np.concatenate([[0], cells]) * layout.cell_ft
    ends = np.append(starts[1:], layout.end_cell * layout.cell_ft)
    return starts.astype(float), ends.astype(float)


def element_summary(params: ModelParams, layout: Layout) -> list[ElementSummary]:
    segment = layout.segment_of_cell()
    out = []
    light_wait = mean_phase_duration_s(params.light_pi, params.light_q)
    dwell = mean_phase_duration_s(params.dwell_pi, params.dwell_q)
    i = j = 0
    for e in layout.elements:
        if e.kind == "light":
            p, wait, hold = float(params.p_red[i]), float(light_wait[i]), None
            i += 1
        else:
            p, wait = float(params.p_stop[j]), float(dwell[j])
            hold = None if params.p_hold is None else float(params.p_hold[j])
            j += 1
        delay = 0.0 if e.cell == 0 else p * wait
        out.append(ElementSummary(e.kind, e.ref, e.dist_ft, int(segment[e.cell]), p, wait, delay, hold))
    return out


def segment_summary(params: ModelParams, layout: Layout) -> SegmentSummary:
    """Each segment's expected speeds and crossing time under the fitted chain.

    A moving bus advances `E[j]` cells per step; with a queue (entry `a`, exit
    `r` per step, per cell) it is moving a share `r / (a + r)` of the time, and
    a queued bus advances only as it leaves, so the mean advance per step is
    `E[j] r / (a + r)`. Time per cell is the inverse, summed over the segment's
    cells (an approximation: it ignores moves stopping short at elements).
    """
    n_seg, cell = layout.n_segments, layout.cell_ft
    segment = layout.segment_of_cell()[:-1]  # the end cell is the trip's end
    advance = params.move_probs @ np.arange(layout.max_advance + 1)  # cells per step, per segment
    entry, exit_ = params.queue_by_cell(layout)
    entry, exit_ = entry[:-1], exit_[:-1]
    per_step = advance[segment] * exit_ / (entry + exit_)
    cell_time = np.where(per_step > 0, 1 / np.maximum(per_step, 1e-12), np.inf)
    starts, ends = segment_bounds_ft(layout)
    lengths = np.bincount(segment, minlength=n_seg)
    delays = np.zeros(n_seg)
    for e in element_summary(params, layout):
        delays[e.segment] += e.delay_s
    queue_share = entry / (entry + exit_)
    return SegmentSummary(
        start_ft=starts,
        end_ft=ends,
        moving_mph=advance * cell / FTPS_PER_MPH,
        p_halt=params.move_probs[:, 0],
        queue_entry=np.bincount(segment, entry, minlength=n_seg) / np.maximum(lengths, 1),
        queue_share=np.bincount(segment, queue_share, minlength=n_seg) / np.maximum(lengths, 1),
        time_s=np.bincount(segment, cell_time, minlength=n_seg) + delays,
        element_delay_s=delays,
    )


@dataclass(frozen=True)
class ObservedSegments:
    """Per-segment crossing times measured from trips, `[n_segments]`."""

    start_ft: np.ndarray
    end_ft: np.ndarray
    mean_time_s: np.ndarray  # NaN where no trip crossed
    n_trips: np.ndarray

    @property
    def overall_mph(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.end_ft - self.start_ft) / self.mean_time_s / FTPS_PER_MPH


def boundary_times(trip: TripObservations, boundaries_ft: np.ndarray) -> np.ndarray:
    """When the trip first reached each distance (s after its start), linear
    between pings (distances made non-decreasing); NaN outside its pings."""
    y = np.maximum.accumulate(trip.dist_ft)
    t = trip.steps.astype(float)
    out = np.full(len(boundaries_ft), np.nan)
    k = np.searchsorted(y, boundaries_ft, side="left")  # first ping at or past each boundary
    ok = (k > 0) & (k < len(y))
    k1 = k[ok]
    y0, y1, t0, t1 = y[k1 - 1], y[k1], t[k1 - 1], t[k1]
    out[ok] = t0 + (t1 - t0) * (boundaries_ft[ok] - y0) / np.maximum(y1 - y0, 1e-9)
    out[boundaries_ft == y[0]] = t[0]
    return out


def observed_segments(layout: Layout, trips: list[TripObservations]) -> ObservedSegments:
    """Each segment's mean crossing time over the trips that crossed it whole
    (from first reaching its start to first reaching its end), so waits at the
    element starting it, queues and holds all count."""
    n_seg = layout.n_segments
    starts, ends = segment_bounds_ft(layout)
    total, count = np.zeros(n_seg), np.zeros(n_seg, dtype=int)
    for trip in trips:
        times = boundary_times(trip, np.append(starts, ends[-1]))
        crossing = np.diff(times)
        ok = np.isfinite(crossing) & (ends > starts)
        total[ok] += crossing[ok]
        count[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
    return ObservedSegments(starts, ends, mean, count)
