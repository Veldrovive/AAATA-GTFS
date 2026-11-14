"""Observations for the particle model.

`ParticleTrip` parallels the grid model's `TripObservations`, but carries a
scheduled departure for **every** stop of the layout (the particle model can
hold at any stop, with probability `p_hold_j`), and which stops are
timepoints. `TripBatch` is the padded form the filters take.

`real_trips` prepares one shape's real trips exactly as `scripts/fit_shape.py`
does for the grid model (the same grouping by layout, the same filtering
stage `model.data.trim_terminal_waits`), keeping each trip's grid-model
`TripObservations` alongside, so that splits and scores can be shared.
"""

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import numpy as np

from datetime import datetime

from aaata_gtfs.config import LOCAL_TZ
from aaata_gtfs.model.chain import NO_HOLD
from aaata_gtfs.model.data import TripObservations, trim_terminal_waits, trip_observations
from aaata_gtfs.model.layout import CELL_FT, MAX_ADVANCE, Layout, build_layout, n_cells_for
from aaata_gtfs.model.particle.layout import ParticleLayout, build_particle_layout
from aaata_gtfs.model.particle.params import DAY_S
from aaata_gtfs.osm import Signal, lights_on_shape
from aaata_gtfs.service_dates import schedule_ts
from aaata_gtfs.static_gtfs import StaticGtfs
from aaata_gtfs.trips import Trajectory


@dataclass(frozen=True)
class ParticleTrip:
    """One trip's observations: distances at steps (seconds) after its first fix."""

    steps: np.ndarray  # int, increasing, starting at 0
    dist_ft: np.ndarray
    #: For each of the layout's stops, the step of its scheduled departure
    #: (`NO_HOLD` if unknown).
    sched_steps: np.ndarray
    #: For each of the layout's stops, whether it's a timepoint.
    timepoint: np.ndarray
    start_ts: int = 0
    trip_id: str | None = None
    service_date: str | None = None
    vehicle_id: str | None = None
    #: Simulated trips only: the noise-free distance at every step.
    true_dist_ft: np.ndarray | None = None


def particle_trip(trajectory: Trajectory, layout: ParticleLayout, static: StaticGtfs) -> ParticleTrip:
    """A trajectory's raw projected distances, with every stop's scheduled departure."""
    start = trajectory.start_ts
    trip = static.trip(trajectory.trip_id, trajectory.service_date)
    stop_times = {} if trip is None else {
        st.stop_sequence: st for st in static.stop_times(trip.version, trajectory.trip_id)
    }
    sched, timepoint = [], []
    for stop in layout.stops:
        st = stop_times.get(stop.stop_sequence) if stop.stop_sequence is not None else None
        if st is None or st.departure_s is None:
            sched.append(NO_HOLD)
        else:
            sched.append(math.ceil(schedule_ts(trajectory.service_date, st.departure_s) - start))
        timepoint.append(st is not None and st.timepoint == 1)
    steps = np.array([p.fix_ts - start for p in trajectory.pings], dtype=int)
    dist = np.array([p.raw_dist_ft for p in trajectory.pings], dtype=float)
    keep = np.concatenate([[True], np.diff(steps) > 0])  # one ping per second
    return ParticleTrip(steps[keep], dist[keep], np.array(sched, dtype=int), np.array(timepoint, dtype=bool),
                        start, trajectory.trip_id, trajectory.service_date, trajectory.vehicle_id)


def trimmed_like(trip: ParticleTrip, trimmed: TripObservations, original: TripObservations) -> ParticleTrip:
    """`trip` cut to the pings `trimmed` (a filtering stage's output for
    `original`, the same trajectory on the grid model's layout) kept, with its
    steps and schedules shifted to start at 0 as the stage shifts them (a hold
    already over is none)."""
    offset = trimmed.start_ts - original.start_ts
    keep = (trip.steps >= offset) & (trip.steps <= offset + int(trimmed.steps[-1]))
    sched = np.where(trip.sched_steps == NO_HOLD, NO_HOLD, trip.sched_steps - offset)
    return replace(trip, steps=trip.steps[keep] - offset, dist_ft=trip.dist_ft[keep],
                   sched_steps=np.where(sched < 0, NO_HOLD, sched), start_ts=trip.start_ts + offset,
                   true_dist_ft=None if trip.true_dist_ft is None else trip.true_dist_ft[offset:])


def trim_terminals(trip: ParticleTrip, length_ft: float, cell_ft: float = CELL_FT) -> ParticleTrip | None:
    """The filtering stage `model.data.trim_terminal_waits` applied to one
    trip (with the end of the grid layout `fit_shape.py` would build for a
    shape of `length_ft`), or None if it drops the trip."""
    obs = TripObservations(trip.steps, trip.dist_ft, trip.sched_steps, trip.start_ts)
    kept = trim_terminal_waits([obs], end_ft=n_cells_for(length_ft, cell_ft) * cell_ft)
    return trimmed_like(trip, kept[0], obs) if kept else None


@dataclass(frozen=True)
class RealTrips:
    """One shape's real trips for the particle model, each with its grid-model observations."""

    layout: ParticleLayout
    grid_layout: Layout
    trips: list[ParticleTrip]
    observations: list[TripObservations]  # the same trips (and pings) for the grid model's helpers


def real_trips(
    trajectories: Sequence[Trajectory], signals: Sequence[Signal], static: StaticGtfs, shape_id: str | None = None,
    trim: bool = True, cell_ft: float = CELL_FT, max_advance: int = MAX_ADVANCE,
) -> RealTrips | None:
    """The trips of one layout (shape and stop list): `shape_id`'s, or the
    layout with the most trajectories, chosen exactly as `model.data.by_layout`
    and `scripts/fit_shape.py` choose it. With `trim`, the filtering stage
    `trim_terminal_waits` (`fit_shape.py --trim-terminals`, with the grid
    layout's end) is applied to each trip's grid observations and the same
    pings are kept for the particle model. So, for the same data and seed, the
    trip list (and so a seeded split of it) is the grid model's. None if no
    trajectory matches."""
    groups: dict[tuple[str, tuple[str, ...]], list[Trajectory]] = {}
    for t in trajectories:
        groups.setdefault((t.geometry.key, tuple(s.stop_id for s in t.geometry.stops)), []).append(t)
    candidates = [g for g in groups.values() if shape_id is None or g[0].geometry.key.endswith(f":{shape_id}")]
    if not candidates:
        return None
    chosen = max(candidates, key=len)
    geometry = chosen[0].geometry
    lights = lights_on_shape(geometry, signals)
    grid = build_layout(geometry, lights, cell_ft, max_advance)
    layout = build_particle_layout(geometry, lights)
    trips, observations = [], []
    for trajectory in chosen:
        obs = trip_observations(trajectory, grid, static)
        trip = particle_trip(trajectory, layout, static)
        if trim:
            kept = trim_terminal_waits([obs], end_ft=grid.n_cells * grid.cell_ft)
            if not kept:
                continue
            trip, obs = trimmed_like(trip, kept[0], obs), kept[0]
            if len(trip.steps) < 2:  # (pings in the same second count once here)
                continue
        trips.append(trip)
        observations.append(obs)
    return RealTrips(layout, grid, trips, observations)


def split_trips[T](items: Sequence[T], service_dates: Sequence[str | None], holdout: float, seed: int,
                   val_dates: Collection[str] = (), max_train: int | None = None
                   ) -> tuple[list[T], list[T], list[T]]:
    """(train, validation, test) as `scripts/fit_shape.py` / `fit_network.py`
    split a shape's trips: a seeded random `holdout` share is the test set,
    then the rest's trips on `val_dates` are validation
    (`network_params.split_validation_days`), and training is the rest, cut
    to `max_train`."""
    order = np.random.default_rng(seed).permutation(len(items))
    n_test = round(holdout * len(items))
    test = [items[i] for i in order[:n_test]]
    rest = order[n_test:]
    train = [items[i] for i in rest if service_dates[i] not in val_dates]
    val = [items[i] for i in rest if service_dates[i] in val_dates]
    return train[:max_train], val, test


def tod_code(start_ts: float) -> int:
    """A trip's time code for the time-of-day offsets (`params.tod_bin`): the
    local seconds after midnight at its step 0, plus `DAY_S` on a weekend."""
    local = datetime.fromtimestamp(start_ts, LOCAL_TZ)
    return local.hour * 3600 + local.minute * 60 + local.second + (DAY_S if local.weekday() >= 5 else 0)


@dataclass(frozen=True)
class TripBatch:
    """Trips padded to a common number of steps (numpy)."""

    y: np.ndarray  # [B, n_steps + 1] float, distance where observed (0 elsewhere)
    mask: np.ndarray  # [B, n_steps + 1] bool
    last: np.ndarray  # [B] each trip's last observed step
    sched: np.ndarray  # [B, n_stops] (NO_HOLD = -1)
    tod: np.ndarray | None = None  # [B] time codes (`tod_code`); None: all 0

    @property
    def tod_codes(self) -> np.ndarray:
        return np.zeros(self.size, dtype=np.int64) if self.tod is None else np.asarray(self.tod, dtype=np.int64)

    @property
    def size(self) -> int:
        return self.y.shape[0]

    @property
    def n_steps(self) -> int:
        return self.y.shape[1] - 1

    def n_scored(self) -> int:
        """Observations scored by the likelihood (all but each trip's first)."""
        return int(self.mask.sum()) - self.size

    def repeats(self) -> np.ndarray:
        """`[B, n_steps + 1]`: pings that repeat their trip's previous ping exactly (`repeat_flags`)."""
        return repeat_flags(self.y, self.mask)


def repeat_flags(y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """`[B, T + 1]` bool: observed, not the trip's first ping, and exactly
    equal to the trip's previous observed distance (a held fix)."""
    out = np.zeros(mask.shape, dtype=bool)
    for b in range(mask.shape[0]):
        t = np.flatnonzero(mask[b])
        out[b, t[1:]] = y[b, t[1:]] == y[b, t[:-1]]
    return out


def make_trip_batch(steps: Sequence[np.ndarray], dist_ft: Sequence[np.ndarray], sched: Sequence[np.ndarray],
                    n_steps: int | None = None, tod: Sequence[int] | None = None) -> TripBatch:
    """Padded to the longest trip, or to `n_steps` (at least that)."""
    longest = max(int(s[-1]) for s in steps)
    n_steps = longest if n_steps is None else max(n_steps, longest)
    b = len(steps)
    y = np.zeros((b, n_steps + 1))
    mask = np.zeros((b, n_steps + 1), dtype=bool)
    for i, (s, d) in enumerate(zip(steps, dist_ft)):
        y[i, s] = d
        mask[i, s] = True
    return TripBatch(y, mask, np.array([int(s[-1]) for s in steps], dtype=np.int64),
                     np.stack([np.asarray(x, dtype=np.int64) for x in sched]) if b else np.zeros((0, 0), dtype=np.int64),
                     None if tod is None else np.asarray(tod, dtype=np.int64))


def batch_of(trips: Sequence[ParticleTrip], n_steps: int | None = None) -> TripBatch:
    """The trips' batch, with their time codes (`tod_code` of `start_ts`)."""
    return make_trip_batch([t.steps for t in trips], [t.dist_ft for t in trips], [t.sched_steps for t in trips],
                           n_steps, [tod_code(t.start_ts) for t in trips])
