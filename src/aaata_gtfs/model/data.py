"""Observations for the model: trajectories as (step, distance) series on a layout."""

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import numpy as np

from aaata_gtfs.model.chain import FTPS_PER_MPH, N_PHASES, NO_HOLD, ModelParams, advance_probs, default_params
from aaata_gtfs.model.layout import CELL_FT, MAX_ADVANCE, Layout, build_layout
from aaata_gtfs.osm import Signal, lights_on_shape
from aaata_gtfs.service_dates import schedule_ts
from aaata_gtfs.static_gtfs import StaticGtfs
from aaata_gtfs.trips import Trajectory


@dataclass(frozen=True)
class TripObservations:
    """One trip's observations: distances at steps (seconds) after its first fix."""

    steps: np.ndarray  # int, increasing, starting at 0
    dist_ft: np.ndarray
    #: For each of the layout's stops, the step of its scheduled departure if
    #: it's a timepoint (the bus holds until then), else `NO_HOLD`.
    sched_steps: np.ndarray
    start_ts: int = 0
    trip_id: str | None = None
    service_date: str | None = None
    vehicle_id: str | None = None
    #: Simulated trips only: the noise-free distance at every step.
    true_dist_ft: np.ndarray | None = None


def trip_observations(trajectory: Trajectory, layout: Layout, static: StaticGtfs) -> TripObservations:
    """A trajectory's raw projected distances (the model has its own noise
    model, so not the isotonic fit), with its timepoints' scheduled departures."""
    start = trajectory.start_ts
    trip = static.trip(trajectory.trip_id, trajectory.service_date)
    stop_times = {} if trip is None else {
        st.stop_sequence: st for st in static.stop_times(trip.version, trajectory.trip_id)
    }
    sched = []
    for stop in layout.stops:
        st = stop_times.get(stop.stop_sequence) if stop.stop_sequence is not None else None
        if st is None or st.timepoint != 1 or st.departure_s is None:
            sched.append(NO_HOLD)
        else:
            sched.append(math.ceil(schedule_ts(trajectory.service_date, st.departure_s) - start))
    return TripObservations(
        np.array([p.fix_ts - start for p in trajectory.pings], dtype=int),
        np.array([p.raw_dist_ft for p in trajectory.pings], dtype=float),
        np.array(sched, dtype=int),
        start, trajectory.trip_id, trajectory.service_date, trajectory.vehicle_id,
    )



def trim_terminal_waits(
    trips: Sequence[TripObservations], still_ft: float = 25.0, end_ft: float | None = None,
    end_zone_ft: float = 250.0,
) -> list[TripObservations]:
    """A filtering stage: each trip without the stationary pings before it
    first moves (keeping the last, so it starts at departure) and after it
    comes to rest at the end of its pings (keeping the first). With `end_ft`
    (the route's length), also without the pings after the first within
    `end_zone_ft` of the end: buses lay over at the last stop or a bay short
    of the shape's end, drifting more than `still_ft`. Layovers at the
    terminals often run past the scheduled departure, which the model can only
    explain as a long queue, and that misleads the queue's mean duration
    elsewhere. Trips left with fewer than two pings are dropped.
    """
    out = []
    for t in trips:
        n = len(t.steps)
        first = 0
        while first + 1 < n and abs(t.dist_ft[first + 1] - t.dist_ft[0]) < still_ft:
            first += 1
        last = n - 1
        if end_ft is not None:
            near_end = np.flatnonzero(t.dist_ft[first:] >= end_ft - end_zone_ft)
            if len(near_end):
                last = first + int(near_end[0])
        while last - 1 > first and abs(t.dist_ft[last - 1] - t.dist_ft[-1]) < still_ft:
            last -= 1
        if last - first < 1:
            continue
        offset = int(t.steps[first])
        sched = np.where(t.sched_steps == NO_HOLD, NO_HOLD, t.sched_steps - offset)
        out.append(replace(
            t,
            steps=t.steps[first:last + 1] - offset,
            dist_ft=t.dist_ft[first:last + 1],
            sched_steps=np.where(sched < 0, NO_HOLD, sched),  # a hold already over is none
            start_ts=t.start_ts + offset,
            true_dist_ft=None if t.true_dist_ft is None else t.true_dist_ft[offset:],
        ))
    return out


def keep_elements(
    layout: Layout, trips: Sequence[TripObservations], kinds: Collection[str], holds: bool = True,
) -> tuple[Layout, list[TripObservations]]:
    """The layout with only the elements of these kinds ("stop", "light";
    `Layout.keep_elements`: the same segments), and the trips' timepoint
    schedules to match: none without stops, and none with `holds=False` (the
    stops then never hold)."""
    def sched(t: TripObservations) -> np.ndarray:
        if "stop" not in kinds:
            return np.zeros(0, dtype=int)
        return t.sched_steps if holds else np.full_like(t.sched_steps, NO_HOLD)

    return layout.keep_elements(kinds), [replace(t, sched_steps=sched(t)) for t in trips]


def segments_only(
    layout: Layout, trips: Sequence[TripObservations],
) -> tuple[Layout, list[TripObservations]]:
    """The segments-only baseline: no stops, lights or holds (`keep_elements` of none)."""
    return keep_elements(layout, trips, ())


@dataclass(frozen=True)
class ObservationBatch:
    """Trips on one layout, padded to a common number of steps."""

    y: np.ndarray  # [B, n_steps + 1], distance where observed (0 elsewhere)
    mask: np.ndarray  # [B, n_steps + 1] bool
    sched_steps: np.ndarray  # [B, n_stops]

    @property
    def size(self) -> int:
        return self.y.shape[0]


def make_batch(trips: Sequence[TripObservations]) -> ObservationBatch:
    n_steps = max(int(t.steps[-1]) for t in trips)
    y = np.zeros((len(trips), n_steps + 1))
    mask = np.zeros((len(trips), n_steps + 1), dtype=bool)
    for b, t in enumerate(trips):
        y[b, t.steps] = t.dist_ft
        mask[b, t.steps] = True
    return ObservationBatch(y, mask, np.stack([t.sched_steps for t in trips]))


def by_layout(
    trajectories: Sequence[Trajectory],
    signals: Sequence[Signal],
    static: StaticGtfs,
    cell_ft: float = CELL_FT,
    max_advance: int = MAX_ADVANCE,
) -> list[tuple[Layout, list[TripObservations]]]:
    """Trajectories grouped by layout (shape and stop list), each with its
    observations; layouts in order of first appearance."""
    groups: dict[tuple[str, tuple[str, ...]], tuple[Layout, list[TripObservations]]] = {}
    for trajectory in trajectories:
        geometry = trajectory.geometry
        key = (geometry.key, tuple(s.stop_id for s in geometry.stops))
        if key not in groups:
            groups[key] = (build_layout(geometry, lights_on_shape(geometry, signals), cell_ft, max_advance), [])
        layout, trips = groups[key]
        trips.append(trip_observations(trajectory, layout, static))
    return list(groups.values())


def observed_segment_speeds(
    layout: Layout, trips: Sequence[TripObservations], prior_s: float = 30.0, min_speed_ftps: float = 0.0,
) -> np.ndarray:
    """Each segment's mean speed (ft/s) from the pings, for starting values.

    Between consecutive pings the bus is taken to move at a constant speed
    (distances made non-decreasing first), and each segment gets the distance
    and time spent on it. Intervals in which the bus moved less than a cell
    (dwells, reds, holds, layovers) are left out, since the model has states
    for those, as are intervals slower than `min_speed_ftps` (to estimate
    speeds while moving freely); the rest still include parts of some waits. Each segment is
    shrunk towards the route's speed by `prior_s` seconds' worth of it, which
    also covers segments no interval crosses."""
    n, cell = layout.n_cells, layout.cell_ft
    edges = np.arange(n + 1) * cell
    dist, time = np.zeros(n), np.zeros(n)
    for trip in trips:
        y = np.maximum.accumulate(np.clip(trip.dist_ft, 0.0, n * cell))
        for t0, t1, y0, y1 in zip(trip.steps[:-1], trip.steps[1:], y[:-1], y[1:]):
            moved = y1 - y0
            if moved < cell or moved < min_speed_ftps * (t1 - t0):
                continue
            c0, c1 = int(y0 // cell), min(int(y1 // cell), n - 1)
            overlap = np.minimum(edges[c0 + 1:c1 + 2], y1) - np.maximum(edges[c0:c1 + 1], y0)
            dist[c0:c1 + 1] += overlap
            time[c0:c1 + 1] += overlap * (t1 - t0) / moved
    segment = layout.segment_of_cell()
    seg_dist = np.bincount(segment, dist, minlength=layout.n_segments)
    seg_time = np.bincount(segment, time, minlength=layout.n_segments)
    route = dist.sum() / time.sum() if time.sum() > 0 else 15 * FTPS_PER_MPH
    return (seg_dist + prior_s * route) / (seg_time + prior_s)


def starting_params(
    layout: Layout, trips: Sequence[TripObservations], n_phases: int = N_PHASES, p_halt: float = 0.1,
    min_speed_mph: float = 0.0, queue: bool = False, light_queue_ft: float = 0.0, crawl: bool = False,
    soft_holds: bool = False,
) -> ModelParams:
    """`default_params` with each segment's movement set to its observed mean
    speed (`observed_segment_speeds`, at least 1 mph); with `queue` a queued
    state (entered 2% of moving steps, left after 10 s on average), and with
    `light_queue_ft` light approach zones (5% per step, 20 s); with `crawl`
    queued buses creep at ~0.3 cells per step; with `soft_holds` early buses
    hold with probability 0.8."""
    speeds = observed_segment_speeds(layout, trips, min_speed_ftps=min_speed_mph * FTPS_PER_MPH)
    move = np.stack([advance_probs(float(v), layout, p_halt) for v in np.maximum(speeds / FTPS_PER_MPH, 1.0)])
    params = replace(default_params(layout, n_phases), move_probs=move)
    if queue:
        params = replace(params, queue_entry=np.full(layout.n_segments, 0.02), queue_exit=0.1)
    if light_queue_ft > 0:
        params = replace(params, light_queue_entry=np.full(len(layout.lights), 0.05), light_queue_exit=0.05,
                         light_queue_ft=light_queue_ft)
    if crawl:
        k = layout.max_advance
        params = replace(params, crawl_probs=np.array([0.7] + [0.3 / k] * k))
    if soft_holds:
        params = replace(params, p_hold=np.full(len(layout.stops), 0.8))
    return params
