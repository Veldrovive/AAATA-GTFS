"""Observations for the particle model.

`ParticleTrip` parallels the discrete model's `TripObservations`, but carries
a scheduled departure for **every** stop of the layout (the particle model
can hold at any stop, with probability `p_hold_j`), and which stops are
timepoints. `to_discrete` converts one for the discrete model (holds at
timepoints only). `TripBatch` is the padded torch form the filters use.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from aaata_gtfs.model.chain import NO_HOLD
from aaata_gtfs.model.data import TripObservations
from aaata_gtfs.model.layout import Layout
from aaata_gtfs.model.particle.layout import ParticleLayout, build_particle_layout
from aaata_gtfs.model.particle.simulate import SimPath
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
    #: Simulated trips only: the noise-free distance at every step, and the path.
    true_dist_ft: np.ndarray | None = None
    true_path: SimPath | None = None

    def to_discrete(self, playout: ParticleLayout, layout: Layout) -> TripObservations:
        """For the discrete model on `layout`: holds at timepoints (and the
        first stop, where a trip can start held) only, matched by stop."""
        sched = {(s.ref, s.stop_sequence): (int(self.sched_steps[j]), bool(self.timepoint[j]) or j == 0)
                 for j, s in enumerate(playout.stops)}
        out = []
        for stop in layout.stops:
            step, holds = sched.get((stop.ref, stop.stop_sequence), (NO_HOLD, False))
            out.append(step if holds else NO_HOLD)
        return TripObservations(self.steps, self.dist_ft, np.array(out, dtype=int), self.start_ts, self.trip_id,
                                self.service_date, self.vehicle_id, self.true_dist_ft)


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


def particle_by_layout(
    trajectories: Sequence[Trajectory], signals: Sequence[Signal], static: StaticGtfs,
) -> list[tuple[ParticleLayout, list[ParticleTrip], list[Trajectory]]]:
    """Trajectories grouped by layout (shape and stop list), in order of first appearance."""
    groups: dict[tuple[str, tuple[str, ...]], tuple[ParticleLayout, list[ParticleTrip], list[Trajectory]]] = {}
    for trajectory in trajectories:
        geometry = trajectory.geometry
        key = (geometry.key, tuple(s.stop_id for s in geometry.stops))
        if key not in groups:
            groups[key] = (build_particle_layout(geometry, lights_on_shape(geometry, signals)), [], [])
        layout, trips, trajs = groups[key]
        trips.append(particle_trip(trajectory, layout, static))
        trajs.append(trajectory)
    return list(groups.values())


@dataclass(frozen=True)
class TripBatch:
    """Trips padded to a common number of steps, as tensors."""

    y: Tensor  # [B, n_steps + 1] float, distance where observed (0 elsewhere)
    mask: Tensor  # [B, n_steps + 1] bool
    last: Tensor  # [B] long: each trip's last observed step
    sched: Tensor  # [B, n_stops] long (NO_HOLD = -1)

    @property
    def size(self) -> int:
        return self.y.shape[0]

    @property
    def n_steps(self) -> int:
        return self.y.shape[1] - 1

    @property
    def device(self) -> torch.device:
        return self.y.device

    def n_scored(self) -> int:
        """Observations scored by the likelihood (all but each trip's first)."""
        return int(self.mask.sum()) - self.size


def make_trip_batch(steps: Sequence[np.ndarray], dist_ft: Sequence[np.ndarray], sched: Sequence[np.ndarray],
                    device: torch.device | str = "cpu") -> TripBatch:
    n_steps = max(int(s[-1]) for s in steps)
    b = len(steps)
    y = np.zeros((b, n_steps + 1))
    mask = np.zeros((b, n_steps + 1), dtype=bool)
    for i, (s, d) in enumerate(zip(steps, dist_ft)):
        y[i, s] = d
        mask[i, s] = True
    dev = torch.device(device)
    return TripBatch(
        torch.as_tensor(y, dtype=torch.float64, device=dev),
        torch.as_tensor(mask, device=dev),
        torch.as_tensor(np.array([int(s[-1]) for s in steps]), dtype=torch.long, device=dev),
        torch.as_tensor(np.stack([np.asarray(x, dtype=int) for x in sched]) if b else np.zeros((0, 0), dtype=int),
                        dtype=torch.long, device=dev),
    )


def batch_of(trips: Sequence[ParticleTrip], device: torch.device | str = "cpu") -> TripBatch:
    return make_trip_batch([t.steps for t in trips], [t.dist_ft for t in trips], [t.sched_steps for t in trips],
                           device)


def discrete_batch(trips: Sequence[TripObservations], device: torch.device | str = "cpu") -> TripBatch:
    """The discrete model's trips (schedules at its timepoints) for the generic filters."""
    return make_trip_batch([t.steps for t in trips], [t.dist_ft for t in trips], [t.sched_steps for t in trips],
                           device)


def trim_terminals(trip: ParticleTrip, length_ft: float, end_zone_ft: float = 600.0,
                   still_ft: float = 40.0) -> ParticleTrip | None:
    """A filtering stage for real trips: drop the layover at each end.

    Real trajectories often start with the bus parked at the first stop past
    its scheduled departure, and end with it parked short of the shape's end
    (a terminal layover). Neither is part of the trip the model describes (the
    first can only hold until the scheduled departure, the second isn't at the
    end), and either can only be explained by inflating σ. Keeps the pings from
    the last one of the initial stationary run (within `still_ft` of the
    first) to the first one within `end_zone_ft` of the end; steps and
    schedules are shifted to start at 0. None if fewer than 3 pings remain."""
    y, s = trip.dist_ft, trip.steps
    first = 0
    while first + 1 < len(y) and abs(y[first + 1] - y[0]) < still_ft:
        first += 1
    near_end = np.flatnonzero(y[first:] >= length_ft - end_zone_ft)
    last = first + int(near_end[0]) if len(near_end) else len(y) - 1
    if last - first < 2:
        return None
    offset = int(s[first])
    sched = np.where(trip.sched_steps == NO_HOLD, NO_HOLD, trip.sched_steps - offset)
    return ParticleTrip(s[first:last + 1] - offset, y[first:last + 1], sched, trip.timepoint,
                        trip.start_ts + offset, trip.trip_id, trip.service_date, trip.vehicle_id)
