"""Planning a loop of bus rides, for collecting ground-truth phone GPS tracks.

Given a service date, a start time, a start stop and a desired length, find a
sequence of scheduled rides (board trip T at stop A, ride to stop B, wait a few
minutes, board the next ...) that leaves the start stop at or after the start
time and comes back to it, so the rider can record their phone's location the
whole way.

The search runs over the scheduled stop times of the static version in effect
on each service date (`StaticGtfs.version_for`), so it plans against the
timetable, not real time. A day's trips are loaded for the service date and
the days either side of it (`trip_runs`), with every time an absolute epoch
second (`service_dates.schedule_ts`), so times past 24:00 and trips that run
past midnight need nothing special.

**Search** (`plan_rides`): a beam search over the number of legs, met in the
middle by precomputed ways home. A partial plan ends at a stop at a time; it is
extended by boarding any trip departing from that stop (or, with `max_walk_ft`,
a stop within walking distance) within the transfer window, and riding it to a
later stop where one could change buses (a stop served by another route here
or within walking distance, the trip's last stop, or the target stop). Legs
shorter than `min_ride_s` are skipped (except the ride home, and the bus a
replan starts on). With `avoid_repeat`, a leg that re-rides a stop-to-stop
stretch already ridden can only be the ride home. Partial plans that could no
longer get back in time are pruned with a latest-departure profile
(`latest_departures`, a reverse connection scan that ignores transfer times, so
it never prunes a feasible plan). Each level keeps the `beam_width` partial
plans with the lowest cost per elapsed minute (at most `per_stop_cap` ending at
any one stop, for variety). Every partial plan is also joined to each "way
home" that connects to it: the one- and two-leg trips ending at the target in
the end window (`_suffixes`, built backwards). Without those, a myopic beam
rarely finds the one connection that gets home on time (route 22's downtown
end, for instance, connects to little within a short wait).

The end window is `duration_s` ± `tolerance` after the first departure (a new
loop), or `end_by - early_s` to `end_by + late_s` (a **replan**: from a stop, or
from the bus the rider is on, back to the start by the original end time).

**Scoring** (`Weights`, in minutes; lower is better), computed exactly for the
best few hundred complete plans (`_evaluate`):

- `duration`: per minute between the end and the target end (with `end_by`,
  minutes late cost `late` times more),
- `wait`: per minute waiting between buses (the elapsed time is roughly fixed,
  so this maximises the time on a bus),
- `transfer_deviation`: per minute each wait is away from `transfer_target_s`,
- `transfer`: per transfer (prefers fewer, longer rides; staying on a bus that
  continues as another trip of its block is free),
- `repeat_road`: per minute riding road already ridden (in either direction, on
  any route, including a replan's already ridden legs; road is gridded in
  `CELL_FT` cells along straight lines between consecutive stops),
- `walk`: per minute walking between stops,
- `initial_wait`: per minute between the start time and the first departure
  (a replan counts it as `wait`: the rider is already out),
- `preferred`: a bonus per minute riding a preferred route.

The `alternatives` best complete plans are returned, each sharing at most half
of its trips with the plans before it.

**Real time** (`apply_live`): a replan can apply one fetch of the GTFS-RT trip
updates (`fetch_trip_updates`) to the timetable: predicted times where given,
the last predicted delay carried on to later stops.
"""

import asyncio
import heapq
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from typing import Any

import httpx
from sqlalchemy import select
from sqlmodel import Session

from aaata_gtfs import db
from aaata_gtfs import models as m
from aaata_gtfs.config import LOCAL_TZ, TRIPS_URL
from aaata_gtfs.http import get_bytes, make_client
from aaata_gtfs.queries import ModificationVersion
from aaata_gtfs.realtime import TripUpdateRecord, parse_feed, trip_update_records
from aaata_gtfs.service_dates import fmt_date, schedule_ts
from aaata_gtfs.static_gtfs import StaticGtfs, StaticRoute

FT_PER_M = 3.28084
FT_PER_MILE = 5280.0
#: Road is gridded in cells this size to tell whether it was ridden before.
CELL_FT = 250.0
#: Walking speed for transfers between nearby stops (about 2.7 mph).
WALK_FT_PER_S = 4.0
#: A walking transfer allows this long on top of the walk.
WALK_SLACK_S = 60.0

#: What to record on the ride, printed with every itinerary.
RECORDING_REMINDER = (
    "While riding: keep the phone logging location at 1 Hz the whole time (screen-off logging on, "
    "battery saver off); note the bus number (fleet number on the front, side and inside) at each "
    "boarding, so the ride can be matched to the feed's vehicle; and note the actual boarding and "
    "alighting times."
)


class StopNotFound(LookupError):
    """No stop matches the query."""


class AmbiguousStop(LookupError):
    """Several stops match the query; `candidates` lists them."""

    def __init__(self, query: str, candidates: Sequence["Stop"]) -> None:
        super().__init__(f"{len(candidates)} stops match {query!r}")
        self.query = query
        self.candidates = list(candidates)


@dataclass(frozen=True)
class Stop:
    stop_id: str
    code: str | None
    name: str | None
    lat: float
    lon: float
    #: Short names of the routes stopping here on the planned day.
    routes: tuple[str, ...] = ()

    def label(self) -> str:
        code = f" (stop {self.code})" if self.code else ""
        return f"{self.name or self.stop_id}{code}"


@dataclass(frozen=True)
class TripRun:
    """One trip on one service date, with absolute (epoch) times."""

    trip_id: str
    service_date: str
    route_id: str
    route_name: str
    headsign: str | None
    direction_id: int | None
    block_id: str | None
    shape_id: str | None
    version: str
    stop_ids: tuple[str, ...]
    arrivals: tuple[float, ...]
    departures: tuple[float, ...]
    #: The agency's shape_dist_traveled at each stop (metres), if given.
    dist_m: tuple[float | None, ...]
    pickup: tuple[bool, ...]
    dropoff: tuple[bool, ...]
    #: GTFS stop_sequence of each stop (to match realtime updates); may be empty.
    stop_sequences: tuple[int, ...] = ()

    @property
    def start(self) -> float:
        return self.departures[0]

    @property
    def end(self) -> float:
        return self.arrivals[-1]


def _haversine_ft(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_ft = 6_371_008.8 * FT_PER_M
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r_ft * math.asin(math.sqrt(a))


def _route_key(name: str) -> tuple[int, str]:
    return (int(name), name) if name.isdigit() else (10**9, name)


class Timetable:
    """The trips of a planning window, indexed for the search."""

    def __init__(self, stops: Mapping[str, Stop], trips: Sequence[TripRun], max_walk_ft: float = 0.0) -> None:
        routes_at: dict[str, set[str]] = defaultdict(set)
        for trip in trips:
            for stop_id in trip.stop_ids:
                routes_at[stop_id].add(trip.route_name)
        self.stops: dict[str, Stop] = {
            sid: Stop(s.stop_id, s.code, s.name, s.lat, s.lon, tuple(sorted(routes_at.get(sid, ()), key=_route_key)))
            for sid, s in stops.items()
        }
        self.trips = list(trips)
        self.max_walk_ft = max_walk_ft
        #: stop_id -> sorted (departure, trip index, stop index) where boarding is allowed.
        self.departures: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
        for ti, trip in enumerate(self.trips):
            for k in range(len(trip.stop_ids) - 1):
                if trip.pickup[k]:
                    self.departures[trip.stop_ids[k]].append((trip.departures[k], ti, k))
        for deps in self.departures.values():
            deps.sort()
        #: stop_id -> [(other stop_id, walk ft)] within max_walk_ft, served stops only.
        self.neighbours: dict[str, list[tuple[str, float]]] = defaultdict(list)
        served = [self.stops[s] for s in routes_at if s in self.stops]
        if max_walk_ft > 0:
            cell = max_walk_ft
            grid: dict[tuple[int, int], list[Stop]] = defaultdict(list)
            for s in served:
                grid[self._cell(s, cell)].append(s)
            for s in served:
                cx, cy = self._cell(s, cell)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for o in grid.get((cx + dx, cy + dy), ()):
                            if o.stop_id != s.stop_id:
                                d = _haversine_ft(s.lat, s.lon, o.lat, o.lon)
                                if d <= max_walk_ft:
                                    self.neighbours[s.stop_id].append((o.stop_id, d))
        #: Stops where one can change to another route (here or within walking distance).
        self.hubs: set[str] = set()
        for s in served:
            names = set(routes_at[s.stop_id])
            for o, _ in self.neighbours.get(s.stop_id, ()):
                names |= routes_at[o]
            if len(names) >= 2:
                self.hubs.add(s.stop_id)
        self._segments: dict[int, list[tuple[frozenset[tuple[int, int]], float]]] = {}

    def goal_walk(self, stop_id: str) -> dict[str, float]:
        """The stops a plan may end at to be back at `stop_id`: itself, and those within
        walking distance (with the walk in ft)."""
        return {stop_id: 0.0, **{o: ft for o, ft in self.neighbours.get(stop_id, ())}}

    @staticmethod
    def _cell(s: Stop, size_ft: float) -> tuple[int, int]:
        y = s.lat * 364_000.0  # ft per degree of latitude
        x = s.lon * 364_000.0 * math.cos(math.radians(s.lat))
        return (int(math.floor(x / size_ft)), int(math.floor(y / size_ft)))

    def segments(self, ti: int) -> list[tuple[frozenset[tuple[int, int]], float]]:
        """Per stop-to-stop segment of a trip: the road cells it crosses and its length in ft."""
        out = self._segments.get(ti)
        if out is None:
            trip = self.trips[ti]
            out = []
            for k in range(len(trip.stop_ids) - 1):
                a, b = self.stops.get(trip.stop_ids[k]), self.stops.get(trip.stop_ids[k + 1])
                if a is None or b is None:
                    out.append((frozenset(), 0.0))
                    continue
                length = _haversine_ft(a.lat, a.lon, b.lat, b.lon)
                n = max(1, int(length // (CELL_FT / 2)))
                cells = set()
                for i in range(n + 1):
                    f = i / n
                    p = Stop("", None, None, a.lat + f * (b.lat - a.lat), a.lon + f * (b.lon - a.lon))
                    cells.add(self._cell(p, CELL_FT))
                out.append((frozenset(cells), length))
            self._segments[ti] = out
        return out

    def ride_ft(self, ti: int, board: int, alight: int) -> float:
        """Distance ridden: the agency's shape distance if given, else straight lines between stops."""
        trip = self.trips[ti]
        d0, d1 = trip.dist_m[board], trip.dist_m[alight]
        if d0 is not None and d1 is not None and d1 >= d0:
            return (d1 - d0) * FT_PER_M
        return sum(length for _, length in self.segments(ti)[board:alight])


# --- loading from the database --------------------------------------------------------------


def _version_trips(session: Session, version: str) -> dict[str, tuple[str, str, str | None, int | None, str | None,
                                                                         str | None]]:
    t = m.columns(m.StaticTrip)
    return {
        row[0]: (row[1], row[2], row[3], row[4], row[5], row[6])
        for row in db.rows(
            session,
            select(t.trip_id, t.route_id, t.service_id, t.headsign, t.direction_id, t.block_id, t.shape_id)
            .where(t.static_version == version),
        )
    }


def _version_stop_times(
    session: Session, version: str, trip_ids: set[str],
) -> dict[str, list[tuple[int, str, int | None, int | None, float | None, int | None, int | None]]]:
    st = m.columns(m.StaticStopTime)
    out: dict[str, list[tuple[int, str, int | None, int | None, float | None, int | None, int | None]]] = (
        defaultdict(list)
    )
    for row in db.rows(
        session,
        select(st.trip_id, st.stop_sequence, st.stop_id, st.arrival_s, st.departure_s, st.shape_dist_m,
               st.pickup_type, st.drop_off_type).where(st.static_version == version),
    ):
        if row[0] in trip_ids:
            out[row[0]].append((row[1], row[2], row[3], row[4], row[5], row[6], row[7]))
    for rows in out.values():
        rows.sort()
    return out


def _fill_times(times: list[int | None]) -> list[int] | None:
    """Interpolate missing schedule times between known ones (by stop index)."""
    known = [i for i, t in enumerate(times) if t is not None]
    if not known:
        return None
    out: list[int] = []
    for i, t in enumerate(times):
        if t is not None:
            out.append(t)
            continue
        before = max((k for k in known if k < i), default=None)
        after = min((k for k in known if k > i), default=None)
        if before is None:
            out.append(int(times[known[0]] or 0))
        elif after is None:
            out.append(int(times[known[-1]] or 0))
        else:
            t0, t1 = times[before] or 0, times[after] or 0
            out.append(int(round(t0 + (t1 - t0) * (i - before) / (after - before))))
    return out


def trip_runs(static: StaticGtfs, service_dates: Iterable[str], start: float, end: float,
              routes: Iterable[str] | None = None) -> tuple[list[TripRun], dict[str, StaticRoute], str]:
    """Every trip running on any of `service_dates` with part of it between `start` and `end`.

    Each date uses the static version in effect on it. `routes` restricts to route ids
    or short names. Returns the trips, the routes by id and the version of the first date.
    """
    wanted = {r.strip() for r in routes} if routes is not None else None
    runs: list[TripRun] = []
    all_routes: dict[str, StaticRoute] = {}
    first_version = ""
    cache: dict[str, tuple[dict[str, tuple[str, str, str | None, int | None, str | None, str | None]],
                           dict[str, list[tuple[int, str, int | None, int | None, float | None, int | None,
                                                int | None]]]]] = {}
    for service_date in service_dates:
        version = static.version_for(service_date)
        if version is None:
            continue
        first_version = first_version or version
        route_table = static.routes(version)
        all_routes.update(route_table)
        if version not in cache:
            trips = _version_trips(static.session, version)
            cache[version] = (trips, _version_stop_times(static.session, version, set(trips)))
        trips, stop_times = cache[version]
        for trip_id, (route_id, service_id, headsign, direction_id, block_id, shape_id) in trips.items():
            route = route_table.get(route_id)
            name = (route.short_name if route is not None else None) or route_id
            if wanted is not None and route_id not in wanted and name not in wanted:
                continue
            if not static.runs_on(version, service_id, service_date):
                continue
            rows = stop_times.get(trip_id)
            if not rows or len(rows) < 2:
                continue
            arr = _fill_times([r[2] if r[2] is not None else r[3] for r in rows])
            dep = _fill_times([r[3] if r[3] is not None else r[2] for r in rows])
            if arr is None or dep is None:
                continue
            origin = schedule_ts(service_date, 0)
            run = TripRun(
                trip_id=trip_id, service_date=service_date, route_id=route_id, route_name=name,
                headsign=headsign, direction_id=direction_id, block_id=block_id, shape_id=shape_id,
                version=version, stop_ids=tuple(r[1] for r in rows),
                arrivals=tuple(origin + s for s in arr), departures=tuple(origin + s for s in dep),
                dist_m=tuple(r[4] for r in rows),
                pickup=tuple(r[5] != 1 for r in rows), dropoff=tuple(r[6] != 1 for r in rows),
                stop_sequences=tuple(r[0] for r in rows),
            )
            if run.end >= start and run.start <= end:
                runs.append(run)
    runs.sort(key=lambda r: (r.start, r.trip_id))
    return runs, all_routes, first_version


def load_timetable(static: StaticGtfs, service_date: date, start: float, end: float,
                   routes: Iterable[str] | None = None, max_walk_ft: float = 0.0) -> Timetable:
    """The timetable between `start` and `end` (epoch s) around a service date: that
    day's trips and the neighbouring days' (for trips past midnight)."""
    dates = [fmt_date(service_date + timedelta(days=d)) for d in (-1, 0, 1)]
    runs, _, _ = trip_runs(static, dates, start, end, routes)
    stops: dict[str, Stop] = {}
    for version in {r.version for r in runs}:
        for s in static.stops(version).values():
            stops.setdefault(s.stop_id, Stop(s.stop_id, s.stop_code, s.name, s.lat, s.lon))
    return Timetable(stops, runs, max_walk_ft)


def all_stops(static: StaticGtfs, service_date: date) -> dict[str, Stop]:
    """Stops of the version in effect on a date, with the routes serving them that day."""
    version = static.version_for(fmt_date(service_date))
    if version is None:
        return {}
    day = fmt_date(service_date)
    runs, _, _ = trip_runs(static, [day], -math.inf, math.inf)
    tt = Timetable({s.stop_id: Stop(s.stop_id, s.stop_code, s.name, s.lat, s.lon)
                    for s in static.stops(version).values()}, runs)
    return tt.stops


# --- resolving the start stop ---------------------------------------------------------------


def resolve_stop(stops: Mapping[str, Stop], query: str, route: str | None = None) -> Stop:
    """A stop by GTFS stop_id, stop_code (the number on the sign; BusTime's stop id) or
    a case-insensitive name fragment (every word must appear).

    `id:551` and `code:348` force one reading (ids and codes are both numbers, and a
    number can be one stop's id and another's code). Name matches prefer stops served
    on the day; with `route` (a short name), several matches are narrowed to the ones
    that route serves. Raises `StopNotFound` or `AmbiguousStop`.
    """
    q = query.strip()

    def one(matches: list[Stop]) -> Stop:
        if len(matches) > 1 and route is not None:
            on_route = [s for s in matches if route in s.routes]
            if len(on_route) == 1:
                return on_route[0]
            matches = on_route or matches
        if len(matches) > 1:
            raise AmbiguousStop(query, sorted(matches, key=lambda s: (s.name or "", s.stop_id)))
        return matches[0]

    if q.lower().startswith("id:"):
        found = stops.get(q[3:].strip())
        if found is None:
            raise StopNotFound(f"no stop with stop_id {q[3:].strip()!r}")
        return found
    if q.lower().startswith("code:"):
        code = q[5:].strip()
        coded = [s for s in stops.values() if s.code == code]
        if not coded:
            raise StopNotFound(f"no stop with stop_code {code!r}")
        return one(coded)
    by_id = stops.get(q)
    exact = ([by_id] if by_id is not None else []) + [s for s in stops.values() if s.code == q and s is not by_id]
    if exact:
        return one(exact)
    words = q.lower().replace("&", "+").split()
    if not words:
        raise StopNotFound("empty stop query")

    def matches(s: Stop) -> bool:
        name = (s.name or "").lower().replace("&", "+")
        return all(w in name for w in words)

    found = [s for s in stops.values() if matches(s)]
    found = [s for s in found if s.routes] or found
    if not found:
        raise StopNotFound(f"no stop id, code or name matches {query!r}")
    exact_name = [s for s in found if (s.name or "").lower() == q.lower()]
    if len(found) > 1 and len(exact_name) == 1:
        return exact_name[0]
    return one(found)


# --- the search -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Weights:
    """Costs in minutes (see the module docstring)."""

    duration: float = 2.0
    #: With a fixed end time (`plan_rides(end_by=...)`), minutes late cost this much more than early.
    late: float = 2.0
    wait: float = 1.0
    transfer_deviation: float = 0.5
    transfer: float = 5.0
    repeat_road: float = 2.0
    walk: float = 0.5
    initial_wait: float = 0.2
    preferred: float = 0.5


@dataclass(frozen=True)
class PlanOptions:
    #: The loop's length, first departure to last arrival (ignored with `end_by`).
    duration_s: float
    tolerance: float = 0.15
    transfer_min_s: float = 120.0
    transfer_max_s: float = 720.0
    transfer_target_s: float = 300.0
    min_ride_s: float = 600.0
    max_initial_wait_s: float = 1800.0
    max_walk_ft: float = 0.0
    avoid_repeat: bool = True
    prefer_routes: frozenset[str] = frozenset()
    alternatives: int = 3
    beam_width: int = 600
    per_stop_cap: int = 25
    max_legs: int = 14
    #: With `end_by`: how early and how late the return may be.
    early_s: float = 1200.0
    late_s: float = 600.0
    weights: Weights = field(default_factory=Weights)


@dataclass(frozen=True)
class Origin:
    """Where a plan starts: waiting at a stop, or on a bus (`trip_index` into the
    timetable's trips) at or approaching its stop `stop_index`."""

    stop_id: str
    time: float
    trip_index: int | None = None
    stop_index: int = 0
    #: May walk to a nearby stop (within the timetable's `max_walk_ft`) for the first bus.
    walk: bool = False


@dataclass(frozen=True)
class Leg:
    trip_id: str
    service_date: str
    route_id: str
    route_name: str
    headsign: str | None
    direction_id: int | None
    block_id: str | None
    shape_id: str | None
    version: str
    board_stop: Stop
    alight_stop: Stop
    board_index: int
    alight_index: int
    depart: float
    arrive: float
    ride_ft: float
    stops_ridden: int

    @property
    def ride_s(self) -> float:
        return self.arrive - self.depart


@dataclass(frozen=True)
class Transfer:
    wait_s: float
    walk_ft: float
    #: The next trip is the same bus continuing (same block, from where this one ended).
    stay_on: bool


@dataclass(frozen=True)
class Plan:
    legs: tuple[Leg, ...]
    transfers: tuple[Transfer, ...]
    #: When the rider is ready: the start time, or "now" for a replan.
    start_time: float
    cost: float
    #: Each cost term, in minutes (before weighting).
    terms: dict[str, float]
    #: The end time aimed at (replans), if fixed.
    target_end: float | None = None
    #: The first leg is the bus the rider is already on.
    on_bus: bool = False
    #: Where the rider was at `start_time` (when not the first leg's boarding stop, they walk).
    origin_stop: Stop | None = None
    #: The walk from the last stop back to the goal (0 when the last leg ends there).
    final_walk_ft: float = 0.0

    @property
    def first_departure(self) -> float:
        return self.legs[0].depart

    @property
    def end(self) -> float:
        """Back at the goal: the last arrival, plus any walk back."""
        return self.legs[-1].arrive + self.final_walk_ft / WALK_FT_PER_S

    @property
    def elapsed_s(self) -> float:
        return self.end - self.first_departure

    @property
    def ride_s(self) -> float:
        return sum(leg.ride_s for leg in self.legs)

    @property
    def wait_s(self) -> float:
        return sum(t.wait_s for t in self.transfers)

    @property
    def ride_ft(self) -> float:
        return sum(leg.ride_ft for leg in self.legs)

    @property
    def n_transfers(self) -> int:
        """Changes of bus (staying on a bus that continues as another trip isn't one)."""
        return sum(not t.stay_on for t in self.transfers)


LegIndex = tuple[int, int, int]  # (trip index, board stop index, alight stop index)


@dataclass(frozen=True)
class _Partial:
    """A plan under construction."""

    legs: tuple[LegIndex, ...]
    transfers: tuple[Transfer, ...]
    stop_id: str
    time: float
    first_departure: float
    cost: float
    pairs: frozenset[tuple[str, str]]
    cells: frozenset[tuple[int, int]]


@dataclass(frozen=True)
class _Suffix:
    """One or two legs ending at the target stop (the way home), for joining to partial plans."""

    depart: float
    legs: tuple[LegIndex, ...]
    transfers: tuple[Transfer, ...]
    arrive: float
    cost: float


@dataclass
class SearchResult:
    plans: list[Plan]
    #: Why nothing (or nothing on time) was found, and what might work instead.
    problems: list[str]
    target: Stop
    options: PlanOptions
    expanded: int = 0
    #: With `end_by`: the earliest return the timetable allows (a bound ignoring transfer times).
    earliest_return: float | None = None


@dataclass(frozen=True)
class _Window:
    """When the plan must end: `duration_s` (± tolerance) after its first departure, or
    around a fixed `end_by`."""

    opts: PlanOptions
    end_by: float | None

    def desired(self, first_dep: float) -> float:
        return self.end_by if self.end_by is not None else first_dep + self.opts.duration_s

    def bounds(self, first_dep: float) -> tuple[float, float]:
        if self.end_by is not None:
            return self.end_by - self.opts.early_s, self.end_by + self.opts.late_s
        d = self.opts.duration_s
        return first_dep + d * (1 - self.opts.tolerance), first_dep + d * (1 + self.opts.tolerance)

    def initial_wait_weight(self) -> float:
        w = self.opts.weights
        return w.wait if self.end_by is not None else w.initial_wait

    def off(self, arrive: float, first_dep: float) -> tuple[float, float]:
        """(weighted cost, minutes off) of ending at `arrive`."""
        w = self.opts.weights
        minutes = (arrive - self.desired(first_dep)) / 60
        if self.end_by is not None and minutes > 0:
            return w.duration * w.late * minutes, abs(minutes)
        return w.duration * abs(minutes), abs(minutes)


def latest_departures(tt: Timetable, targets: Mapping[str, float], deadline: float) -> dict[str, float]:
    """For each stop, the latest time one can leave it and still be back by `deadline`
    at one of `targets` (stop -> walk ft from there to the goal): a reverse connection
    scan ignoring minimum transfer times, so a relaxation, never earlier than the truth."""
    latest: dict[str, float] = {stop: deadline - ft / WALK_FT_PER_S for stop, ft in targets.items()}
    conns: list[tuple[float, int, int]] = []
    for ti, trip in enumerate(tt.trips):
        for k in range(len(trip.stop_ids) - 1):
            if trip.departures[k] <= deadline:
                conns.append((trip.departures[k], ti, k))
    conns.sort(reverse=True)
    trip_ok = [False] * len(tt.trips)
    for dep, ti, k in conns:
        trip = tt.trips[ti]
        nxt = trip.stop_ids[k + 1]
        if not trip_ok[ti] and trip.dropoff[k + 1] and trip.arrivals[k + 1] <= latest.get(nxt, -math.inf):
            trip_ok[ti] = True
        if trip_ok[ti] and trip.pickup[k]:
            here = trip.stop_ids[k]
            if dep > latest.get(here, -math.inf):
                latest[here] = dep
            for other, walk_ft in tt.neighbours.get(here, ()):
                t = dep - walk_ft / WALK_FT_PER_S
                if t > latest.get(other, -math.inf):
                    latest[other] = t
    return latest


def earliest_arrival(tt: Timetable, origin: Origin, targets: Mapping[str, float]) -> float | None:
    """The earliest scheduled return from `origin` to one of `targets` (stop -> walk ft
    to the goal), walk included: a forward connection scan ignoring minimum transfer
    times, so a bound, never later than the truth."""
    ea: dict[str, float] = {origin.stop_id: origin.time}
    if origin.walk:
        for other, walk_ft in tt.neighbours.get(origin.stop_id, ()):
            ea[other] = origin.time + walk_ft / WALK_FT_PER_S
    conns = sorted(
        (trip.departures[k], ti, k)
        for ti, trip in enumerate(tt.trips) for k in range(len(trip.stop_ids) - 1)
        if trip.departures[k] >= origin.time
    )
    trip_ok = [False] * len(tt.trips)
    if origin.trip_index is not None:
        trip_ok[origin.trip_index] = True
    best = math.inf
    for dep, ti, k in conns:
        if dep >= best:
            break
        trip = tt.trips[ti]
        if origin.trip_index == ti and k < origin.stop_index:
            continue
        if not trip_ok[ti] and trip.pickup[k] and ea.get(trip.stop_ids[k], math.inf) <= dep:
            trip_ok[ti] = True
        if trip_ok[ti] and trip.dropoff[k + 1]:
            nxt, arr = trip.stop_ids[k + 1], trip.arrivals[k + 1]
            if arr < ea.get(nxt, math.inf):
                ea[nxt] = arr
                if nxt in targets:
                    best = min(best, arr + targets[nxt] / WALK_FT_PER_S)
                for other, walk_ft in tt.neighbours.get(nxt, ()):
                    t = arr + walk_ft / WALK_FT_PER_S
                    if t < ea.get(other, math.inf):
                        ea[other] = t
    return best if best < math.inf else None


def _window(deps: list[tuple[float, int, int]], lo: float, hi: float) -> Iterable[tuple[float, int, int]]:
    i = _bisect(deps, lo)
    while i < len(deps) and deps[i][0] <= hi:
        yield deps[i]
        i += 1


def _bisect(deps: list[tuple[float, int, int]], t: float) -> int:
    lo, hi = 0, len(deps)
    while lo < hi:
        mid = (lo + hi) // 2
        if deps[mid][0] < t:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _connection(tt: Timetable, opts: PlanOptions, last: LegIndex, arrive: float, ti: int, k: int, dep: float,
                walk_ft: float) -> Transfer | None:
    """The transfer from leg `last` (arriving at `arrive`) to boarding trip `ti` at stop `k`
    at `dep`, if the transfer window allows it."""
    last_ti, _, last_j = last
    if ti == last_ti:
        return None
    gap = dep - arrive
    if gap < 0 or gap > opts.transfer_max_s:
        return None
    prev, trip = tt.trips[last_ti], tt.trips[ti]
    if (walk_ft == 0 and k == 0 and last_j == len(prev.stop_ids) - 1 and prev.block_id is not None
            and trip.block_id == prev.block_id):
        return Transfer(gap, 0.0, True)
    need = opts.transfer_min_s if walk_ft == 0 else max(opts.transfer_min_s, walk_ft / WALK_FT_PER_S + WALK_SLACK_S)
    return Transfer(gap, walk_ft, False) if gap >= need else None


def _transfer_cost(opts: PlanOptions, t: Transfer) -> float:
    w = opts.weights
    cost = w.wait * t.wait_s / 60 + w.walk * t.walk_ft / WALK_FT_PER_S / 60
    if not t.stay_on:
        cost += w.transfer_deviation * abs(t.wait_s - opts.transfer_target_s) / 60 + w.transfer
    return cost


def _is_preferred(opts: PlanOptions, trip: TripRun) -> bool:
    return trip.route_name in opts.prefer_routes or trip.route_id in opts.prefer_routes


def _leg_pairs(trip: TripRun, k: int, j: int) -> list[tuple[str, str]]:
    return [(trip.stop_ids[i], trip.stop_ids[i + 1]) for i in range(k, j)]


def _ridden_sets(tt: Timetable, ridden: Sequence[LegIndex]) -> tuple[frozenset[tuple[str, str]],
                                                                      frozenset[tuple[int, int]]]:
    pairs: set[tuple[str, str]] = set()
    cells: set[tuple[int, int]] = set()
    for ti, k, j in ridden:
        pairs.update(_leg_pairs(tt.trips[ti], k, j))
        for seg_cells, _ in tt.segments(ti)[k:j]:
            cells |= seg_cells
    return frozenset(pairs), frozenset(cells)


def _evaluate(tt: Timetable, opts: PlanOptions, window: _Window, origin: Origin, legs: Sequence[LegIndex],
              transfers: Sequence[Transfer], ridden_cells: frozenset[tuple[int, int]],
              goal_walk: Mapping[str, float]) -> tuple[float, dict[str, float]]:
    """A complete plan's cost and its terms (minutes, unweighted)."""
    w = opts.weights
    terms = {"initial_wait": 0.0, "wait": 0.0, "walk": 0.0, "transfer_deviation": 0.0, "transfers": 0.0,
             "ride": 0.0, "repeat_road": 0.0, "preferred": 0.0, "end_off": 0.0}
    first = tt.trips[legs[0][0]].departures[legs[0][1]]
    cost = 0.0
    if origin.trip_index is None:
        terms["initial_wait"] = (first - origin.time) / 60
        cost += window.initial_wait_weight() * terms["initial_wait"]
    for t in transfers:
        cost += _transfer_cost(opts, t)
        terms["wait"] += t.wait_s / 60
        terms["walk"] += t.walk_ft / WALK_FT_PER_S / 60
        if not t.stay_on:
            terms["transfer_deviation"] += abs(t.wait_s - opts.transfer_target_s) / 60
            terms["transfers"] += 1
    covered = set(ridden_cells)
    for ti, k, j in legs:
        trip = tt.trips[ti]
        ride_min = (trip.arrivals[j] - trip.departures[k]) / 60
        terms["ride"] += ride_min
        if _is_preferred(opts, trip):
            terms["preferred"] += ride_min
        leg_cells: set[tuple[int, int]] = set()
        for i, (seg_cells, _) in enumerate(tt.segments(ti)[k:j], start=k):
            if seg_cells:
                seg_s = trip.arrivals[i + 1] - trip.departures[i]
                terms["repeat_road"] += seg_s * len(seg_cells & covered) / len(seg_cells) / 60
                leg_cells |= seg_cells
        covered |= leg_cells
    cost += w.repeat_road * terms["repeat_road"] - w.preferred * terms["preferred"]
    last_ti, _, last_j = legs[-1]
    final_walk_s = goal_walk.get(tt.trips[last_ti].stop_ids[last_j], 0.0) / WALK_FT_PER_S
    terms["walk"] += final_walk_s / 60
    cost += w.walk * final_walk_s / 60
    off_cost, terms["end_off"] = window.off(tt.trips[last_ti].arrivals[last_j] + final_walk_s, first)
    return cost + off_cost, terms


def _suffixes(tt: Timetable, opts: PlanOptions, targets: Mapping[str, float], lo: float,
              hi: float) -> dict[str, list[_Suffix]]:
    """Every way home of one or two legs back at the goal (alighting at one of `targets`,
    then walking any distance given) between `lo` and `hi`, by
    the stop the first leg boards at (sorted by departure). The last leg may be any
    length; an earlier one must be at least `min_ride_s` and board at a stop where one
    could change buses."""
    w = opts.weights
    arrivals: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for ti, trip in enumerate(tt.trips):
        for j in range(1, len(trip.stop_ids)):
            if trip.dropoff[j]:
                arrivals[trip.stop_ids[j]].append((trip.arrivals[j], ti, j))
    for rows in arrivals.values():
        rows.sort()

    def ride_cost(ti: int, k: int, j: int) -> float:
        trip = tt.trips[ti]
        return -w.preferred * (trip.arrivals[j] - trip.departures[k]) / 60 if _is_preferred(opts, trip) else 0.0

    def boardable(trip: TripRun, k: int) -> bool:
        return trip.pickup[k] and (k == 0 or trip.stop_ids[k] in tt.hubs)

    singles: list[_Suffix] = []
    for ti, trip in enumerate(tt.trips):
        for j in range(1, len(trip.stop_ids)):
            walk_ft = targets.get(trip.stop_ids[j])
            if walk_ft is None or not trip.dropoff[j]:
                continue
            back = trip.arrivals[j] + walk_ft / WALK_FT_PER_S
            if not lo <= back <= hi:
                continue
            for k in range(j - 1, -1, -1):
                if trip.stop_ids[k] in targets:
                    break
                if boardable(trip, k):
                    singles.append(_Suffix(trip.departures[k], ((ti, k, j),), (), back,
                                           ride_cost(ti, k, j) + w.walk * walk_ft / WALK_FT_PER_S / 60))
    out: dict[str, list[_Suffix]] = defaultdict(list)
    for x in singles:
        ti1, k1, _ = x.legs[0]
        board = tt.trips[ti1].stop_ids[k1]
        out[board].append(x)
        for alight_stop, walk_ft in [(board, 0.0), *tt.neighbours.get(board, ())]:
            for arr, ti2, j2 in _window(arrivals.get(alight_stop, []), x.depart - opts.transfer_max_s, x.depart):
                transfer = _connection(tt, opts, (ti2, 0, j2), arr, ti1, k1, x.depart, walk_ft)
                if transfer is None:
                    continue
                prev = tt.trips[ti2]
                base = x.cost + _transfer_cost(opts, transfer)
                for k2 in range(j2 - 1, -1, -1):
                    if prev.stop_ids[k2] in targets:
                        break
                    if arr - prev.departures[k2] >= opts.min_ride_s and boardable(prev, k2):
                        out[prev.stop_ids[k2]].append(_Suffix(
                            prev.departures[k2], ((ti2, k2, j2), x.legs[0]), (transfer,), x.arrive,
                            base + ride_cost(ti2, k2, j2)))
    for rows in out.values():
        rows.sort(key=lambda s: s.depart)
    return out


def _first_boardings(tt: Timetable, opts: PlanOptions, origin: Origin) -> list[tuple[int, int, float]]:
    """(trip index, stop index, departure) of the first bus to take from the origin."""
    if origin.trip_index is not None:
        trip = tt.trips[origin.trip_index]
        return [(origin.trip_index, origin.stop_index, trip.departures[origin.stop_index])]
    out = []
    hi = origin.time + opts.max_initial_wait_s
    stops = [(origin.stop_id, 0.0), *(tt.neighbours.get(origin.stop_id, ()) if origin.walk else ())]
    for stop_id, walk_ft in stops:
        for dep, ti, k in _window(tt.departures.get(stop_id, []), origin.time + walk_ft / WALK_FT_PER_S, hi):
            out.append((ti, k, dep))
    return out


def plan_rides(tt: Timetable, origin: Origin, target: Stop, opts: PlanOptions, end_by: float | None = None,
               ridden: Sequence[LegIndex] = (), diagnose: bool = True) -> SearchResult:
    """The best plans from `origin` back to `target` (see the module docstring).

    Without `end_by`, a loop of `opts.duration_s` (± tolerance) from its first
    departure; with it, a return to `target` between `end_by - early_s` and
    `end_by + late_s` (a replan). `ridden` legs count as road already ridden. If
    nothing is found and `diagnose`, `problems` says why, and for a replan the plans
    are the earliest returns instead.
    """
    w = opts.weights
    window = _Window(opts, end_by)
    if end_by is not None:
        lo_all, hi_all = window.bounds(0.0)
    else:
        first_lo = origin.time
        lo_all = window.bounds(first_lo)[0]
        hi_all = window.bounds(origin.time + opts.max_initial_wait_s)[1]
    goal_walk = tt.goal_walk(target.stop_id)
    latest = latest_departures(tt, goal_walk, hi_all)
    suffixes = _suffixes(tt, opts, goal_walk, lo_all, hi_all)
    ridden_pairs, ridden_cells = _ridden_sets(tt, ridden)

    # (approximate cost, legs, transfers): exact costs are computed for the best at the end.
    complete: list[tuple[float, tuple[LegIndex, ...], tuple[Transfer, ...]]] = []

    def join(p: _Partial | None) -> None:
        """Complete `p` with every way home that connects to it."""
        if p is None:
            if origin.trip_index is not None:
                return
            for x in suffixes.get(origin.stop_id, []):
                if origin.time <= x.depart <= origin.time + opts.max_initial_wait_s:
                    lo, hi = window.bounds(x.depart)
                    if lo <= x.arrive <= hi:
                        cost = x.cost + window.initial_wait_weight() * (x.depart - origin.time) / 60
                        complete.append((cost + window.off(x.arrive, x.depart)[0], x.legs, x.transfers))
            return
        lo, hi = window.bounds(p.first_departure)
        if hi < p.time:
            return
        for stop_id, walk_ft in [(p.stop_id, 0.0), *tt.neighbours.get(p.stop_id, ())]:
            rows = suffixes.get(stop_id)
            if not rows:
                continue
            i = _bisect_suffix(rows, p.time)
            while i < len(rows) and rows[i].depart <= p.time + opts.transfer_max_s:
                x = rows[i]
                i += 1
                if not lo <= x.arrive <= hi:
                    continue
                ti, k, _ = x.legs[0]
                transfer = _connection(tt, opts, p.legs[-1], p.time, ti, k, x.depart, walk_ft)
                if transfer is None:
                    continue
                if opts.avoid_repeat and len(x.legs) > 1:
                    if any(pair in p.pairs for pair in _leg_pairs(tt.trips[ti], k, x.legs[0][2])):
                        continue
                cost = p.cost + _transfer_cost(opts, transfer) + x.cost + window.off(x.arrive, p.first_departure)[0]
                complete.append((cost, p.legs + x.legs, p.transfers + (transfer,) + x.transfers))

    beam: list[_Partial | None] = [None]
    expanded = 0
    for level in range(opts.max_legs):
        children: dict[tuple[str, float, int], tuple[float, _Partial]] = {}
        for p in beam:
            if level < opts.max_legs - 1:
                join(p)
            if p is None:
                options = [(ti, k, dep, None) for ti, k, dep in _first_boardings(tt, opts, origin)]
            else:
                options = []
                for stop_id, walk_ft in [(p.stop_id, 0.0), *tt.neighbours.get(p.stop_id, ())]:
                    for dep, ti, k in _window(tt.departures.get(stop_id, []), p.time, p.time + opts.transfer_max_s):
                        transfer = _connection(tt, opts, p.legs[-1], p.time, ti, k, dep, walk_ft)
                        if transfer is not None:
                            options.append((ti, k, dep, transfer))
            for ti, k, dep, transfer in options:
                expanded += 1
                trip = tt.trips[ti]
                first_dep = dep if p is None else p.first_departure
                lo, hi = window.bounds(first_dep)
                if p is None:
                    base = 0.0 if origin.trip_index is not None else window.initial_wait_weight() * (dep - origin.time) / 60
                    pairs, cells = ridden_pairs, ridden_cells
                else:
                    assert transfer is not None
                    base = p.cost + _transfer_cost(opts, transfer)
                    pairs, cells = p.pairs, p.cells
                on_bus = p is None and origin.trip_index is not None
                preferred = _is_preferred(opts, trip)
                segments = tt.segments(ti)
                repeat_s = 0.0
                new_pairs: list[tuple[str, str]] = []
                new_cells: set[tuple[int, int]] = set()
                repeated = False
                for j in range(k + 1, len(trip.stop_ids)):
                    seg_cells, _ = segments[j - 1]
                    pair = (trip.stop_ids[j - 1], trip.stop_ids[j])
                    # Once a leg re-rides a stretch, it can only be the ride home.
                    repeated = repeated or (opts.avoid_repeat and pair in pairs)
                    new_pairs.append(pair)
                    if seg_cells:
                        seg_s = trip.arrivals[j] - trip.departures[j - 1]
                        repeat_s += seg_s * len(seg_cells & cells) / len(seg_cells)
                        new_cells |= seg_cells
                    arrive = trip.arrivals[j]
                    if arrive > hi:
                        break
                    if not trip.dropoff[j]:
                        continue
                    stop_j = trip.stop_ids[j]
                    ride_s = arrive - dep
                    final_walk = goal_walk.get(stop_j)
                    back = arrive + (final_walk or 0.0) / WALK_FT_PER_S
                    finishing = final_walk is not None and lo <= back <= hi
                    if not finishing:
                        if repeated or (ride_s < opts.min_ride_s and not on_bus):
                            continue
                        if stop_j not in tt.hubs and j != len(trip.stop_ids) - 1 and stop_j not in goal_walk:
                            continue
                        if arrive > latest.get(stop_j, -math.inf):
                            continue
                    cost = base + w.repeat_road * repeat_s / 60 - (w.preferred * ride_s / 60 if preferred else 0.0)
                    legs = (p.legs if p is not None else ()) + ((ti, k, j),)
                    transfers = (p.transfers if p is not None else ()) + ((transfer,) if transfer else ())
                    if finishing:
                        walk_cost = w.walk * (final_walk or 0.0) / WALK_FT_PER_S / 60
                        complete.append((cost + walk_cost + window.off(back, first_dep)[0], legs, transfers))
                        if repeated:
                            continue
                    child = _Partial(legs, transfers, stop_j, arrive, first_dep, cost,
                                     pairs | frozenset(new_pairs), cells | frozenset(new_cells))
                    rank = cost / max((arrive - first_dep) / 60, 1.0)
                    key = (stop_j, arrive, ti)
                    if key not in children or rank < children[key][0]:
                        children[key] = (rank, child)
        if not children:
            break
        per_stop: dict[str, int] = defaultdict(int)
        beam = []
        for _, child in sorted(children.values(), key=lambda c: c[0]):
            if per_stop[child.stop_id] >= opts.per_stop_cap:
                continue
            per_stop[child.stop_id] += 1
            beam.append(child)
            if len(beam) >= opts.beam_width:
                break

    plans = _select(tt, opts, window, origin, complete, ridden_cells, goal_walk)
    result = SearchResult(plans, [], target, opts, expanded)
    if end_by is not None:
        result.earliest_return = earliest_arrival(tt, origin, goal_walk)
    if not plans and diagnose:
        if end_by is None:
            result.problems = _diagnose(tt, origin, target, opts)
        else:
            _late_fallback(tt, origin, target, opts, end_by, ridden, result)
    return result


def _bisect_suffix(rows: list[_Suffix], t: float) -> int:
    lo, hi = 0, len(rows)
    while lo < hi:
        mid = (lo + hi) // 2
        if rows[mid].depart < t:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _to_plan(tt: Timetable, legs_ix: Sequence[LegIndex], transfers: Sequence[Transfer], origin: Origin,
             cost: float, terms: dict[str, float], target_end: float | None, final_walk_ft: float = 0.0) -> Plan:
    legs = []
    for ti, k, j in legs_ix:
        trip = tt.trips[ti]
        legs.append(Leg(
            trip_id=trip.trip_id, service_date=trip.service_date, route_id=trip.route_id,
            route_name=trip.route_name, headsign=trip.headsign, direction_id=trip.direction_id,
            block_id=trip.block_id, shape_id=trip.shape_id, version=trip.version,
            board_stop=tt.stops[trip.stop_ids[k]], alight_stop=tt.stops[trip.stop_ids[j]],
            board_index=k, alight_index=j, depart=trip.departures[k], arrive=trip.arrivals[j],
            ride_ft=tt.ride_ft(ti, k, j), stops_ridden=j - k,
        ))
    return Plan(tuple(legs), tuple(transfers), origin.time, cost, terms, target_end, origin.trip_index is not None,
                tt.stops.get(origin.stop_id), final_walk_ft)


def _select(tt: Timetable, opts: PlanOptions, window: _Window, origin: Origin,
            complete: list[tuple[float, tuple[LegIndex, ...], tuple[Transfer, ...]]],
            ridden_cells: frozenset[tuple[int, int]], goal_walk: Mapping[str, float]) -> list[Plan]:
    """The best plans by exact cost, each sharing at most half its trips with those chosen before it."""
    scored = []
    seen: set[tuple[LegIndex, ...]] = set()
    for _, legs, transfers in heapq.nsmallest(400, complete, key=lambda c: c[0]):
        if legs in seen:
            continue
        seen.add(legs)
        cost, terms = _evaluate(tt, opts, window, origin, legs, transfers, ridden_cells, goal_walk)
        scored.append((cost, legs, transfers, terms))
    scored.sort(key=lambda c: c[0])
    chosen: list[tuple[set[int], Plan]] = []
    for cost, legs, transfers, terms in scored:
        trips = {ti for ti, _, _ in legs}
        if any(len(trips & other) > len(trips) / 2 for other, _ in chosen):
            continue
        last_ti, _, last_j = legs[-1]
        final_walk = goal_walk.get(tt.trips[last_ti].stop_ids[last_j], 0.0)
        chosen.append((trips, _to_plan(tt, legs, transfers, origin, cost, terms, window.end_by, final_walk)))
        if len(chosen) >= opts.alternatives:
            break
    return [plan for _, plan in chosen]


def _late_fallback(tt: Timetable, origin: Origin, target: Stop, opts: PlanOptions, end_by: float,
                   ridden: Sequence[LegIndex], result: SearchResult) -> None:
    """No return in the window: say so, and plan the earliest returns instead."""
    earliest = result.earliest_return
    if earliest is None:
        result.problems.append(f"No scheduled way back to {target.label()} at all from here (service may "
                               "have ended); consider a taxi or walking.")
        return
    if earliest > end_by + opts.late_s:
        result.problems.append(f"Can't get back to {target.label()} by {fmt_time(end_by)}: the earliest "
                               f"scheduled return is about {fmt_time(earliest)} "
                               f"({fmt_duration(earliest - end_by)} late). Plans below are the earliest returns.")
        relaxed = replace(opts, early_s=0.0, late_s=earliest - end_by + 1800, min_ride_s=0.0)
    else:
        result.problems.append(f"No return to {target.label()} between {fmt_time(end_by - opts.early_s)} and "
                               f"{fmt_time(end_by + opts.late_s)} fits the transfer window; showing the "
                               "nearest returns found.")
        relaxed = replace(opts, early_s=end_by - origin.time, late_s=max(opts.late_s, earliest - end_by) + 3600,
                          min_ride_s=0.0)
    fallback = plan_rides(tt, origin, target, relaxed, end_by, ridden, diagnose=False)
    result.plans = fallback.plans
    if not result.plans:
        result.problems.append("No plan found even then: try --max-walk-ft, a wider --transfer-max, "
                               "or --allow-repeat.")


def _diagnose(tt: Timetable, origin: Origin, target: Stop, opts: PlanOptions) -> list[str]:
    """Why no loop was found, with what would work instead."""
    problems: list[str] = []
    start_time = origin.time
    deps = tt.departures.get(origin.stop_id, [])
    window = list(_window(deps, start_time, start_time + opts.max_initial_wait_s))
    here = tt.stops.get(origin.stop_id, target)
    if origin.trip_index is None:
        if not deps:
            problems.append(f"No bus leaves {here.label()} in the planning window (no service, or the "
                            "stop isn't served that day).")
            return problems
        if not window:
            later = [d for d in deps if d[0] >= start_time]
            earlier = [d for d in deps if d[0] < start_time]
            if later:
                problems.append(f"No bus leaves {here.label()} within {opts.max_initial_wait_s / 60:.0f} min "
                                f"of the start; the next is at {fmt_time(later[0][0])} "
                                f"(route {tt.trips[later[0][1]].route_name}).")
            elif earlier:
                problems.append(f"Service from {here.label()} has ended by then; the last bus leaves at "
                                f"{fmt_time(earlier[-1][0])}.")
            return problems
    last_arrival = max((t.arrivals[i] for t in tt.trips for i, s in enumerate(t.stop_ids)
                        if s in tt.goal_walk(target.stop_id) and t.dropoff[i]), default=None)
    if last_arrival is not None and last_arrival < start_time + opts.duration_s * (1 - opts.tolerance):
        problems.append(f"The last scheduled arrival at {target.label()} is {fmt_time(last_arrival)}, "
                        "before the loop could end: service ends too early for this length.")
    problems.append(f"No loop back to {target.label()} of {fmt_duration(opts.duration_s)} "
                    f"(±{opts.tolerance:.0%}) fits the transfer window "
                    f"{opts.transfer_min_s / 60:.0f}–{opts.transfer_max_s / 60:.0f} min "
                    f"and minimum ride {opts.min_ride_s / 60:.0f} min.")
    wide = replace(opts, tolerance=0.9, alternatives=8)
    found = plan_rides(tt, origin, target, wide, diagnose=False).plans
    if found:
        lengths = sorted({round(p.elapsed_s / 60) for p in found}, key=lambda x: abs(x * 60 - opts.duration_s))
        problems.append("Loops that do fit last " + ", ".join(fmt_duration(x * 60) for x in lengths[:5])
                        + "; try one of those with --duration.")
    else:
        problems.append("No loop of any length nearby was found: try another start time, a busier stop, "
                        "a wider transfer window (--transfer-max), --max-walk-ft for walking transfers, "
                        "or --allow-repeat.")
    return problems


# --- formatting -----------------------------------------------------------------------------


def fmt_time(ts: float) -> str:
    return datetime.fromtimestamp(ts, LOCAL_TZ).strftime("%H:%M")


def fmt_duration(seconds: float) -> str:
    minutes = int(round(seconds / 60))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def local_start(day: date, hhmm: str) -> float:
    """Epoch seconds of a local wall-clock time on a day (`HH:MM`; 24:30 means 00:30 the next day)."""
    h, mi = (int(x) for x in hhmm.split(":"))
    extra, h = divmod(h, 24)
    return datetime.combine(day + timedelta(days=extra), time(h, mi), LOCAL_TZ).timestamp()




def _transfers(n: int) -> str:
    return f"{n} transfer" if n == 1 else f"{n} transfers"


def format_plan(plan: Plan, index: int | None = None) -> str:
    """A readable itinerary in local time."""
    lines = []
    head = f"Plan {index}" if index is not None else "Plan"
    lines.append(f"{head}: {fmt_time(plan.first_departure)}–{fmt_time(plan.end)}, "
                 f"{fmt_duration(plan.elapsed_s)} ({_transfers(plan.n_transfers)}, "
                 f"{plan.ride_ft / FT_PER_MILE:.1f} route-miles; cost {plan.cost:.1f})")
    if plan.target_end is not None:
        off = plan.end - plan.target_end
        when = "on time" if abs(off) < 60 else (
            f"{fmt_duration(-off)} early" if off < 0 else f"{fmt_duration(off)} LATE")
        lines.append(f"  Back at {plan.legs[-1].alight_stop.label()} at {fmt_time(plan.end)}: {when} "
                     f"(target {fmt_time(plan.target_end)}).")
    initial = plan.first_departure - plan.start_time
    if not plan.on_bus and initial > 30:
        first = plan.legs[0].board_stop
        o = plan.origin_stop
        if o is not None and o.stop_id != first.stop_id:
            lines.append(f"  Walk {_haversine_ft(o.lat, o.lon, first.lat, first.lon):.0f} ft from {o.label()} "
                         f"to {first.label()}.")
        lines.append(f"  Be at {first.label()} by {fmt_time(max(plan.start_time, plan.first_departure - 120))} "
                     f"(first bus {fmt_duration(initial)} after {fmt_time(plan.start_time)}).")
    for i, leg in enumerate(plan.legs):
        heads = f" to {leg.headsign}" if leg.headsign else ""
        lines.append(f"  {i + 1}. Route {leg.route_name}{heads}  [trip {leg.trip_id}]")
        if i == 0 and plan.on_bus:
            lines.append(f"     stay on  (now at/near {leg.board_stop.label()}, {fmt_time(leg.depart)})")
        else:
            lines.append(f"     board  {fmt_time(leg.depart)}  {leg.board_stop.label()}")
        lines.append(f"     alight {fmt_time(leg.arrive)}  {leg.alight_stop.label()}")
        lines.append(f"     ride {fmt_duration(leg.ride_s)}, {leg.stops_ridden} stops, "
                     f"{leg.ride_ft / FT_PER_MILE:.1f} mi")
        if i < len(plan.transfers):
            t = plan.transfers[i]
            nxt = plan.legs[i + 1]
            if t.stay_on:
                what = f"stay on: the same bus continues as route {nxt.route_name}; check with the driver"
            elif t.walk_ft > 0:
                what = f"walk {t.walk_ft:.0f} ft to {nxt.board_stop.label()}"
            else:
                what = "transfer at the same stop"
            lines.append(f"     -- wait {fmt_duration(t.wait_s)} ({what})")
    if plan.final_walk_ft > 0:
        lines.append(f"  Walk {plan.final_walk_ft:.0f} ft back to the start stop.")
    lines.append(f"  Totals: on buses {fmt_duration(plan.ride_s)}, waiting {fmt_duration(plan.wait_s)}, "
                 f"{_transfers(plan.n_transfers)}, {plan.ride_ft / FT_PER_MILE:.1f} route-miles, "
                 f"routes {', '.join(dict.fromkeys(leg.route_name for leg in plan.legs))}")
    return "\n".join(lines)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, LOCAL_TZ).isoformat()


def stop_json(s: Stop) -> dict[str, object]:
    return {"stop_id": s.stop_id, "stop_code": s.code, "name": s.name, "lat": s.lat, "lon": s.lon,
            "routes": list(s.routes)}


def plan_json(plan: Plan) -> dict[str, object]:
    """A plan as JSON-able data (what `--json` prints and the saved plan file holds)."""
    return {
        "start_time": _iso(plan.start_time), "first_departure": _iso(plan.first_departure), "end": _iso(plan.end),
        "end_ts": plan.end, "target_end": _iso(plan.target_end) if plan.target_end is not None else None,
        "elapsed_min": round(plan.elapsed_s / 60, 1), "ride_min": round(plan.ride_s / 60, 1),
        "wait_min": round(plan.wait_s / 60, 1), "transfers": plan.n_transfers, "on_bus": plan.on_bus,
        "final_walk_ft": round(plan.final_walk_ft),
        "route_miles": round(plan.ride_ft / FT_PER_MILE, 2), "cost": round(plan.cost, 2),
        "cost_terms": {k: round(v, 2) for k, v in plan.terms.items()},
        "legs": [
            {"route_id": leg.route_id, "route": leg.route_name, "headsign": leg.headsign, "trip_id": leg.trip_id,
             "service_date": leg.service_date, "block_id": leg.block_id, "shape_id": leg.shape_id,
             "board_index": leg.board_index, "alight_index": leg.alight_index,
             "board": stop_json(leg.board_stop), "depart": _iso(leg.depart), "depart_ts": leg.depart,
             "alight": stop_json(leg.alight_stop), "arrive": _iso(leg.arrive), "arrive_ts": leg.arrive,
             "ride_min": round(leg.ride_s / 60, 1), "stops": leg.stops_ridden,
             "miles": round(leg.ride_ft / FT_PER_MILE, 2)}
            for leg in plan.legs
        ],
        "waits": [{"wait_min": round(t.wait_s / 60, 1), "walk_ft": round(t.walk_ft), "stay_on": t.stay_on}
                  for t in plan.transfers],
    }


def detour_notes(plan: Plan, modifications: Sequence[ModificationVersion]) -> list[str]:
    """Detours (RT trip modifications) seen in the feed that list a planned trip on its date.

    Only what had been published when the data was collected: detours for a future
    date are often announced (or renewed) later.
    """
    notes = []
    for leg in plan.legs:
        for mv in modifications:
            if leg.trip_id in mv.trips and leg.service_date in mv.service_dates:
                notes.append(f"Route {leg.route_name} trip {leg.trip_id} is listed in detour "
                             f"{mv.modifications_id} (BusTime pattern {mv.pattern_id}) on {leg.service_date}.")
                break
    return notes


# --- replanning -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SavedLeg:
    trip_id: str
    service_date: str
    route: str
    board_index: int
    alight_index: int
    depart: float
    arrive: float


@dataclass(frozen=True)
class SavedPlan:
    """What a replan needs from a saved plan file: where to return, by when, and what was ridden."""

    date: date
    return_stop_id: str
    end: float
    legs: tuple[SavedLeg, ...]


def saved_plan_json(day: date, stop: Stop, start: float, duration_s: float, plans: Sequence[Plan],
                    **extra: object) -> dict[str, object]:
    """The file `plan` saves (and prints with --json): every plan, the first being the one followed."""
    return {
        "date": day.isoformat(), "start": _iso(start), "duration_min": round(duration_s / 60, 1),
        "stop": stop_json(stop), "return_to": stop.stop_id,
        "plans": [plan_json(p) for p in plans], **extra,
    }


def load_saved_plan(data: Mapping[str, Any], choice: int = 1) -> SavedPlan:
    """Read a saved plan file (`saved_plan_json`); `choice` is the plan followed (1-based)."""
    plans = data.get("plans")
    if not isinstance(plans, list) or not plans:
        raise ValueError("the saved plan file has no plans")
    if not 1 <= choice <= len(plans):
        raise ValueError(f"the saved plan file has {len(plans)} plans; plan {choice} is out of range")
    plan = plans[choice - 1]
    legs = tuple(
        SavedLeg(str(leg["trip_id"]), str(leg["service_date"]), str(leg["route"]), int(leg["board_index"]),
                 int(leg["alight_index"]), float(leg["depart_ts"]), float(leg["arrive_ts"]))
        for leg in plan["legs"]
    )
    return SavedPlan(date.fromisoformat(str(data["date"])), str(data["return_to"]), float(plan["end_ts"]), legs)


def ridden_legs(tt: Timetable, legs: Sequence[SavedLeg], now: float) -> list[LegIndex]:
    """The parts of a saved plan's legs already ridden by `now` (as timetable trip indices)."""
    lookup = {(t.trip_id, t.service_date): i for i, t in enumerate(tt.trips)}
    out: list[LegIndex] = []
    for leg in legs:
        ti = lookup.get((leg.trip_id, leg.service_date))
        if ti is None or leg.depart >= now:
            continue
        trip = tt.trips[ti]
        j = min(leg.alight_index, len(trip.stop_ids) - 1)
        while j > leg.board_index and trip.arrivals[j] > now:
            j -= 1
        if j > leg.board_index:
            out.append((ti, leg.board_index, j))
    return out


class TripNotFound(LookupError):
    """No trip of the route calls at the stop around now."""


def current_trip(tt: Timetable, route: str, stop_id: str, now: float, trip_id: str | None = None,
                 headsign: str | None = None, prefer: Iterable[str] = (), before_s: float = 900.0,
                 after_s: float = 1200.0) -> tuple[int, int]:
    """The (trip index, stop index) of the route `route` trip at, or next calling at,
    `stop_id` around `now`: its time there from `before_s` before to `after_s` after
    now, the plan's trips (`prefer`) first, then the nearest in time."""
    preferred = set(prefer)
    best: tuple[tuple[int, float], int, int] | None = None
    for ti, trip in enumerate(tt.trips):
        if route not in (trip.route_name, trip.route_id):
            continue
        if trip_id is not None and trip.trip_id != trip_id:
            continue
        if headsign is not None and headsign.lower() not in (trip.headsign or "").lower():
            continue
        for k, sid in enumerate(trip.stop_ids[:-1]):
            if sid != stop_id or not now - before_s <= trip.arrivals[k] <= now + after_s:
                continue
            key = (0 if trip.trip_id in preferred else 1, abs(trip.arrivals[k] - now))
            if best is None or key < best[0]:
                best = (key, ti, k)
    if best is None:
        raise TripNotFound(f"no route {route} trip calls at stop {stop_id} between "
                           f"{fmt_time(now - before_s)} and {fmt_time(now + after_s)}")
    return best[1], best[2]


def apply_live(tt: Timetable, updates: Sequence[TripUpdateRecord], now: float) -> tuple[Timetable, int]:
    """The timetable with GTFS-RT predictions applied.

    Predicted stops take their predicted times, later unpredicted stops keep the last
    predicted delay, and stops before the first prediction (already passed) keep their
    schedule. Each update goes to the run of its trip id nearest `now`. Returns the
    new timetable and how many trips changed.
    """
    runs: dict[str, list[int]] = defaultdict(list)
    for ti, trip in enumerate(tt.trips):
        runs[trip.trip_id].append(ti)

    def distance(i: int) -> float:
        t = tt.trips[i]
        return 0.0 if t.start <= now <= t.end else min(abs(t.start - now), abs(t.end - now))

    trips = list(tt.trips)
    changed = 0
    for update in updates:
        candidates = runs.get(update.trip_id)
        if not candidates or not update.stops:
            continue
        ti = min(candidates, key=distance)
        trip = tt.trips[ti]
        by_seq = {s.stop_sequence: s for s in update.stops}
        arr, dep = list(trip.arrivals), list(trip.departures)
        delay: float | None = None
        for i in range(len(trip.stop_ids)):
            record = by_seq.get(trip.stop_sequences[i]) if trip.stop_sequences else None
            if record is not None and record.stop_id != trip.stop_ids[i]:
                record = None
            a = d = None
            if record is not None:
                if record.arrival_time is not None:
                    a = float(record.arrival_time)
                elif record.arrival_delay is not None:
                    a = trip.arrivals[i] + record.arrival_delay
                if record.departure_time is not None:
                    d = float(record.departure_time)
                elif record.departure_delay is not None:
                    d = trip.departures[i] + record.departure_delay
            if a is not None or d is not None:
                arr[i] = a if a is not None else d if d is not None else arr[i]
                dep[i] = d if d is not None else arr[i]
                delay = dep[i] - trip.departures[i]
            elif delay is not None:
                arr[i], dep[i] = trip.arrivals[i] + delay, trip.departures[i] + delay
        for i in range(len(arr)):
            if i > 0:
                arr[i] = max(arr[i], dep[i - 1])
            dep[i] = max(dep[i], arr[i])
        if arr != list(trip.arrivals) or dep != list(trip.departures):
            trips[ti] = replace(trip, arrivals=tuple(arr), departures=tuple(dep))
            changed += 1
    return Timetable(tt.stops, trips, tt.max_walk_ft), changed


def delay_trip(tt: Timetable, ti: int, k: int, now: float) -> Timetable:
    """The timetable with trip `ti` running late from its stop `k` on, if the rider (on
    it, at stop `k` at `now`) sees it behind schedule: the delay carried to the end of
    the trip (buses rarely make time up; early buses hold, so early isn't applied)."""
    trip = tt.trips[ti]
    delay = now - trip.arrivals[k]
    if delay <= 0:
        return tt
    arr = trip.arrivals[:k] + tuple(t + delay for t in trip.arrivals[k:])
    dep = trip.departures[:k] + tuple(t + delay for t in trip.departures[k:])
    trips = list(tt.trips)
    trips[ti] = replace(trip, arrivals=arr, departures=dep)
    return Timetable(tt.stops, trips, tt.max_walk_ft)


async def _fetch_trips(transport: httpx.AsyncBaseTransport | None) -> bytes:
    async with make_client(transport) as client:
        return await get_bytes(client, TRIPS_URL)


def fetch_trip_updates(transport: httpx.AsyncBaseTransport | None = None) -> list[TripUpdateRecord]:
    """One fetch of TheRide's GTFS-RT trip updates, with our User-Agent (raises on failure)."""
    return trip_update_records(parse_feed(asyncio.run(_fetch_trips(transport))))
