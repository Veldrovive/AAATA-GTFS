"""The visualiser's one link to the particle model (`aaata_gtfs.model.particle`).

**This is the only module of `vizapp` that imports the particle model.** The
model is changing (new parameters, new waiting states), so everything that
depends on its internals is here: building layouts and parameters, the
particle state encoding, the simulators and the filter loop. The rest of the
app sees plain numpy arrays and the frozen dataclasses defined below.

Two engines simulate forward:

- `exact`: `simulate.simulate_path`, the model's reference simulator, one
  path per particle (starts moving, or held at a stop until its scheduled
  departure);
- `vectorised`: the filters' propagation (`ParticleModel.step` in JAX, the
  same chain with the waits integrated out, checked against the simulator by
  `tests/test_particle.py`; `forecast.propagate`), all particles at once. It
  can also start a bus part-way through a wait (at a light or dwelling at a
  stop).

The filter replay is `smc.run_filter(keep_particles=True)` on one trip:
every particle's state at every second, and the ancestors and observation
weights at pings, from which the predictive distribution at every second and
the prior and posterior at every ping follow. Smoothed paths are sweeps of the
conditional filter with ancestor sampling. Trips are padded to a multiple of
`PAD_STEPS` seconds (and horizons likewise), so the compiled programs are
reused across trips of similar length.
"""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

#: Display modes, in this order (the codes the frontend colours by).
DISPLAY_MODES = ("moving", "queued", "light", "dwell", "hold", "done")
MOVING, QUEUED, AT_LIGHT, DWELLING, HOLDING, FINISHED = range(6)

#: Quantile levels reported for position against time.
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)

#: Trips and horizons are padded to a multiple of this many seconds (one compiled program per size).
PAD_STEPS = 300

StartMode = Literal["moving", "light", "dwell", "hold"]
Engine = Literal["auto", "exact", "vectorised"]


# ------------------------------------------------------------------ layouts and parameters


@dataclass(frozen=True)
class RouteElement:
    kind: Literal["stop", "light"]
    dist_ft: float
    ref: str
    #: Index among the stops (for a stop) or the lights.
    index: int
    stop_sequence: int | None = None
    name: str | None = None
    code: str | None = None
    lat: float | None = None
    lon: float | None = None


@dataclass(frozen=True)
class RouteGeometry:
    """A shape's path for display: vertices with their distance along it."""

    lat: np.ndarray
    lon: np.ndarray
    dist_ft: np.ndarray


@dataclass(frozen=True)
class ModelData:
    """A model ready to use: its layout (opaque to the rest of the app), its
    parameters and what the app displays of them."""

    key: str
    length_ft: float
    elements: tuple[RouteElement, ...]
    geometry: RouteGeometry | None
    #: Per-element and global parameter summaries in physical units.
    param_summary: dict[str, Any]
    sigma_ft: float
    outlier: float
    #: Each stop's no-hold departure step from the start (for nominal schedules).
    nominal_departures: np.ndarray
    timepoints: np.ndarray
    route_id: str | None
    static_version: str | None
    shape_id: str | None
    layout: Any = field(repr=False)
    params: Any = field(repr=False)
    #: The shape's whole stop list (the last stop too), to match real trips by, if not the layout's stops.
    stop_ids: tuple[str, ...] = ()

    @property
    def stops(self) -> list[RouteElement]:
        return [e for e in self.elements if e.kind == "stop"]

    @property
    def lights(self) -> list[RouteElement]:
        return [e for e in self.elements if e.kind == "light"]


class ModelError(ValueError):
    """A model can't be built (missing files, parameters that don't fit the layout, …)."""


def read_params(path: Path, which: Literal["fitted", "true"] = "fitted") -> Any:
    """`ParticleParams` from a `params.npz` (keys prefixed `fitted_` / `true_`, or bare)."""
    from aaata_gtfs.model.particle.params import ParticleParams

    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    prefix = f"{which}_"
    if prefix + "seg_mu" in d:
        return ParticleParams.from_dict(d, prefix)
    if which == "fitted" and "seg_mu" in d:
        return ParticleParams.from_dict(d)
    raise ModelError(f"{path}: no {which} parameters")


def has_params(path: Path, which: Literal["fitted", "true"]) -> bool:
    try:
        with np.load(path) as z:
            return f"{which}_seg_mu" in z.files or (which == "fitted" and "seg_mu" in z.files)
    except (OSError, ValueError):
        return False


def _check_dims(layout: Any, params: Any, what: str) -> None:
    n_seg, n_l, n_s = layout.n_segments, len(layout.lights), len(layout.stops)
    got = (len(params.seg_mu), len(params.p_red), len(params.p_stop))
    if got != (n_seg, n_l, n_s):
        raise ModelError(
            f"{what}: parameters have {got[0]} segments, {got[1]} lights, {got[2]} stops; the layout has "
            f"{n_seg}, {n_l}, {n_s}"
        )


def _summary(layout: Any, params: Any) -> dict[str, Any]:
    p = params
    lengths = layout.segment_lengths_ft()
    starts = layout.segment_starts_ft()
    out: dict[str, Any] = {
        "segments": {
            "start_ft": starts.tolist(),
            "length_ft": lengths.tolist(),
            "moving_mph": p.moving_speed_mph().tolist(),
            "effective_mph": p.effective_speed_mph().tolist(),
            "step_sigma": np.asarray(p.seg_sigma).tolist(),
            "queue_entry": np.asarray(p.seg_queue).tolist(),
        },
        "lights": {
            "p_red": np.asarray(p.p_red).tolist(),
            "mean_red_wait_s": p.mean_red_wait_s().tolist(),
            "median_queue_ft": p.median_red_q_ft().tolist(),
        },
        "stops": {
            "p_stop": np.asarray(p.p_stop).tolist(),
            "mean_dwell_s": p.mean_dwell_s().tolist(),
            "p_hold": np.asarray(p.p_hold).tolist(),
        },
        "scalars": {
            "queue_exit": float(p.queue_exit),
            "red_tau": float(p.red_tau),
            "red_q_sigma": float(p.red_q_sigma),
            "sigma_ft": float(p.sigma_ft),
            "outlier": float(p.outlier),
        },
    }
    return out


def _elements(layout: Any, geometry: Any | None) -> tuple[RouteElement, ...]:
    stops_by_key: dict[tuple[str, int | None], Any] = {}
    if geometry is not None:
        stops_by_key = {(s.stop_id, s.stop_sequence): s for s in geometry.stops}
    out = []
    kidx = layout.kind_index()
    for i, e in enumerate(layout.elements):
        name = code = None
        lat = lon = None
        if geometry is not None:
            lat, lon = geometry.point_at(float(e.dist_ft))
            if e.kind == "stop" and (s := stops_by_key.get((e.ref, e.stop_sequence))) is not None:
                name, code = s.name, s.stop_code
        out.append(RouteElement(e.kind, float(e.dist_ft), e.ref, int(kidx[i]), e.stop_sequence, name, code, lat, lon))
    return tuple(out)


def _nominal(layout: Any, params: Any, seed: int = 0) -> np.ndarray:
    from aaata_gtfs.model.particle.simulate import nominal_departures

    return nominal_departures(layout, params, np.random.default_rng([seed, 5]))


def synthetic_model(seed: int, length_mi: float, sigma_ft: float, params_path: Path,
                    which: Literal["fitted", "true"]) -> ModelData:
    """A simulation-study route (no map) with a run's parameters."""
    from aaata_gtfs.model.particle.study import study_setup

    study, _ = study_setup(seed, length_mi, sigma_ft)
    params = read_params(params_path, which)
    _check_dims(study.layout, params, str(params_path))
    layout = study.layout
    return ModelData(
        f"synthetic:seed{seed}:{length_mi:g}mi", float(layout.length_ft), _elements(layout, None), None,
        _summary(layout, params), float(params.sigma_ft), float(params.outlier),
        np.asarray(study.nominal, dtype=float), np.asarray(study.timepoints, dtype=bool), None, None, None,
        layout, params,
    )


@dataclass(frozen=True)
class RealShape:
    """A static shape and the database pieces needed for it."""

    version: str
    shape_id: str
    route_id: str
    geometry: Any  # ShapeGeometry
    stop_ids: tuple[str, ...]


def real_model(data_path: Path, shape_key: str, params_path: Path) -> ModelData:
    """A real shape (from the read-only database and the latest OSM signals)
    with a fit's parameters. `shape_key` is `static:<version>:<shape_id>` or a
    bare shape id (then the latest static version that has it)."""
    from aaata_gtfs.model.particle.layout import build_particle_layout
    from aaata_gtfs.osm import latest_signals_blob, load_signals, lights_on_shape

    params = read_params(params_path, "fitted")
    blob = latest_signals_blob(data_path)
    if blob is None:
        raise ModelError("no OSM signals in the data path; run scripts/fetch_osm_signals.py")
    signals = load_signals(blob)
    errors = []
    for shape in real_shapes(data_path, shape_key):
        layout = build_particle_layout(shape.geometry, lights_on_shape(shape.geometry, signals))
        try:
            _check_dims(layout, params, str(params_path))
        except ModelError as e:
            errors.append(str(e))
            continue
        g = shape.geometry
        geometry = RouteGeometry(np.asarray(g.latitudes, dtype=float), np.asarray(g.longitudes, dtype=float),
                                 np.asarray(g.cum_dist_ft, dtype=float))
        timepoints = np.zeros(len(layout.stops), dtype=bool)
        return ModelData(
            layout.key, float(layout.length_ft), _elements(layout, g), geometry, _summary(layout, params),
            float(params.sigma_ft), float(params.outlier), _nominal(layout, params), timepoints, shape.route_id,
            shape.version, shape.shape_id, layout, params,
        )
    raise ModelError("; ".join(errors) or f"no static trips with shape {shape_key}")


def network_model(data_path: Path, shape_key: str, params_path: Path, layout_path: Path,
                  stop_ids: Sequence[str] = ()) -> ModelData:
    """A shape of a network fit (`particle_study.py network`): the layout it
    was fitted on (from `layout.json`: elements at its network nodes,
    boundaries where its parameter group changes) with its own parameters
    (gathered from the shared rows), drawn on the static shape with that stop
    list."""
    import json

    from aaata_gtfs.model.particle.layout import ParticleLayout

    try:
        layout = ParticleLayout.from_dict(json.loads(layout_path.read_text()))
    except (OSError, ValueError, KeyError) as e:
        raise ModelError(f"{layout_path}: {e}") from e
    params = read_params(params_path, "fitted")
    _check_dims(layout, params, str(params_path))
    shapes = real_shapes(data_path, shape_key)
    if not shapes:
        raise ModelError(f"no static trips with shape {shape_key}")
    shape = next((s for s in shapes if stop_ids and s.stop_ids == tuple(stop_ids)), shapes[0])
    g = shape.geometry
    geometry = RouteGeometry(np.asarray(g.latitudes, dtype=float), np.asarray(g.longitudes, dtype=float),
                             np.asarray(g.cum_dist_ft, dtype=float))
    with np.load(params_path) as z:
        timepoints = (np.asarray(z["timepoint"], dtype=bool) if "timepoint" in z.files
                      else np.zeros(len(layout.stops), dtype=bool))
    if len(timepoints) != len(layout.stops):
        timepoints = np.zeros(len(layout.stops), dtype=bool)
    return ModelData(
        layout.key, float(layout.length_ft), _elements(layout, g), geometry, _summary(layout, params),
        float(params.sigma_ft), float(params.outlier), _nominal(layout, params), timepoints, shape.route_id,
        shape.version, shape.shape_id, layout, params, tuple(stop_ids),
    )


def real_shapes(data_path: Path, shape_key: str) -> list[RealShape]:
    """The stop lists static trips use on a shape, most used first."""
    from collections import Counter

    from aaata_gtfs import db
    from aaata_gtfs.config import db_path
    from aaata_gtfs.shapes import GeometryResolver
    from aaata_gtfs.static_gtfs import StaticGtfs

    parts = shape_key.split(":")
    version, shape_id = (parts[1], parts[2]) if len(parts) == 3 and parts[0] == "static" else (None, shape_key)
    path = db_path(data_path)
    if not path.exists():
        raise ModelError(f"no database at {path}")
    session = db.connect(path, read_only=True)
    try:
        static = StaticGtfs(session)
        resolver = GeometryResolver(session, static, data_path)
        versions = [version] if version is not None else [v.id for v in static.versions]
        for ver in versions:
            if static.version(ver) is None:
                continue
            trips = [t for rid in static.routes(ver) for t in static.route_trips(ver, rid) if t.shape_id == shape_id]
            if not trips:
                continue
            by_stops: Counter[tuple[str, ...]] = Counter()
            first: dict[tuple[str, ...], Any] = {}
            for t in trips:
                key = tuple(s.stop_id for s in resolver.trip_stops(t))
                by_stops[key] += 1
                first.setdefault(key, t)
            out = []
            for key, _ in by_stops.most_common():
                g = resolver.static_geometry(first[key])
                if g is not None:
                    out.append(RealShape(ver, shape_id, first[key].route_id, g, key))
            return out
        return []
    finally:
        session.close()


# ------------------------------------------------------------------ trips


@dataclass(frozen=True)
class TripData:
    """One trip to replay: pings at steps (s) after its first, and schedules."""

    key: str
    steps: np.ndarray
    dist_ft: np.ndarray
    sched_steps: np.ndarray
    timepoint: np.ndarray
    start_ts: float | None = None
    trip_id: str | None = None
    service_date: str | None = None
    vehicle_id: str | None = None
    true_dist_ft: np.ndarray | None = None
    #: The true display mode at every step (simulated trips).
    true_mode: np.ndarray | None = None

    @property
    def duration_s(self) -> int:
        return int(self.steps[-1])


def _schedules(model: ModelData, rng: np.random.Generator) -> np.ndarray:
    from aaata_gtfs.model.particle.simulate import schedules

    return schedules(model.nominal_departures, rng)


def simulated_trip(model: ModelData, seed: int, cadence: tuple[int, int] = (25, 35)) -> TripData:
    """A trip simulated from the model's own parameters (exact simulator),
    with a schedule as in the simulation study and pings at the feed's cadence."""
    from aaata_gtfs.model.chain import ping_steps
    from aaata_gtfs.model.particle.simulate import observe, simulate_path

    rng = np.random.default_rng([seed, 11])
    sched = _schedules(model, rng)
    path = simulate_path(model.layout, model.params, sched, rng, linger=60)
    steps = np.array(ping_steps(path.n_steps, rng, *cadence), dtype=int)
    y = observe(path, steps, model.params, model.length_ft, rng)
    modes = _display_modes(path.mode, path.kind)
    return TripData(f"sim:{seed}", steps, y, np.asarray(sched, dtype=int), model.timepoints.copy(),
                    true_dist_ft=np.asarray(path.x, dtype=float), true_mode=modes)


def real_trips(model: ModelData, data_path: Path, start_ts: float, end_ts: float,
               trim: bool = True) -> tuple[list[TripData], dict[str, int]]:
    """Real trips on the model's shape (and stop list) from the read-only
    database, reconstructed (`trips.reconstruct`) and, with `trim`, with the
    layovers at each end dropped (`model.data.trim_terminal_waits`, as
    `particle_study.py real` and `fit_shape.py --trim-terminals` do). Only the positions of vehicles seen on the shape's route are
    reconstructed. Returns the trips and counts of what was dropped."""
    from aaata_gtfs import db
    from aaata_gtfs.config import db_path
    from aaata_gtfs.model.particle.data import particle_trip, trim_terminals
    from aaata_gtfs.shapes import GeometryResolver
    from aaata_gtfs.static_gtfs import StaticGtfs
    from aaata_gtfs.trips import load_assignments, load_sightings, reconstruct

    if model.shape_id is None:
        raise ModelError("real trips need a model on a real shape")
    session = db.connect(db_path(data_path), read_only=True)
    try:
        static = StaticGtfs(session)
        resolver = GeometryResolver(session, static, data_path)
        sightings = load_sightings(session, start_ts, end_ts)
        vehicles = {s.vehicle_id for s in sightings if s.route_id == model.route_id}
        sightings = [s for s in sightings if s.vehicle_id in vehicles]
        recon = reconstruct(sightings, resolver, load_assignments(session, static, start_ts, end_ts))
        stop_ids = tuple(e.ref for e in model.stops)
        out: list[TripData] = []
        counts = {"trajectories": 0, "other_stop_list": 0, "trimmed_away": 0}
        for traj in recon.trajectories:
            g = traj.geometry
            if g.shape_id != model.shape_id or not g.key.startswith("static:"):
                continue
            counts["trajectories"] += 1
            if (tuple(s.stop_id for s in g.stops) != model.stop_ids if model.stop_ids
                    else tuple(s.stop_id for s in g.stops[:-1]) != stop_ids):
                counts["other_stop_list"] += 1
                continue
            trip = particle_trip(traj, model.layout, static)
            if trim:
                trimmed = trim_terminals(trip, model.length_ft)
                if trimmed is None:
                    counts["trimmed_away"] += 1
                    continue
                trip = trimmed
            key = f"real:{trip.trip_id}:{trip.service_date}:{trip.vehicle_id}:{trip.start_ts}"
            out.append(TripData(key, np.asarray(trip.steps, dtype=int), np.asarray(trip.dist_ft, dtype=float),
                                np.asarray(trip.sched_steps, dtype=int), np.asarray(trip.timepoint, dtype=bool),
                                float(trip.start_ts), trip.trip_id, trip.service_date, trip.vehicle_id))
        out.sort(key=lambda t: t.start_ts or 0.0)
        return out, counts
    finally:
        session.close()


def data_time_range(data_path: Path) -> tuple[float, float] | None:
    from aaata_gtfs import db
    from aaata_gtfs.config import db_path
    from aaata_gtfs.queries import data_time_range as _range

    path = db_path(data_path)
    if not path.exists():
        return None
    session = db.connect(path, read_only=True)
    try:
        r = _range(session)
        return None if r is None else (float(r[0]), float(r[1]))
    finally:
        session.close()


@dataclass(frozen=True)
class ScheduledTrip:
    trip_id: str
    service_date: str
    headsign: str | None
    #: Epoch seconds of the scheduled departure at each of the model's stops (nan if unknown).
    departures_ts: np.ndarray


def scheduled_trips(model: ModelData, data_path: Path, service_date: str) -> list[ScheduledTrip]:
    """The static trips on the model's shape and stop list running on a service date."""
    from aaata_gtfs import db
    from aaata_gtfs.config import db_path
    from aaata_gtfs.service_dates import schedule_ts
    from aaata_gtfs.static_gtfs import StaticGtfs

    if model.shape_id is None or model.route_id is None:
        return []
    session = db.connect(db_path(data_path), read_only=True)
    try:
        static = StaticGtfs(session)
        version = static.version_for(service_date)
        if version is None:
            return []
        stop_keys = [(e.ref, e.stop_sequence) for e in model.stops]
        out = []
        for trip in static.route_trips(version, model.route_id):
            if trip.shape_id != model.shape_id or not static.runs_on(version, trip.service_id, service_date):
                continue
            times: dict[tuple[str, int | None], int | None] = {
                (st.stop_id, st.stop_sequence): st.departure_s for st in static.stop_times(version, trip.trip_id)
            }
            if not all(k in times for k in stop_keys):
                continue
            secs = [times[k] for k in stop_keys]
            deps = np.array([float("nan") if s is None else schedule_ts(service_date, s) for s in secs])
            out.append(ScheduledTrip(trip.trip_id, service_date, trip.headsign, deps))
        out.sort(key=lambda t: float(np.nanmin(t.departures_ts)) if np.isfinite(t.departures_ts).any() else 0.0)
        return out
    finally:
        session.close()


# ------------------------------------------------------------------ states


def _display_modes(mode: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """The model's (mode, episode kind) as display modes (`DISPLAY_MODES`)."""
    from aaata_gtfs.model.particle.simulate import AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, QUEUE, START

    out = np.full(mode.shape, MOVING, dtype=np.uint8)
    out[mode == QUEUE] = QUEUED
    at = mode == AT
    out[at & (kind == LIGHT)] = AT_LIGHT
    out[at & ((kind == DWELL) | (kind == DWELL_HOLD))] = DWELLING
    out[at & ((kind == HOLD) | (kind == START))] = HOLDING
    out[mode == DONE] = FINISHED
    return out


def _model(model: ModelData, max_step_ft: float | None = None) -> Any:
    from aaata_gtfs.model.particle.model import MAX_STEP_FT, ParticleModel

    return ParticleModel.build(model.layout, model.params, MAX_STEP_FT if max_step_ft is None else max_step_ft)


def _capped_filter(model: ModelData, *args: Any, **kwargs: Any) -> Any:
    """`smc.run_filter` on the model, again with twice the step cap whenever a step crossed more elements than
    its crossing passes allow (fits with wide step laws; the cap only bounds the passes, as in the scripts)."""
    from aaata_gtfs.model.particle.model import MAX_STEP_FT
    from aaata_gtfs.model.particle.smc import CrossingCapExceeded
    from aaata_gtfs.model.particle.smc import run_filter as smc_filter

    cap = MAX_STEP_FT
    while True:
        try:
            return smc_filter(_model(model, cap), *args, **kwargs)
        except CrossingCapExceeded:
            if cap > 1e9:
                raise
            cap *= 2


def _padded(n: int) -> int:
    return -(-max(n, 1) // PAD_STEPS) * PAD_STEPS


def _key(seed: int) -> Any:
    import jax

    return jax.random.key(seed, impl="rbg")


def _trip_data(pm: Any, sched: np.ndarray) -> Any:
    import jax.numpy as jnp

    return pm.sched_elements(jnp.asarray(np.asarray(sched, dtype=np.int32)[None]))


def _propagate(pm: Any, s: Any, t0: int, sched: np.ndarray, horizon_s: int, seed: int) -> Any:
    """States `[horizon_s, N]` (numpy) after each of the next `horizon_s` steps from `s` (`[1, N]`) at `t0`."""
    import jax.numpy as jnp

    from aaata_gtfs.model.particle.forecast import propagate
    from aaata_gtfs.model.particle.smc import CrossingCapExceeded, to_host

    states, cut = propagate(pm, s, jnp.asarray([t0], dtype=jnp.int32), _trip_data(pm, sched), _key(seed),
                            _padded(horizon_s))
    if int(cut):
        raise CrossingCapExceeded(f"{int(cut)} lane-steps crossed more elements than the crossing cap allows")
    return to_host(states)


@dataclass(frozen=True)
class Frames:
    """Particles over time: `x` and `mode` are `[T + 1, N]` (every second);
    `reached` / `departed` `[n_stops, T + 1]` are the fractions of particles
    that have reached / left each stop."""

    x: np.ndarray
    mode: np.ndarray
    reached: np.ndarray
    departed: np.ndarray
    engine: str
    seconds: float


def _stop_passage(model: ModelData, k: np.ndarray, mode_disp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    stop_el = [i for i, e in enumerate(model.elements) if e.kind == "stop"]
    reached = np.zeros((len(stop_el), k.shape[0]))
    departed = np.zeros((len(stop_el), k.shape[0]))
    waiting_any = (mode_disp == DWELLING) | (mode_disp == HOLDING)
    for j, e in enumerate(stop_el):
        r = k > e
        reached[j] = r.mean(-1)
        departed[j] = (r & ~(waiting_any & (k - 1 == e))).mean(-1)
    return reached, departed


def nearest_element(model: ModelData, kind: Literal["stop", "light"], dist_ft: float) -> RouteElement | None:
    cands = [e for e in model.elements if e.kind == kind]
    if not cands:
        return None
    return min(cands, key=lambda e: abs(e.dist_ft - dist_ft))


def simulate(model: ModelData, start_ft: float, start_mode: StartMode, sched_steps: np.ndarray, n: int,
             horizon_s: int, seed: int, engine: Engine = "auto") -> Frames:
    """`n` buses simulated `horizon_s` seconds from `start_ft` in `start_mode`
    (a light or stop mode starts at the nearest one, its wait just begun)."""
    t0 = time.perf_counter()
    exact_ok = start_mode in ("moving", "hold")
    if engine == "exact" and not exact_ok:
        raise ValueError("the exact simulator starts moving or held at a stop; use the vectorised engine")
    use_exact = engine == "exact" or (engine == "auto" and exact_ok)
    sched = np.asarray(sched_steps, dtype=int)
    if use_exact:
        x, k, mode, kind = _simulate_exact(model, start_ft, start_mode, sched, n, horizon_s, seed)
    else:
        x, k, mode, kind = _simulate_vectorised(model, start_ft, start_mode, sched, n, horizon_s, seed)
    disp = _display_modes(mode, kind)
    reached, departed = _stop_passage(model, k, disp)
    return Frames(x, disp, reached, departed, "exact" if use_exact else "vectorised", time.perf_counter() - t0)


def _hold_stop(model: ModelData, start_ft: float, sched: np.ndarray) -> int:
    stop = nearest_element(model, "stop", start_ft)
    if stop is None:
        raise ValueError("the route has no stops")
    if sched[stop.index] < 1:
        raise ValueError("holding needs a scheduled departure after the start at that stop")
    return stop.index


def _simulate_exact(model: ModelData, start_ft: float, start_mode: StartMode, sched: np.ndarray, n: int,
                    horizon_s: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from aaata_gtfs.model.particle.simulate import simulate_path

    rng = np.random.default_rng([seed, 3])
    start: tuple[float, int | None] = (float(start_ft), None)
    if start_mode == "hold":
        start = (0.0, _hold_stop(model, start_ft, sched))
    shape = (horizon_s + 1, n)
    x, k = np.zeros(shape), np.zeros(shape, dtype=int)
    mode, kind = np.zeros(shape, dtype=int), np.zeros(shape, dtype=int)
    for i in range(n):
        p = simulate_path(model.layout, model.params, sched, rng, max_steps=horizon_s, linger=horizon_s + 1,
                          start=start)
        m = len(p.x)
        for arr, src in ((x, p.x), (k, p.k), (mode, p.mode), (kind, p.kind)):
            arr[:m, i] = src
            arr[m:, i] = src[-1]
    return x, k, mode, kind


def _initial_state(model: ModelData, start_ft: float, start_mode: StartMode, sched: np.ndarray, n: int,
                   rng: np.random.Generator) -> Any:
    import jax.numpy as jnp

    from aaata_gtfs.model.particle.model import State
    from aaata_gtfs.model.particle.simulate import AT, DWELL, DWELL_HOLD, HOLD, LIGHT, MOVE, NONE

    pos = model.layout.positions()
    prev = model.layout.previous_positions()
    x = np.full(n, float(np.clip(start_ft, 0, model.length_ft - 1e-6)))
    k = np.full(n, int(np.searchsorted(pos, x[0], side="right")))
    mode = np.full(n, MOVE)
    kind = np.full(n, NONE)
    entry = np.full(n, -1)
    p = model.params
    if start_mode == "light":
        light = nearest_element(model, "light", start_ft)
        if light is None:
            raise ValueError("the route has no lights")
        e = model.elements.index(light)
        q = np.exp(p.red_q_log_mean[light.index] + p.red_q_sigma * rng.standard_normal(n))
        x = np.maximum(pos[e] - q, prev[e])
        k[:], mode[:], kind[:], entry[:] = e + 1, AT, LIGHT, 0
    elif start_mode in ("dwell", "hold"):
        stop = nearest_element(model, "stop", start_ft)
        if stop is None:
            raise ValueError("the route has no stops")
        e = model.elements.index(stop)
        x[:], k[:], mode[:], entry[:] = pos[e], e + 1, AT, 0
        if start_mode == "hold":
            _hold_stop(model, start_ft, sched)
            kind[:] = HOLD
        else:
            holds = (rng.random(n) < p.p_hold[stop.index]) & (sched[stop.index] >= 0)
            kind[:] = np.where(holds, DWELL_HOLD, DWELL)

    # The persistent speed state (when the model has it) from its prior.
    u = jnp.asarray(p.speed_trip_tau * rng.standard_normal(n))[None] if p.speed_trip else None
    z = jnp.asarray(p.speed_ar_tau * rng.standard_normal(n))[None] if p.speed_ar else None
    return State(jnp.asarray(x[None], dtype=jnp.float64),
                 *(jnp.asarray(a[None], dtype=jnp.int32) for a in (k, mode, kind, entry)),
                 still=jnp.ones((1, n), dtype=bool), u=u, z=z)


def _simulate_vectorised(model: ModelData, start_ft: float, start_mode: StartMode, sched: np.ndarray, n: int,
                         horizon_s: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = _initial_state(model, start_ft, start_mode, sched, n, np.random.default_rng([seed, 4]))
    after = _propagate(_model(model), s, 0, sched, horizon_s, seed)

    def frames(name: str) -> np.ndarray:
        return np.concatenate([np.asarray(getattr(s, name))[:1], getattr(after, name)[:horizon_s, 0]])

    return frames("x"), frames("k"), frames("mode"), frames("kind")


# ------------------------------------------------------------------ the filter


def weighted_quantiles(x: np.ndarray, w: np.ndarray | None, qs: Sequence[float] = QUANTILES) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    if w is None:
        return np.quantile(xs, qs)
    cw = np.cumsum(w[order])
    cw /= cw[-1]
    idx = np.minimum(np.searchsorted(cw, qs), len(xs) - 1)
    return xs[idx]


def histograms(x: np.ndarray, length_ft: float, n_bins: int) -> np.ndarray:
    """`[T, n_bins]` shares of each row of `x` `[T, N]` in equal bins over `[0, length_ft]`."""
    idx = np.clip((x / max(length_ft, 1e-9) * n_bins).astype(int), 0, n_bins - 1)
    rows = np.repeat(np.arange(x.shape[0]), x.shape[1])
    counts = np.bincount(rows * n_bins + idx.ravel(), minlength=x.shape[0] * n_bins)
    return counts.reshape(x.shape[0], n_bins) / x.shape[1]


def histogram(x: np.ndarray, bins: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    h, _ = np.histogram(np.clip(x, bins[0], bins[-1]), bins=bins, weights=w)
    total = h.sum()
    return h / total if total > 0 else h


@dataclass(frozen=True)
class PingRecord:
    step: int
    y_ft: float
    #: Before the ping: the predictive particles (equally weighted), with display modes.
    prior_x: np.ndarray
    prior_mode: np.ndarray
    #: After resampling.
    post_x: np.ndarray
    post_mode: np.ndarray
    ess: float  # ESS / N (nan at the first ping)
    log_lik_inc: float  # log of the mean weight (nan at the first ping)


@dataclass(frozen=True)
class FilterRun:
    """A bootstrap filter's record over one trip, every second."""

    n: int
    n_steps: int
    bins: np.ndarray  # [n_bins + 1] distance bin edges (ft)
    density: np.ndarray  # [T + 1, n_bins] predictive (filtered at pings) position distribution
    quantiles: np.ndarray  # [T + 1, len(QUANTILES)]
    mode_frac: np.ndarray  # [T + 1, len(DISPLAY_MODES)]
    pings: list[PingRecord]
    log_lik: float
    seconds: float
    #: Posterior states at each ping (opaque), for forecasts.
    states: list[Any] = field(repr=False)


def _batch(trip: TripData) -> Any:
    from aaata_gtfs.model.particle.data import make_trip_batch
    from aaata_gtfs.model.particle.smc import make_filter_batch

    return make_filter_batch(make_trip_batch([trip.steps], [trip.dist_ft], [trip.sched_steps],
                                             _padded(int(trip.steps[-1]))))


def run_filter(model: ModelData, trip: TripData, n: int, seed: int, n_bins: int = 200) -> FilterRun:
    """The bootstrap filter over a trip (`smc.run_filter`), recording
    everything the replay shows: before each ping the predictive particles,
    after it the resampled ones (at the last ping, which the filter doesn't
    resample, a multinomial draw by weight)."""
    from aaata_gtfs.model.particle.smc import run_filter as smc_filter
    from aaata_gtfs.model.particle.smc import to_host

    t_start = time.perf_counter()
    n_steps = int(trip.steps[-1])
    res = _capped_filter(model, _batch(trip), n, _key(seed), keep_particles=True)
    parts, anc, lw = to_host(res.particles), np.asarray(res.ancestors)[:, 0], np.asarray(res.log_weights)[:, 0]
    x_all, mode_all, kind_all = parts.x[:, 0], parts.mode[:, 0], parts.kind[:, 0]
    rng = np.random.default_rng([seed, 6])
    bins = np.linspace(0.0, model.length_ft, n_bins + 1)
    density = np.zeros((n_steps + 1, n_bins), dtype=np.float32)
    quant = np.zeros((n_steps + 1, len(QUANTILES)), dtype=np.float32)
    mode_frac = np.zeros((n_steps + 1, len(DISPLAY_MODES)), dtype=np.float32)
    pings: list[PingRecord] = []
    states: list[Any] = []
    log_lik = 0.0
    ping_steps = set(trip.steps.tolist())
    for t in range(n_steps + 1):
        x = x_all[t].astype(float)
        disp = _display_modes(mode_all[t], kind_all[t])
        if t in ping_steps:
            prior_x, prior_mode = x, disp
            if t:
                lse = float(np.logaddexp.reduce(lw[t]))
                inc = lse - math.log(n)
                w = np.exp(lw[t] - lse)
                ess = float(1.0 / (w * w).sum() / n)
                log_lik += inc
                pick = anc[t] if t < n_steps else rng.choice(n, n, p=w / w.sum())
            else:
                inc = ess = float("nan")
                pick = anc[t]
            x, disp = x[pick], disp[pick]
            pings.append(PingRecord(t, float(trip.dist_ft[trip.steps == t][0]), prior_x.astype(np.float32), prior_mode,
                                    x.astype(np.float32), disp, ess, inc))
            states.append(tuple(None if getattr(parts, f) is None else np.asarray(getattr(parts, f)[t, 0])[pick]
                                for f in ("x", "k", "mode", "kind", "entry", "u", "z")))
        density[t] = histogram(x, bins)
        quant[t] = weighted_quantiles(x, None)
        mode_frac[t] = np.bincount(disp, minlength=len(DISPLAY_MODES))[: len(DISPLAY_MODES)] / n
    return FilterRun(n, n_steps, bins, density, quant, mode_frac, pings, log_lik, time.perf_counter() - t_start,
                     states)


@dataclass(frozen=True)
class Forecast:
    origin_step: int
    density: np.ndarray  # [H + 1, n_bins]
    quantiles: np.ndarray  # [H + 1, len(QUANTILES)]
    seconds: float


def forecast(model: ModelData, run: FilterRun, trip: TripData, ping_index: int, horizon_s: int,
             seed: int) -> Forecast:
    """Positions simulated forward (no observations) from the posterior at a ping."""
    import jax.numpy as jnp

    from aaata_gtfs.model.particle.model import State

    t0 = time.perf_counter()
    origin = run.pings[ping_index].step
    x, k, mode, kind, entry, u, z = run.states[ping_index]
    s = State(jnp.asarray(x[None]), *(jnp.asarray(a[None], dtype=jnp.int32) for a in (k, mode, kind, entry)),
              still=jnp.ones((1, len(x)), dtype=bool),
              u=None if u is None else jnp.asarray(u[None]), z=None if z is None else jnp.asarray(z[None]))
    after = _propagate(_model(model), s, origin, trip.sched_steps, horizon_s, seed)
    xs = np.concatenate([x[None], after.x[:horizon_s, 0]]).astype(float)
    density = np.stack([histogram(row, run.bins) for row in xs]).astype(np.float32)
    quant = np.stack([weighted_quantiles(row, None) for row in xs]).astype(np.float32)
    return Forecast(origin, density, quant, time.perf_counter() - t0)


def smoothed_paths(model: ModelData, trip: TripData, n: int, m: int, seed: int) -> tuple[np.ndarray, float]:
    """`[m, T + 1]` paths from the smoothing distribution: a bootstrap
    filter's traced-back path, then `m - 1` sweeps of the conditional particle
    filter with ancestor sampling (PGAS), each conditioned on the last."""
    import jax

    from aaata_gtfs.model.particle.smc import run_filter as smc_filter

    t0 = time.perf_counter()
    pm = _model(model)
    batch = _batch(trip)
    key = _key(seed)
    n_steps = int(trip.steps[-1])
    out = []
    ref = None
    for i in range(m):
        ref = _capped_filter(model, batch, n, jax.random.fold_in(key, i), reference=ref, keep_path=True).path
        out.append(np.asarray(pm.positions(ref))[: n_steps + 1, 0].astype(np.float32))
    return np.stack(out), time.perf_counter() - t0


def no_hold() -> int:
    """The model's marker for a stop without a scheduled departure."""
    from aaata_gtfs.model.chain import NO_HOLD

    return NO_HOLD
