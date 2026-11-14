"""Particle-model parameters shared through the street network (notebook plan P002).

The grid model's network fit (`model.network`, `model.network_params`,
`scripts/fit_network.py`) ties parameters across shapes: movement and queue
entry per network **parameter group** (`network.parameter_groups`: chains of
edges between stop, light and junction nodes, optionally cut at
`max_group_ft`), light parameters per **light node**, stop parameters per
**(stop node, route)**, and the rest global. This module does the same for
the particle model:

- Each shape keeps its own `ParticleLayout` along its own geometry, with its
  stops and lights at the distances of its path's stop and light nodes
  (exact, nothing dropped), and a plain segment **boundary** wherever its
  path moves to another parameter group between elements
  (`ParticleLayout.boundaries`; boundaries within `min_gap_ft` of an
  element, an end or the previous boundary are dropped, as `network_layouts`
  drops those within two cells). `SharedLayout` adds each speed segment's
  group row, each light's light row and each stop's (stop, route) row.
- The **shared parameters** are a `ParticleParams` whose arrays are indexed
  by those rows (`seg_*`: groups, lights: light nodes, stops: (stop node,
  route)); the scalars (σ, ε, queue exit `r`, τ, `s_Q`) are global, as in
  `network_params.NetworkParameters`. `gather` gives a shape its own
  `ParticleParams`.
- The M-step is closed form in sufficient statistics that are sums over
  trips, so sharing is: each shape's paths give its statistics (with its own
  tables: its `Q` clipping at its own previous element, its trips' schedules
  for holds), `scatter` adds them into the shared rows, and `stats.m_step`
  on the sum gives the shared parameters. Pseudo-counts (`stats.Prior`) are
  per shared row, so a row driven by several shapes gets them once.
- `network_saem`: PGAS-SAEM over several shapes, one filter pass per shape
  per iteration (each shape's layout is its own compiled program), the
  statistics summed before the M-step. With one shape and identity rows it is
  `saem.saem` exactly (shape 0 uses `saem`'s keys).

What the grid network fit keeps per shape that this doesn't: nothing; holds
are per (stop node, route) here as there (P002's soft holds), and a hold's
scheduled time is each trip's.
"""

import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields, replace

import jax
import numpy as np

from aaata_gtfs.model.network import Network, NetworkRows, parameter_groups
from aaata_gtfs.model.particle.data import ParticleTrip, TripBatch
from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout, merge_close_lights
from aaata_gtfs.model.particle.model import ParticleModel, State
from aaata_gtfs.model.particle.params import FTPS_PER_MPH, ParticleParams, uninformed_sized
from aaata_gtfs.model.particle.saem import FitOptions, IterationInfo, ParticleFamily, SaemConfig, gamma
from aaata_gtfs.model.particle.smc import CrossingCapExceeded, FilterResult, filter_batch, run_filter, to_host
from aaata_gtfs.model.particle.stats import Prior, SuffStats, m_step
from aaata_gtfs.model.particle.tables import NMAX

log = logging.getLogger(__name__)

#: Boundaries closer than this to an element, an end of the shape or the previous boundary are dropped (ft).
MIN_BOUNDARY_GAP_FT = 25.0

#: `SuffStats` fields by what they're indexed by.
_SEG_STATS = ("seg_decisions", "seg_entries", "seg_n", "seg_sum", "seg_sumsq", "step_cell_n", "step_cell_sum",
              "regime_visits", "regime_slow")
_LIGHT_STATS = ("light_arrivals", "light_reds", "light_waits", "light_sum", "light_sumsq", "q_sum", "q_sumsq",
                "w_sum", "w_sumsq", "qw_sum")
_STOP_STATS = ("stop_arrivals", "stop_early", "stop_dwells", "stop_holds", "stop_sum", "stop_sumsq",
               "stop_dwells_early", "stop_sum_early", "stop_sumsq_early")
_SEG_PARAMS = ("seg_mu", "seg_sigma", "seg_queue", "regime_p")
_LIGHT_PARAMS = ("p_red", "red_log_mean", "red_q_log_mean")
_STOP_PARAMS = ("p_stop", "dwell_mu", "dwell_sigma", "p_hold")
_EARLY_PARAMS = ("p_stop_early", "dwell_mu_early", "dwell_sigma_early")  # early-aware stops (empty when off)


@dataclass(frozen=True)
class SharedLayout:
    """A shape's particle layout on the network, with each part's shared row."""

    layout: ParticleLayout
    route_id: str
    segment_row: np.ndarray  # [n_segments] parameter group of each speed segment
    light_row: np.ndarray  # [n lights in the layout] light row
    stop_row: np.ndarray  # [n stops in the layout] (stop node, route) row

    @property
    def key(self) -> str:
        return self.layout.key


def _segment_groups(starts: np.ndarray, length: float, dist: np.ndarray, edge_groups: np.ndarray) -> np.ndarray:
    """Each speed segment's group: the one covering most of its length (a
    segment of no length takes the group at its start)."""
    ends = np.concatenate([starts[1:], [length]])
    cover: dict[tuple[int, int], float] = {}
    for i, g in enumerate(edge_groups):
        a, b = float(dist[i]), float(dist[i + 1])
        if b <= a:
            continue
        lo = max(int(np.searchsorted(starts, a, side="right")) - 1, 0)
        hi = int(np.searchsorted(starts, b, side="left"))
        for s in range(lo, min(hi, len(starts))):
            overlap = min(b, ends[s]) - max(a, starts[s])
            if overlap > 0:
                cover[(s, int(g))] = cover.get((s, int(g)), 0.0) + overlap
    out = np.zeros(len(starts), dtype=int)
    best = np.full(len(starts), -1.0)
    for (s, g), v in cover.items():
        if v > best[s]:
            best[s], out[s] = v, g
    at = np.clip(np.searchsorted(dist, starts, side="right") - 1, 0, len(edge_groups) - 1)
    return np.where(best < 0, edge_groups[at], out)


def particle_network_layouts(
    net: Network, keys: Iterable[str] | None = None, max_group_ft: float | None = None,
    min_gap_ft: float = MIN_BOUNDARY_GAP_FT, merge_lights_ft: float | None = None,
) -> tuple[NetworkRows, dict[str, SharedLayout]]:
    """Particle layouts for the network's shapes (these keys, else all) and
    the rows they share (the groups of `parameter_groups(net, max_group_ft)`,
    the light nodes and the (stop node, route) pairs of these shapes; as
    `network.network_layouts` for the grid model). With `merge_lights_ft`, a
    light within that distance after another light is folded into it
    (`layout.merge_close_lights`; its row stays, unused by that shape)."""
    groups, group_ft = parameter_groups(net, max_group_ft)
    paths = [net.paths[k] for k in (keys if keys is not None else net.paths)]
    light_nodes = sorted({p.nodes[i] for p in paths for i in p.lights})
    stop_keys = sorted({(p.nodes[s.index], p.route_id) for p in paths for s in p.stops})
    light_index = {n: i for i, n in enumerate(light_nodes)}
    stop_index = {k: i for i, k in enumerate(stop_keys)}

    out: dict[str, SharedLayout] = {}
    for path in paths:
        length = float(path.length_ft)
        stops = list(path.stops)
        if stops and stops[-1].index >= len(path.nodes) - 3:
            stops = stops[:-1]  # the last stop is the end, not an element
        tagged: list[tuple[ParticleElement, int]] = []  # (element, its row)
        for s in stops:
            e = ParticleElement("stop", float(path.dist_ft[s.index]), s.stop_id, s.stop_sequence)
            tagged.append((e, stop_index[(path.nodes[s.index], path.route_id)]))
        for i in path.lights:
            d = float(path.dist_ft[i])
            if d >= length:
                continue
            node = net.nodes[path.nodes[i]]
            tagged.append((ParticleElement("light", d, "+".join(map(str, node.light or ()))), light_index[node.id]))
        tagged.sort(key=lambda t: t[0].dist_ft)
        if merge_lights_ft is not None:
            tagged = [tagged[i] for i in merge_close_lights([e for e, _ in tagged], merge_lights_ft)]
        elements = tuple(e for e, _ in tagged)
        pos = np.array([e.dist_ft for e in elements], dtype=float)

        # Boundaries: where the path's group changes, away from elements, the ends and each other.
        edge_groups = np.array([groups[e] for e in path.edges], dtype=int)
        bounds: list[float] = []
        for i in np.flatnonzero(np.diff(edge_groups)) + 1:
            d = float(path.dist_ft[i])
            if d < min_gap_ft or d > length - min_gap_ft:
                continue
            if len(pos) and np.abs(pos - d).min() < min_gap_ft:
                continue
            if bounds and d - bounds[-1] < min_gap_ft:
                continue
            bounds.append(d)
        layout = ParticleLayout(path.key, length, elements, tuple(bounds))
        segment_row = _segment_groups(layout.segment_starts_ft(), length, np.asarray(path.dist_ft, dtype=float),
                                      edge_groups)
        light_row = np.array([r for e, r in tagged if e.kind == "light"], dtype=int)
        stop_row = np.array([r for e, r in tagged if e.kind == "stop"], dtype=int)
        out[path.key] = SharedLayout(layout, path.route_id, segment_row, light_row, stop_row)
    rows = NetworkRows(len(group_ft), group_ft, tuple(light_nodes), tuple(stop_keys))
    return rows, out


# ------------------------------------------------------------------ gather / scatter


def shared_sizes(rows: NetworkRows) -> tuple[int, int, int]:
    """(groups, light rows, stop rows)."""
    return rows.n_groups, len(rows.lights), len(rows.stops)


def uninformed_shared(rows: NetworkRows) -> ParticleParams:
    """`params.uninformed_params` on the shared rows."""
    return uninformed_sized(*shared_sizes(rows))


def gather(shared: ParticleParams, sl: SharedLayout) -> ParticleParams:
    """A shape's own parameters from the shared rows."""
    d = shared.as_dict()
    for name in _SEG_PARAMS:
        if name in d:
            d[name] = d[name][sl.segment_row]
    for name in _LIGHT_PARAMS:
        d[name] = d[name][sl.light_row]
    for name in _STOP_PARAMS:
        d[name] = d[name][sl.stop_row]
    for name in _EARLY_PARAMS:
        if len(d[name]):
            d[name] = d[name][sl.stop_row]
    return ParticleParams.from_dict(d)


def scatter(st: SuffStats, sl: SharedLayout, sizes: tuple[int, int, int]) -> SuffStats:
    """A shape's statistics added into zeroed shared rows (`sizes`: `shared_sizes`)."""
    n_groups, n_lights, n_stops = sizes
    out: dict[str, np.ndarray] = {}
    for f in fields(st):
        v = np.asarray(getattr(st, f.name), dtype=float)
        if f.name in _SEG_STATS:
            out[f.name] = np.zeros((n_groups, *v.shape[1:]))
            np.add.at(out[f.name], sl.segment_row, v)
        elif f.name in _LIGHT_STATS:
            out[f.name] = np.bincount(sl.light_row, v, minlength=n_lights)
        elif f.name in _STOP_STATS:
            out[f.name] = np.bincount(sl.stop_row, v, minlength=n_stops)
        else:
            out[f.name] = v.copy()
    return SuffStats(**out)


def add_stats(a: SuffStats, b: SuffStats) -> SuffStats:
    return SuffStats(**{f.name: np.asarray(getattr(a, f.name)) + np.asarray(getattr(b, f.name)) for f in fields(a)})


def shared_from_shapes(per_shape: Sequence[ParticleParams], layouts: Sequence[SharedLayout], rows: NetworkRows,
                       base: ParticleParams | None = None) -> ParticleParams:
    """Shared rows from per-shape parameters (e.g. per-shape fits, for a warm
    start): each row the mean of the shapes' values on it (weighted by segment
    length for groups), rows no shape has kept from `base` (default
    uninformed); scalars the shapes' mean."""
    base = uninformed_shared(rows) if base is None else base
    d = base.as_dict()
    sizes = shared_sizes(rows)
    for names, row_of, size in ((_SEG_PARAMS, lambda sl: sl.segment_row, sizes[0]),
                                (_LIGHT_PARAMS, lambda sl: sl.light_row, sizes[1]),
                                (_STOP_PARAMS, lambda sl: sl.stop_row, sizes[2])):
        for name in names:
            if name not in d:  # an optional part that's off
                continue
            num, den = np.zeros(size), np.zeros(size)
            for p, sl in zip(per_shape, layouts):
                w = sl.layout.segment_lengths_ft() + 1e-9 if names is _SEG_PARAMS else np.ones(len(row_of(sl)))
                np.add.at(num, row_of(sl), w * np.asarray(getattr(p, name), dtype=float))
                np.add.at(den, row_of(sl), w)
            d[name] = np.where(den > 0, num / np.maximum(den, 1e-300), d[name])
    for name in ("queue_exit", "red_tau", "red_q_sigma", "sigma_ft", "outlier", "held_still", "held_moved", "obs_nu",
                 "speed_trip_tau", "speed_ar_rho", "speed_ar_tau"):
        d[name] = np.asarray(np.mean([float(getattr(p, name)) for p in per_shape]))
    return ParticleParams.from_dict(d)


def observed_group_speeds(shapes: Sequence[tuple[SharedLayout, Sequence[ParticleTrip]]], n_groups: int,
                          min_speed_ftps: float = 0.0, min_moved_ft: float = 25.0, prior_s: float = 30.0
                          ) -> np.ndarray:
    """Each group's mean moving speed (ft/s) from the pings of every shape that
    drives it, as `model.data.observed_segment_speeds` (the grid fits'
    starting speeds, pooled per group by `fit_network.py`): between consecutive
    pings the bus moves at a constant speed (distances made non-decreasing),
    intervals moving less than `min_moved_ft` or slower than `min_speed_ftps`
    are left out, and each speed segment gets the distance and time spent on
    it, added into its group; each group is shrunk towards the overall speed
    by `prior_s` seconds' worth of it."""
    dist, time_s = np.zeros(n_groups), np.zeros(n_groups)
    for sl, trips in shapes:
        lay = sl.layout
        starts = lay.segment_starts_ft()
        ends = np.concatenate([starts[1:], [lay.length_ft]])
        for trip in trips:
            y = np.maximum.accumulate(np.clip(np.asarray(trip.dist_ft, dtype=float), 0.0, lay.length_ft))
            for t0, t1, y0, y1 in zip(trip.steps[:-1], trip.steps[1:], y[:-1], y[1:]):
                moved = y1 - y0
                if moved < min_moved_ft or moved < min_speed_ftps * (t1 - t0):
                    continue
                overlap = np.maximum(np.minimum(ends, y1) - np.maximum(starts, y0), 0.0)
                np.add.at(dist, sl.segment_row, overlap)
                np.add.at(time_s, sl.segment_row, overlap * (t1 - t0) / moved)
    overall = dist.sum() / time_s.sum() if time_s.sum() > 0 else 15 * FTPS_PER_MPH
    return (dist + prior_s * overall) / (time_s + prior_s)


def observed_start(base: ParticleParams, speeds_ftps: np.ndarray) -> ParticleParams:
    """`base` with each group's mean moving step set to its observed speed
    (`observed_group_speeds`, at least 1 mph; the log-normal's mean, at
    `base`'s step spread)."""
    v = np.maximum(np.asarray(speeds_ftps, dtype=float), FTPS_PER_MPH)
    sig = np.asarray(base.seg_sigma, dtype=float)
    return replace(base, seg_mu=np.log(v) - sig**2 / 2)


# ------------------------------------------------------------------ SAEM over several shapes


@dataclass(frozen=True)
class NetworkFamily:
    """The particle model on several shapes with shared parameters."""

    shapes: tuple[SharedLayout, ...]
    rows: NetworkRows
    prior: Prior = Prior()
    nmax: int = NMAX
    fixed_sigma_ft: float | None = None  # hold the observation noise σ here instead of fitting it
    obs_nu: float = 0.0  # Student-t errors with these degrees of freedom (fixed); 0: normal

    @property
    def sizes(self) -> tuple[int, int, int]:
        return shared_sizes(self.rows)

    def family(self, i: int) -> ParticleFamily:
        return ParticleFamily(self.shapes[i].layout, self.prior, self.nmax, self.fixed_sigma_ft, self.obs_nu)

    def params_for(self, shared: ParticleParams, i: int) -> ParticleParams:
        return gather(shared, self.shapes[i])

    def model(self, shared: ParticleParams, i: int, options: FitOptions = FitOptions()) -> ParticleModel:
        return self.family(i).model(self.params_for(shared, i), None, options)

    def statistics(self, shared: ParticleParams, i: int, model: ParticleModel, path: State, batch: TripBatch,
                   rng: np.random.Generator) -> SuffStats:
        """Shape `i`'s statistics, in the shared rows."""
        st = self.family(i).statistics(self.params_for(shared, i), model, path, batch, rng)
        return scatter(st, self.shapes[i], self.sizes)

    def m_step(self, stats: SuffStats) -> ParticleParams:
        return m_step(stats, self.prior, self.fixed_sigma_ft, obs_nu=self.obs_nu)


@dataclass(frozen=True)
class NetworkSaemResult:
    params: ParticleParams  # shared
    trace: list[ParticleParams]  # shared θ after each iteration
    info: list[IterationInfo]
    paths: list[State]  # each shape's last paths ([T + 1, B], numpy)
    stats: SuffStats  # the last averaged statistics (shared rows)
    shape_stats: list[SuffStats]  # each shape's last statistics, in its own indexing (diagnostics)
    step_caps: list[float]  # each shape's step cap at the end (`FitOptions.max_step_ft`, raised as needed)


def _shape_key(key: jax.Array, i: int) -> jax.Array:
    """Shape `i`'s key from an iteration's: shape 0 uses it as is (so one shape is `saem` exactly)."""
    return key if i == 0 else jax.random.fold_in(key, i)


def network_saem(
    family: NetworkFamily,
    init: ParticleParams,
    batches: Sequence[TripBatch],
    config: SaemConfig,
    seed: int,
    callback: Callable[[int, ParticleParams, IterationInfo], None] | None = None,
    options: FitOptions = FitOptions(),
) -> NetworkSaemResult:
    """PGAS-SAEM with shared parameters (`saem.saem`'s loop over shapes):
    each iteration runs every shape's conditional filter at its gathered θ,
    sums the shapes' statistics into the shared rows, averages and M-steps."""
    n_shapes = len(family.shapes)
    if len(batches) != n_shapes:
        raise ValueError(f"{len(batches)} batches for {n_shapes} shapes")
    key = jax.random.key(seed, impl=options.prng_impl)
    rng = np.random.default_rng([seed, 1])
    fbs = [filter_batch(b, options.shards) for b in batches]
    theta = init
    k0 = jax.random.fold_in(key, 0)
    caps = [options.max_step_ft] * n_shapes  # each shape's step cap, doubled when a step needs more passes

    def filtered(i: int, theta: ParticleParams, key: jax.Array, reference: State | None
                 ) -> tuple[ParticleModel, FilterResult]:
        """Shape `i`'s filter; on `CrossingCapExceeded`, again with twice the step cap (the cap only bounds
        the passes a step may take, so the result is the same draw of the same model)."""
        while True:
            opts = replace(options, max_step_ft=caps[i])
            model = family.model(theta, i, opts)
            try:
                return model, run_filter(model, fbs[i], config.n_particles, key, reference=reference,
                                         keep_path=True, skip_idle=options.skip_idle)
            except CrossingCapExceeded:
                caps[i] *= 2
                log.warning("%s: a step crossed more elements than the cap allows; step cap now %.0f ft",
                            family.shapes[i].key, caps[i])
                print(f"  {family.shapes[i].key}: step cap raised to {caps[i]:.0f} ft", flush=True)

    paths = [filtered(i, theta, _shape_key(k0, i), None)[1].path for i in range(n_shapes)]
    valid = [np.arange(b.n_steps + 1)[:, None] <= b.last[None] for b in batches]
    averaged: SuffStats | None = None
    shape_stats: list[SuffStats] = []
    trace: list[ParticleParams] = []
    info: list[IterationInfo] = []
    for k in range(1, config.n_iter + 1):
        t0 = time.perf_counter()
        kk = jax.random.fold_in(key, k)
        total: SuffStats | None = None
        moved_n = valid_n = 0.0
        ess: list[np.ndarray] = []
        filter_s = 0.0
        new_paths: list[State] = []
        shape_stats = []
        for i in range(n_shapes):
            tf = time.perf_counter()
            model, res = filtered(i, theta, _shape_key(kk, i), paths[i])
            new = to_host(res.path)
            filter_s += time.perf_counter() - tf
            moved = np.abs(np.asarray(new.x) - np.asarray(paths[i].x)) > 1e-9
            moved_n += float((moved & valid[i]).sum())
            valid_n += float(valid[i].sum())
            ess.append(np.asarray(res.ess, dtype=float).ravel())
            new = family.family(i).gibbs(family.params_for(theta, i), model, new, batches[i], rng)
            own = family.family(i).statistics(family.params_for(theta, i), model, new, batches[i], rng)
            shape_stats.append(own)
            st = scatter(own, family.shapes[i], family.sizes)
            total = st if total is None else add_stats(total, st)
            new_paths.append(new)
        assert total is not None
        g = gamma(k, config.burn_in, config.alpha)
        averaged = total if averaged is None else averaged.blend(total, g)
        theta = family.m_step(averaged)
        all_ess = np.concatenate(ess) if ess else np.zeros(0)
        it = IterationInfo(time.perf_counter() - t0, float(np.nanmean(all_ess)) if np.isfinite(all_ess).any()
                           else float("nan"), moved_n / max(valid_n, 1.0), g, filter_s)
        trace.append(theta)
        info.append(it)
        paths = new_paths
        if callback is not None:
            callback(k, theta, it)
    assert averaged is not None
    return NetworkSaemResult(theta, trace, info, [to_host(p) for p in paths], averaged, shape_stats, caps)
