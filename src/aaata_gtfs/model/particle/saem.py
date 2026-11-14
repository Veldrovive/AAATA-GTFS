"""Stochastic approximation EM with particle Gibbs with ancestor sampling (PGAS-SAEM).

Each iteration `k` draws one path per trip from the conditional particle
filter with ancestor sampling (the previous iteration's path as the
reference), redraws what the filter holds fixed per trip given it
(`Family.gibbs`: the per-trip speed factor), computes the complete-data sufficient statistics `s_k` (with
their Gibbs draws, numpy), averages them `S_k = (1 - γ_k) S_{k-1} + γ_k s_k`,
and sets `θ_k` to the closed-form M-step of `S_k`. `γ_k = 1` for a burn-in
(a stochastic EM), then `(k - burn_in)^-alpha`. The first reference comes
from a bootstrap filter.

Generic over a `Family`: how to build the filter's model at θ, the
statistics of a path and the M-step (the particle model: `ParticleFamily`;
the grid model's chain, for checks against the exact MLE:
`discrete.DiscreteFamily`). The model is a pytree whose parameters are
leaves, and its static shape (the layout, `nmax`, the crossing cap) doesn't
change with θ, so one compiled filter serves every iteration.

EM's fixed points depend on where it starts (tasks/particle-model.md: from
uninformed values a real fit settled at σ ≈ 70–100 ft, from a low-σ start at
30 ft, much better held out). So real fits run several `start_values` and keep
the one with the best validation likelihood (`scripts/particle_study.py
real --starts`).
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Generic, Protocol, Self, TypeVar

import jax
import numpy as np

from aaata_gtfs.model.particle.data import ParticleTrip, TripBatch
from aaata_gtfs.model.particle.layout import ParticleLayout
from aaata_gtfs.model.particle.model import MAX_STEP_FT, ParticleModel, RefAux, State
from aaata_gtfs.model.particle.params import FTPS_PER_MPH, ParticleParams
from aaata_gtfs.model.particle.smc import CrossingCapExceeded, SmcModel, filter_batch, run_filter, to_host
from aaata_gtfs.model.particle.stats import (
    Prior, SpeedPrior, SuffStats, draw_ar_speed, draw_trip_speed, m_step, path_statistics, with_ar_speed,
    with_trip_speed,
)
from aaata_gtfs.model.particle.tables import NMAX, ModelTables


class Blendable(Protocol):
    def blend(self, new: Self, gamma: float) -> Self: ...


P = TypeVar("P")
St = TypeVar("St", bound=Blendable)


class Family(Protocol[P, St]):
    def model(self, params: P, batch: TripBatch, options: "FitOptions") -> SmcModel[Any]: ...

    def gibbs(self, params: P, model: Any, path: Any, batch: TripBatch, rng: np.random.Generator) -> Any:
        """Latent values the conditional filter holds fixed per trip, redrawn
        from their exact conditionals given the new path (an extra Gibbs step;
        the path unchanged if there are none)."""
        ...

    def statistics(self, params: P, model: Any, path: Any, batch: TripBatch, rng: np.random.Generator) -> St: ...

    def m_step(self, stats: St) -> P: ...


@dataclass(frozen=True)
class FitOptions:
    """How the filters run."""

    shards: int = 1  # split the trips over this many devices (host CPU devices, or GPUs)
    prng_impl: str = "rbg"  # jax.random key implementation ("rbg" is ~2× cheaper than threefry on CPU)
    max_step_ft: float = MAX_STEP_FT  # sizes the crossing passes (`model.crossing_cap`)
    # On a GPU each `lax.cond` in the time loop reads its predicate back to the host: turn both off there.
    compact: bool = True  # run the rare stages of a step on gathered subsets of lanes
    skip_idle: bool = True  # skip the ping stage at steps where no trip pings

    @staticmethod
    def for_device(device: str, shards: int = 1, max_step_ft: float = MAX_STEP_FT) -> "FitOptions":
        """`device` "cpu" (with `shards` host devices) or "gpu" (one, the plain masked step)."""
        gpu = device == "gpu"
        return FitOptions(1 if gpu else max(shards, 1), max_step_ft=max_step_ft, compact=not gpu, skip_idle=not gpu)


@dataclass(frozen=True)
class ParticleFamily:
    layout: ParticleLayout
    prior: Prior = Prior()
    nmax: int = NMAX
    fixed_sigma_ft: float | None = None  # hold the observation noise σ here instead of fitting it
    obs_nu: float = 0.0  # Student-t errors with these degrees of freedom (fixed); 0: normal
    early_dwell: bool = False  # early-aware stops: fit early arrivals' P(dwell) and dwell law apart (E029)
    speed_prior: SpeedPrior | None = None  # hierarchical shrinkage of the step laws (E030 variant a)
    ar_gibbs: bool = True  # redraw the AR(1) deviation's path by FFBS between sweeps (`gibbs`)

    def model(self, params: ParticleParams, batch: TripBatch | None = None,
              options: FitOptions = FitOptions()) -> ParticleModel:
        return ParticleModel.build(self.layout, params, options.max_step_ft, compact=options.compact, nmax=self.nmax)

    def gibbs(self, params: ParticleParams, model: ParticleModel, path: State, batch: TripBatch,
              rng: np.random.Generator) -> State:
        """With the per-trip speed factor, each trip's `u` from its conditional given the path; with
        the AR(1) deviation and `ar_gibbs`, then each trip's `z` path from its conditional given the
        path and `u` (forward filtering, backward sampling)."""
        if not (params.speed_trip or (params.speed_ar and self.ar_gibbs)):
            return path
        tb = ModelTables.build(self.layout, params, self.nmax)
        if params.speed_trip:
            path = with_trip_speed(path, draw_trip_speed(tb, path, batch, rng))
        if params.speed_ar and self.ar_gibbs:
            path = with_ar_speed(path, draw_ar_speed(tb, path, batch, rng))
        return path

    def statistics(self, params: ParticleParams, model: ParticleModel, path: State, batch: TripBatch,
                   rng: np.random.Generator) -> SuffStats:
        aux = to_host(_reference_aux(model, path, jax.numpy.asarray(batch.last.astype(np.int32))))
        return path_statistics(ModelTables.build(self.layout, params, self.nmax), path, batch, aux.departure,
                               aux.censored, rng)

    def m_step(self, stats: SuffStats) -> ParticleParams:
        return m_step(stats, self.prior, self.fixed_sigma_ft, obs_nu=self.obs_nu, early_dwell=self.early_dwell,
                      speed_prior=self.speed_prior)


@jax.jit
def _reference_aux(model: ParticleModel, path: Any, last: jax.Array) -> RefAux:
    return model.reference_aux(path, last)


@dataclass(frozen=True)
class SaemConfig:
    n_particles: int = 100
    n_iter: int = 200
    burn_in: int = 100
    alpha: float = 0.7


def gamma(k: int, burn_in: int, alpha: float) -> float:
    """The step size at iteration k (from 1)."""
    return 1.0 if k <= burn_in else float((k - burn_in) ** -alpha)


@dataclass(frozen=True)
class IterationInfo:
    seconds: float
    ess: float  # mean ESS / N over the scored pings
    changed: float  # share of the paths' seconds whose position changed
    gamma: float
    filter_seconds: float  # of `seconds`, the conditional filter (the rest: statistics and M-step)


@dataclass(frozen=True)
class SaemResult(Generic[P, St]):
    params: P
    trace: list[P]  # θ after each iteration
    info: list[IterationInfo]
    path: Any  # the last paths drawn ([T + 1, B], numpy)
    stats: St  # the last averaged statistics


def saem(
    family: Family[P, St],
    init: P,
    batch: TripBatch,
    config: SaemConfig,
    seed: int,
    callback: Callable[[int, P, IterationInfo], None] | None = None,
    options: FitOptions = FitOptions(),
) -> SaemResult[P, St]:
    """PGAS-SAEM from `init`. `seed` gives the filters' JAX key and the
    statistics' numpy generator. `options.shards` splits the trips over
    devices (the particle model only: the discrete chain holds per-trip arrays)."""
    key = jax.random.key(seed, impl=options.prng_impl)
    rng = np.random.default_rng([seed, 1])
    fb = filter_batch(batch, options.shards)
    theta = init
    cap = [options.max_step_ft]  # the step cap, doubled whenever a step needs more crossing passes

    def filtered(theta: P, k: jax.Array, reference: Any) -> tuple[Any, Any]:
        """The model and its filter's result; on `CrossingCapExceeded`, again with twice the step cap
        (the cap only bounds the passes a step may take: the model is the same)."""
        while True:
            model = family.model(theta, batch, replace(options, max_step_ft=cap[0]))
            try:
                return model, run_filter(model, fb, config.n_particles, k, reference=reference, keep_path=True,
                                         skip_idle=options.skip_idle)
            except CrossingCapExceeded:
                cap[0] *= 2
                print(f"  step cap raised to {cap[0]:.0f} ft", flush=True)

    model, first = filtered(theta, jax.random.fold_in(key, 0), None)
    path = first.path
    valid = np.arange(batch.n_steps + 1)[:, None] <= batch.last[None]
    averaged: St | None = None
    trace: list[P] = []
    info: list[IterationInfo] = []
    for k in range(1, config.n_iter + 1):
        t0 = time.perf_counter()
        model, res = filtered(theta, jax.random.fold_in(key, k), path)
        new = to_host(res.path)
        t1 = time.perf_counter()
        moved = np.abs(np.asarray(model.positions(new)) - np.asarray(model.positions(path))) > 1e-9
        changed = float((moved & valid).sum()) / float(valid.sum())
        new = family.gibbs(theta, model, new, batch, rng)
        stats = family.statistics(theta, model, new, batch, rng)
        g = gamma(k, config.burn_in, config.alpha)
        averaged = stats if averaged is None else averaged.blend(stats, g)
        theta = family.m_step(averaged)
        it = IterationInfo(time.perf_counter() - t0, float(np.nanmean(res.ess)), changed, g, t1 - t0)
        trace.append(theta)
        info.append(it)
        path = new
        if callback is not None:
            callback(k, theta, it)
    assert averaged is not None
    return SaemResult(theta, trace, info, to_host(path), averaged)


#: Initial σ (ft) of the starts, in turn.
START_SIGMAS_FT = (15.0, 30.0, 60.0, 120.0)


def start_values(base: ParticleParams, k: int, seed: int, sigmas_ft: tuple[float, ...] = START_SIGMAS_FT
                 ) -> list[tuple[ParticleParams, dict[str, float]]]:
    """`k` starting values for a real fit, each with what's set in it. Start
    `i` has initial σ `sigmas_ft[i % len(sigmas_ft)]` (by default
    `START_SIGMAS_FT`); odd starts also begin with long, rare queued stops
    (r = 0.1, a = 0.02 on every segment; `base` otherwise, by default the
    uninformed r = 0.5, a = 0.1); from start `len(sigmas_ft)` on (the fifth by
    default), each segment's median moving speed is also multiplied by a
    factor log-normal(0, 0.2) (seeded by `seed` and `i`). The rest is `base`.
    Works for any `ParticleParams`, a shape's or a network's shared rows."""
    out = []
    for i in range(k):
        p = replace(base, sigma_ft=sigmas_ft[i % len(sigmas_ft)])
        what = {"start": float(i), "sigma_ft": p.sigma_ft}
        if i % 2 == 1:
            p = replace(p, queue_exit=0.1, seg_queue=np.full_like(base.seg_queue, 0.02))
        if i >= len(sigmas_ft):
            factor = np.random.default_rng([seed, i]).lognormal(0.0, 0.2, len(p.seg_mu))
            p = replace(p, seg_mu=p.seg_mu + np.log(factor))
            what["speed_factor_sd_log"] = 0.2
        what.update(queue_exit=p.queue_exit, queue_entry=float(np.median(p.seg_queue)))
        out.append((p, what))
    return out


def observed_speeds_ftps(layout: ParticleLayout, trips: list[ParticleTrip], min_speed_mph: float = 8.0,
                         prior_s: float = 30.0) -> np.ndarray:
    """Each segment's mean speed while moving (ft/s) from the pings, for
    starting values, as the grid model's `data.observed_segment_speeds`:
    between consecutive pings the bus moves at a constant speed (distances
    made non-decreasing first); intervals slower than `min_speed_mph` (waits,
    queues) are left out; each segment gets the distance and time spent on it,
    shrunk towards the route's speed by `prior_s` seconds' worth of it."""
    edges = np.concatenate([[0.0], np.cumsum(layout.segment_lengths_ft())])
    dist, time_s = np.zeros(layout.n_segments), np.zeros(layout.n_segments)
    for trip in trips:
        y = np.maximum.accumulate(np.clip(trip.dist_ft, 0.0, layout.length_ft))
        for t0, t1, y0, y1 in zip(trip.steps[:-1], trip.steps[1:], y[:-1], y[1:]):
            moved = y1 - y0
            if moved <= 0 or moved < min_speed_mph * FTPS_PER_MPH * (t1 - t0):
                continue
            overlap = np.clip(np.minimum(edges[1:], y1) - np.maximum(edges[:-1], y0), 0.0, None)
            dist += overlap
            time_s += overlap * (t1 - t0) / moved
    route = dist.sum() / time_s.sum() if time_s.sum() > 0 else 15 * FTPS_PER_MPH
    return (dist + prior_s * route) / (time_s + prior_s)


def observed_speed_start(base: ParticleParams, layout: ParticleLayout, trips: list[ParticleTrip],
                         min_speed_mph: float = 8.0) -> ParticleParams:
    """`base` with each segment's mean moving step set to its observed speed
    (`observed_speeds_ftps`), keeping `base`'s step spread."""
    v = observed_speeds_ftps(layout, trips, min_speed_mph)
    return replace(base, seg_mu=np.log(v) - base.seg_sigma**2 / 2)
