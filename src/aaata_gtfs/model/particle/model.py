"""The particle model for the filters (`smc.SmcModel`), in JAX.

Propagates the chain of `simulate.py` with every wait's length integrated
out: a bus at an element departs with the hazard `P(d = t | d >= t)` of its
episode (from the kind, entry step and the scheduled departure; the tables
are `tables.ModelTables`'). A particle's state is `State`: `x`, `k`, `mode`,
`kind`, `entry` (as in `simulate.py`), so it's Markov, and the filters never
carry the (future) length of a wait. Everything is written for **one
particle** and vectorised with `vmap` over particles and trips.

**Where a bus waits for a red** is revealed lazily, as a stopping hazard over
the approach to the light (the simulator draws red and `Q` explicitly).
Approaching light `i` from the start of its segment `x_p` (the previous
element), let `F(y) = P(x_i - Q <= y) = P(Q >= x_i - y)` (with the clipped
mass, `F(x_p)`, an atom at `x_p`); the bus survives to `y` without stopping
with probability `S(y) = 1 - p_red F(y)`. A step from `x` towards `x'` stops
with probability `(S(x) - S(min(x', x_i))) / S(x)`, at a point drawn from
`F` restricted to that stretch (`_light_point`); at the segment's start
(`x == x_p`, nothing decided yet) `S(x) = 1` and the atom is included. A bus
that has waited is *red served* (`simulate.served`: `k - 1` is a light and
`x < x_{k-1}`), so nothing in the state but `x`, `k` changes. This hazard is
`_red_cdf` / `_light_point` / `_log_approach_survival` (and `_served` /
`_segment`) and the light branch of `_cross`; a change to how a bus stops for
a red is local to those.

**Ancestor sampling.** The path is semi-Markov in the waits: the weight
`p(x_ref_{t+1:T} | x^i_{0:t})` depends on particle `i`'s history only through
its state at `t` and, if it's waiting, when its episode began. The cases,
for the reference's state at `t + 1`:

- *still waiting at element e (entered before t + 1)*: only particles
  waiting at `e`, at the same point (a red's stop point), are compatible,
  with weight `P(d = d_ref | d >= t; kind_i, entry_i)` (or
  `P(d >= T | d >= t)` if the reference is still there at the trip's last
  step `T`), whatever their entry step: the ratio of wait densities and
  survival functions;
- *moved to x'*, *queued at x*, *reached element f* (and starts an episode
  there), or *at the end*: particles moving or queued at `t`, or waiting and
  departing at `t` (weight `P(d = t | d >= t)`), then the one-step
  probability: queue entry / exit, the log-normal density of `x' - x` (or
  its survival function to reach `f`, a red's stop point, or the end), times
  passing every element in between and the lights' stopping hazards on the
  way: a light passed contributes `1 - p_red`, a reference that ends the step
  on an approach `S(x')`, and a particle part-way along a light's approach
  has survived to `x`, so everything is divided by `S(x)` (1 elsewhere). The
  episode's kind and length at `f`, the density of a red's stop point and
  `S(x')` are the reference's and common to all compatible particles, so
  they drop out; `1 / S(x)` doesn't.

**Optional parts of the speed law** (`ParticleParams.tod_offset`,
`regime_p`; static flags `use_tod`, `regimes`): the mean log step of a step
to time `t` adds the time-of-day offset of `t`'s clock time (the trip's time
code is the last column of the trip data, `sched_elements`) and
`regime_shift` if the particle's regime (`State.regime`) is slow. A regime is
drawn at `initial` for the speed segment the particle is on, and at the end
of a step that ends on another speed segment than it started on; at the
trip's end it is set to 0 (it no longer matters). For ancestor weights the regime is part of the state: a
reference whose step stays on the particle's speed segment (waiting, queued,
moving or stopping for a red within it) must have the particle's regime; one
that ends on another segment has a fresh draw, `P(c_ref)` of its segment,
which differs between particles on different segments and so is kept; the
step density uses the particle's regime.
**Persistent speed** (`ParticleParams.speed_trip` / `speed_ar`, off by
default; `simulate.py` defines them). The state gains `u` (the trip's log
speed factor, constant along a path) and / or `z` (the AR(1) deviation, which
the step updates first, every second, before the move uses it). Ancestor
weights then also carry the transition of the speed state:

- `z`: the AR(1) density `N(z_ref,t+1; rho z_i, (1 - rho²) tau²)` for every
  compatible particle (whatever the mode), and the move's log-normal uses
  `mu_s + u_i + z_ref,t+1` (the reference's new deviation, as the step does);
- `u` is static, so only particles with the reference's `u` are compatible.
  In the conditional filter every lane of a trip carries the trip's current
  `u` (`condition_initial`), which is updated by an exact Gibbs step given
  the path between sweeps (`stats.draw_trip_speed`), not by the filter: a
  continuous static value in the particle state would leave no particle but
  the reference's line compatible. The bootstrap filter (likelihood,
  forecasts) draws `u` per particle from its prior.

The reference keeps its kinds at its own episode entries; an episode in
progress at `t + 1` takes its kind and entry step from the chosen ancestor
(`continue_reference`).

Static shapes:

- Element arrays have one extra **sentinel** element at the end (position
  +inf, a stop that's never reached), so "the next element" always exists
  and the walk needs no bounds checks.
- **Crossings**: a step walks through the elements it reaches in a fixed
  number of masked passes, `n_cross` (from `crossing_cap`: the most elements
  within `max_step_ft` of any element, plus one for the trailing light
  approach). A lane that still has an element to deal with after the last
  pass is flagged (`step` returns the flags; the filter counts them and
  raises `CrossingCapExceeded`), so the cap is never exceeded silently.
- **Compaction (CPU).** Masking makes every lane pay for every stage, so the
  rare stages (a red's stop point found in the first pass, and passes
  2 … `n_cross` for lanes that passed an element) run on a gathered subset of
  `ceil(compact_frac · lanes)` lanes when they fit, else on all of them (a
  `lax.cond` on a scalar: the same result either way). `compact=False` gives
  the plain masked step (for a GPU, where each `lax.cond` reads its predicate
  back to the host).
- Each step draws one block of uniforms per lane: departure, queue, and two
  per crossing pass (plus one normal for the step length).

**Observations** (`log_obs`): the normal (or Student-t, `obs_nu > 0`) error
mixed with the uniform outlier. With **held fixes** (`ParticleParams.held`),
a ping that repeats the trip's previous one exactly (`FilterBatch.repeat`)
weighs `held_still` if the particle hasn't moved since the previous ping
(`State.still`, reset by `after_ping`), `held_moved` if it has, and a fresh
ping weighs `1 -` that times the density. This is the only part of the
observation model that depends on more than the current position, so it is
the only one in the ancestor weights: the reference's next ping after `t`
(`RefAux.next_x`, `next_obs`) weighs particle `i` by whether the reference is
then still where `i` was at the ping `t` (positions never decrease, so "not
moved since" is "the same position").
**Optional parts** (`ParticleParams`; static flags `n_acc` and `early`, so
the plain model compiles to the same program):

- *Acceleration from standstill* (`n_acc = K > 0`): a `MOVE` particle's
  `entry` is the step it started moving in after its last standstill while
  its next step is within the first `K` (else -1; `simulate.py`). A step's
  law is `log D ~ Normal(mu_s + acc[a], sig_s)` with `a = t - entry < K`
  (departing an episode or resuming from the queue in step `t`: `a = 0`).
  Ancestor weights use the particle's step law, and a reference that ends
  the step moving is compatible only with particles that reach the same
  `entry` (deterministic given the particle's state and `t`).
- *Early-aware stops* (`early`): at a stop reached before its scheduled
  departure, P(dwell) and the dwell's tables are the early ones, both in a
  crossing pass and in `_log_departure` (an episode is early when its entry
  step is before the scheduled departure), and in ancestor weights' pass
  probabilities.

Build one with `ParticleModel.build(layout, params)`. The parameters are
leaves of the pytree, so a new θ doesn't recompile; the layout's size,
`nmax` and `n_cross` are static.
"""

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import betainc, gammaln, log_ndtr, ndtr, ndtri

from aaata_gtfs.model.particle.layout import ParticleLayout
from aaata_gtfs.model.particle.params import DAY_S, TOD_EDGES_H, ParticleParams
from aaata_gtfs.model.particle.simulate import AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, MOVE, NONE, QUEUE, START
from aaata_gtfs.model.particle.smc import FilterBatch, pytree, set_lane0, tree_map
from aaata_gtfs.model.particle.tables import INITIAL_HOLD_FT, LOG_FLOOR, NMAX, ModelTables, clip_log

LOG_2PI = math.log(2 * math.pi)
I32 = jnp.int32

#: Default longest one-second step used to size the crossing passes (ft; ~200 mph).
MAX_STEP_FT = 300.0

#: Default share of lanes the compacted stages (red stop points, crossing passes after the first) handle.
COMPACT_FRAC = 1 / 8

#: `ParticleModel`'s static fields (for `pytree` on subclasses).
MODEL_META = ("n_el", "nmax", "n_cross", "compact", "compact_frac", "regimes", "use_tod")


@pytree()
@dataclass(frozen=True)
class State:
    """A particle's state (as `simulate.py` encodes it)."""

    x: Array  # float64, ft
    k: Array  # elements dealt with
    mode: Array  # MOVE, QUEUE, AT, DONE
    kind: Array  # episode kind while AT, else NONE
    entry: Array  # the step the episode began (AT), else -1
    regime: Array | None = None  # 0 free, 1 slow (only with regimes; None otherwise)
    still: Array | None = None  # bool: not moved since the trip's previous ping (held fixes only; else None)
    u: Array | None = None  # the trip's log speed factor (with `speed_trip`), float64
    z: Array | None = None  # the AR(1) log speed deviation (with `speed_ar`), float64


#: The kinds of a reference's next ping (`RefAux.next_obs`).
NO_PING, FRESH, REPEAT = 0, 1, 2


@pytree()
@dataclass(frozen=True)
class RefAux:
    departure: Array  # [T + 1, B] the last step of the episode in progress (AT), else -1
    censored: Array  # [T + 1, B] that episode lasts to the trip's last step
    next_x: Array | None = None  # [T + 1, B] the reference's position at its first ping at or after t (held fixes)
    next_obs: Array | None = None  # [T + 1, B] that ping: NO_PING (none up to the trip's last step), FRESH or REPEAT


@pytree()
@dataclass(frozen=True)
class Walk:
    """Where one lane's walk through the elements has got to within a step."""

    km: Array  # the next element to deal with
    xc: Array  # where the walk is (the last element passed, or the start)
    walking: Array
    stopped: Array  # it stopped at an element (or a red's stop point) in this step
    x_stop: Array
    k_stop: Array
    kind_stop: Array


@pytree()
@dataclass(frozen=True)
class RedStop:
    """What `_light_point` needs to place a red's stop point found by a crossing pass."""

    e: Array
    x: Array
    pre: Array
    hi: Array
    f_s: Array


def crossing_cap(positions: np.ndarray, max_step_ft: float = MAX_STEP_FT) -> int:
    """Crossing passes a step needs: the most elements a step of up to
    `max_step_ft` can reach from any element (inclusive), plus one for the
    approach to the next light. At least 1."""
    pos = np.sort(np.asarray(positions, dtype=float))
    if not len(pos):
        return 1
    reach = np.searchsorted(pos, pos + max_step_ft, side="right") - np.arange(len(pos))
    return int(reach.max()) + 1


def ndtr_diff(za: Array, zb: Array) -> Array:
    """Φ(zb) - Φ(za) for za <= zb, accurate in both tails."""
    upper = ndtr(-za) - ndtr(-zb)
    lower = ndtr(zb) - ndtr(za)
    return jnp.maximum(jnp.where(za > 0, upper, lower), 0.0)


def t_logpdf(z: Array, nu: Array) -> Array:
    """log density of the standard Student-t with `nu` degrees of freedom."""
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * jnp.log(nu * math.pi)
            - (nu + 1) / 2 * jnp.log1p(z * z / nu))


def t_tail(z: Array, nu: Array) -> Array:
    """P(T >= |z|) = P(T <= -|z|), without cancellation."""
    return 0.5 * betainc(nu / 2, 0.5, nu / (nu + z * z))


def t_cdf(z: Array, nu: Array) -> Array:
    """CDF of the standard Student-t."""
    tail = t_tail(z, nu)
    return jnp.where(z < 0, tail, 1 - tail)


def t_cdf_diff(za: Array, zb: Array, nu: Array) -> Array:
    """F(zb) - F(za) for za <= zb, accurate in both tails."""
    ta, tb = t_tail(za, nu), t_tail(zb, nu)
    upper = ta - tb  # both >= 0: P(T >= za) - P(T >= zb)
    lower = tb - ta  # both <= 0: P(T <= zb) - P(T <= za)
    mid = 1 - ta - tb
    return jnp.maximum(jnp.where(za >= 0, upper, jnp.where(zb <= 0, lower, mid)), 0.0)


def t_inv_tail(q: Array, nu: Array, iters: int = 80) -> Array:
    """The `z >= 0` with `P(T >= z) = q` (q in (0, 1/2]), by bisection on `w = nu / (nu + z²)`."""
    target = 2 * q

    def body(_: int, lohi: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = lohi
        mid = 0.5 * (lo + hi)
        below = betainc(nu / 2, 0.5, mid) < target
        return jnp.where(below, mid, lo), jnp.where(below, hi, mid)

    lo, hi = jax.lax.fori_loop(0, iters, body, (jnp.zeros_like(q), jnp.ones_like(q)))
    w = jnp.maximum(0.5 * (lo + hi), 1e-300)
    return jnp.sqrt(nu * (1 - w) / w)


def trunc_t(u: Array, mean: Array, scale: Array, nu: Array, lo: Array, hi: Array) -> Array:
    """`mean + scale T`, T Student-t truncated to `[lo, hi]`, from a uniform `u` (inverse CDF by tails)."""
    a, b = (lo - mean) / scale, (hi - mean) / scale
    flip = a > 0  # work where the interval reaches the lower half, so tail probabilities stay accurate
    a2, b2 = jnp.where(flip, -b, a), jnp.where(flip, -a, b)
    pa, pb = t_cdf(a2, nu), t_cdf(b2, nu)
    p = jnp.clip(pa + u * (pb - pa), LOG_FLOOR, 1 - 1e-16)
    z = jnp.where(p < 0.5, -t_inv_tail(jnp.minimum(p, 0.5), nu), t_inv_tail(jnp.minimum(1 - p, 0.5), nu))
    z = jnp.minimum(jnp.maximum(z, a2), b2)
    return mean + scale * jnp.where(flip, -z, z)


def lognormal_logpdf(d: Array, mu: Array, sigma: Array) -> Array:
    ld = jnp.log(d)
    z = (ld - mu) / sigma
    return -ld - jnp.log(sigma) - 0.5 * LOG_2PI - 0.5 * z * z


def lognormal_logsf(c: Array, mu: Array, sigma: Array) -> Array:
    """log P(D >= c) (0 for c <= 0)."""
    return log_ndtr(-(jnp.log(jnp.maximum(c, 0.0)) - mu) / sigma)


def truncnorm(u: Array, mean: Array, sd: Array, lo: Array, hi: Array) -> Array:
    """Normal(mean, sd) truncated to [lo, hi] from a uniform `u`, as `tables.truncnorm`."""
    a, b = (lo - mean) / sd, (hi - mean) / sd
    flip = a > 0
    a2, b2 = jnp.where(flip, -b, a), jnp.where(flip, -a, b)
    pa, pb = ndtr(a2), ndtr(b2)
    z = ndtri(jnp.clip(pa + u * (pb - pa), LOG_FLOOR, 1 - 1e-16))
    z = jnp.minimum(jnp.maximum(z, a2), b2)
    return mean + sd * jnp.where(flip, -z, z)


#: `ParticleModel`'s static (compile-time) fields (subclasses register with `@pytree(*MODEL_META)`).
MODEL_META = ("n_el", "nmax", "n_cross", "compact", "compact_frac", "held", "student", "n_acc", "early", "regimes",
              "use_tod", "speed_trip", "speed_ar")
STATIC_FIELDS = MODEL_META


@pytree(*MODEL_META)
@dataclass(frozen=True)
class ParticleModel:
    """The particle model at one parameter value, on one layout (arrays padded with the sentinel)."""

    pos: Array  # [E + 1] element positions (sentinel +inf)
    is_light: Array  # [E + 1]
    stop_el: Array  # [n_stops] element of each stop
    prev_pos: Array  # [E + 1] where element segment k starts
    bounds: Array  # [n boundaries] speed-law changes between elements (`ParticleLayout.boundaries`)
    light_prev: Array  # [E + 1] element k - 1 is a light
    p_red_e: Array  # [E + 1]
    p_stop_e: Array
    p_hold_e: Array
    log1m_red_e: Array
    log1m_stop_e: Array
    log1m_hold_e: Array
    q_mu_e: Array  # [E + 1] log Q mean per light
    mu: Array  # [n_segments] speed segments
    sig: Array
    a: Array
    log_a: Array
    log1m_a: Array
    log_pmf: Array  # [E + 1, nmax + 1]
    log_sge: Array  # [E + 1, nmax + 2]
    log_cdf: Array  # [E + 1, nmax + 1]
    f_start_e: Array  # [E + 1] F(the approach's start) per light: the clipped queue's atom
    q_sig: Array  # scalars from here
    r: Array
    log_r: Array
    log1m_r: Array
    sigma: Array
    eps: Array
    length: Array
    initial_hold_ft: Array
    log_hs: Array  # held fixes: log P(repeat | still), log P(fresh | still), and the same when moved
    log1m_hs: Array
    log_hm: Array
    log1m_hm: Array
    nu: Array  # Student-t degrees of freedom (unused unless `student`)
    acc: Array  # [max(K, 1)] log speed factor of the a-th step after a standstill (acceleration)
    p_stop_early_e: Array  # [E + 1] early-aware stops (the late ones' when off)
    log1m_stop_early_e: Array
    log_pmf_early: Array  # [E + 1, nmax + 1] (when off: the same arrays as log_pmf …)
    log_sge_early: Array
    log_cdf_early: Array
    tod_off: Array  # [N_TOD] time-of-day offsets of the mean log step ([1] zero when off)
    tod_edges: Array  # [bins - 1] their clock-time edges (s)
    reg_p: Array  # [n_segments] P(slow regime) per visit (zeros when off)
    reg_lp: Array  # log P(slow)
    reg_lq: Array  # log P(free)
    reg_shift: Array  # scalar: the slow regime's shift of the mean log step
    n_el: int
    nmax: int
    n_cross: int
    compact: bool = True
    compact_frac: float = COMPACT_FRAC
    held: bool = False  # the held-fix observation model
    student: bool = False  # Student-t errors
    n_acc: int = 0  # K: acceleration from standstill over K steps (0: off)
    early: bool = False  # early-aware stops
    regimes: bool = False
    use_tod: bool = False
    speed_trip: bool = False  # the state carries the per-trip log speed factor u
    speed_ar: bool = False  # the state carries the AR(1) log speed deviation z
    trip_tau: Array | float = 0.0  # sd of u
    ar_rho: Array | float = 0.0  # per-second autocorrelation of z
    ar_tau: Array | float = 0.0  # stationary sd of z
    ar_sd: Array | float = 0.0  # its innovation sd, tau sqrt(1 - rho²)

    @staticmethod
    def build(layout: ParticleLayout, params: ParticleParams, max_step_ft: float = MAX_STEP_FT,
              n_cross: int | None = None, compact: bool = True, compact_frac: float = COMPACT_FRAC,
              nmax: int = NMAX, initial_hold_ft: float = INITIAL_HOLD_FT) -> "ParticleModel":
        """The model at `params`. `n_cross` defaults to `crossing_cap(positions,
        max_step_ft)`. `compact`: run the rare stages on gathered subsets of
        lanes (faster on CPU; see `_subset`)."""
        return ParticleModel.from_tables(ModelTables.build(layout, params, nmax, initial_hold_ft), max_step_ft,
                                         n_cross, compact, compact_frac)

    @staticmethod
    def from_tables(tb: ModelTables, max_step_ft: float = MAX_STEP_FT, n_cross: int | None = None,
                    compact: bool = True, compact_frac: float = COMPACT_FRAC) -> "ParticleModel":
        p = tb.params

        def a(v: np.ndarray, pad: float | bool | None = None) -> Array:
            v = np.asarray(v)
            if pad is not None:
                v = np.concatenate([v, np.full((1, *v.shape[1:]), pad, dtype=v.dtype)])
            return jnp.asarray(v)

        def s(v: float) -> Array:
            return jnp.asarray(v, dtype=jnp.float64)

        p_red, p_stop, p_hold = tb.p_red_e, tb.p_stop_e, tb.p_hold_e
        seg_queue = np.asarray(p.seg_queue, dtype=float)
        r = float(p.queue_exit)
        log_floor = math.log(LOG_FLOOR)
        log_pmf, log_sge = a(clip_log(tb.pmf), log_floor), a(clip_log(tb.sge), log_floor)
        log_cdf = a(clip_log(np.cumsum(tb.pmf, 1)), log_floor)
        early = bool(p.early_dwell)
        if early:
            e_pmf, e_sge = a(clip_log(tb.pmf_early), log_floor), a(clip_log(tb.sge_early), log_floor)
            e_cdf = a(clip_log(np.cumsum(tb.pmf_early, 1)), log_floor)
        else:
            e_pmf, e_sge, e_cdf = log_pmf, log_sge, log_cdf
        n_acc = int(p.n_accel)
        reg_p = np.zeros(len(p.seg_mu)) if p.regime_p is None else np.asarray(p.regime_p, dtype=float)
        tod = np.zeros(1) if p.tod_offset is None else np.asarray(p.tod_offset, dtype=float)
        return ParticleModel(
            pos=a(tb.pos, math.inf), is_light=a(tb.is_light, False), stop_el=jnp.asarray(tb.stop_el, dtype=I32),
            prev_pos=a(tb.prev_pos), bounds=jnp.asarray(tb.bounds, dtype=jnp.float64), light_prev=a(tb.light_prev),
            p_red_e=a(p_red, 0.0), p_stop_e=a(p_stop, 0.0), p_hold_e=a(p_hold, 0.0),
            log1m_red_e=a(clip_log(1 - p_red), 0.0), log1m_stop_e=a(clip_log(1 - p_stop), 0.0),
            log1m_hold_e=a(clip_log(1 - p_hold), 0.0), q_mu_e=a(tb.q_mu_e, 0.0),
            mu=a(np.asarray(p.seg_mu, dtype=float)), sig=a(np.asarray(p.seg_sigma, dtype=float)), a=a(seg_queue),
            log_a=a(clip_log(seg_queue)), log1m_a=a(clip_log(1 - seg_queue)),
            log_pmf=log_pmf, log_sge=log_sge, log_cdf=log_cdf, f_start_e=a(tb.f_start(), 0.0),
            q_sig=s(float(p.red_q_sigma)), r=s(r), log_r=s(math.log(max(r, LOG_FLOOR))),
            log1m_r=s(math.log(max(1 - r, LOG_FLOOR))), sigma=s(float(p.sigma_ft)), eps=s(float(p.outlier)),
            length=s(tb.length), initial_hold_ft=s(tb.initial_hold_ft),
            log_hs=s(math.log(max(p.held_still, LOG_FLOOR))), log1m_hs=s(math.log(max(1 - p.held_still, LOG_FLOOR))),
            log_hm=s(math.log(max(p.held_moved, LOG_FLOOR))), log1m_hm=s(math.log(max(1 - p.held_moved, LOG_FLOOR))),
            nu=s(max(float(p.obs_nu), 1.0)), held=bool(p.held), student=bool(p.obs_nu > 0),
            acc=a(np.asarray(p.accel_log_factor, dtype=float) if n_acc else np.zeros(1)),
            p_stop_early_e=a(tb.p_stop_early_e, 0.0), log1m_stop_early_e=a(clip_log(1 - tb.p_stop_early_e), 0.0),
            log_pmf_early=e_pmf, log_sge_early=e_sge, log_cdf_early=e_cdf,
            tod_off=a(tod), tod_edges=jnp.asarray(np.asarray(TOD_EDGES_H) * 3600.0), reg_p=a(reg_p),
            reg_lp=a(clip_log(reg_p)), reg_lq=a(clip_log(1 - reg_p)), reg_shift=s(float(p.regime_shift)),
            n_el=tb.n_el, nmax=tb.nmax, n_cross=crossing_cap(tb.pos, max_step_ft) if n_cross is None else n_cross,
            compact=compact, compact_frac=compact_frac, n_acc=n_acc, early=early, regimes=p.regime_p is not None,
            use_tod=p.tod_offset is not None, speed_trip=p.speed_trip, speed_ar=p.speed_ar,
            trip_tau=s(float(p.speed_trip_tau)), ar_rho=s(float(p.speed_ar_rho)), ar_tau=s(float(p.speed_ar_tau)),
            ar_sd=s(float(p.speed_ar_tau) * math.sqrt(max(1 - float(p.speed_ar_rho) ** 2, 0.0))),
        )

    # ------------------------------------------------------------------ helpers (one particle)

    def _u(self, s: State) -> Array:
        """The trip's log speed factor (0 without that part, or for a state built without it)."""
        return s.u if self.speed_trip and s.u is not None else jnp.zeros_like(s.x)

    def _z(self, s: State) -> Array:
        """The AR(1) log speed deviation (0 without that part, or for a state built without it)."""
        return s.z if self.speed_ar and s.z is not None else jnp.zeros_like(s.x)

    def _log_ar(self, z: Array, z_next: Array) -> Array:
        """log N(z_next; rho z, ar_sd²): the AR(1) transition (0 without that part)."""
        if not self.speed_ar:
            return jnp.zeros(jnp.broadcast_shapes(jnp.shape(z), jnp.shape(z_next)))
        d = (z_next - self.ar_rho * z) / self.ar_sd
        return -0.5 * d * d - jnp.log(self.ar_sd) - 0.5 * LOG_2PI

    def _ancestor_shift(self, s: State, ref: State) -> Array:
        """The shift of the log-normal of the reference's move from particle `s`:
        `u_s + z_ref` (the step moves `z` before the bus moves)."""
        return self._u(s) + self._z(ref)

    def _with_speed(self, s: State, u: Array, z: Array) -> State:
        """`s` carrying the speed state of the parts that are on."""
        return replace(s, u=u if self.speed_trip else None, z=z if self.speed_ar else None)

    def _served(self, x: Array, k: Array) -> Array:
        """Waited for a red at light `k - 1` and not yet past it."""
        return self.light_prev[k] & (x < self.prev_pos[k])

    def _segment(self, x: Array, k: Array) -> Array:
        """The element segment: `k - 1` while a red is served, else `k`."""
        return k - self._served(x, k).astype(I32)

    def _law(self, x: Array, k: Array) -> Array:
        """The speed segment whose parameters apply (the element segment, plus the boundaries at or before `x`)."""
        seg = self._segment(x, k)
        if self.bounds.shape[0] == 0:
            return seg
        return seg + jnp.searchsorted(self.bounds, x, side="right").astype(I32)

    def _mean(self, law: Array, regime: Array | None, t: Array, code: Array) -> Array:
        """The mean log step of a step to time `t` on speed segment `law`, in
        `regime`, of a trip with time code `code`."""
        m = self.mu[law]
        if self.regimes:
            assert regime is not None
            m = m + self.reg_shift * regime
        if self.use_tod:
            clock = (code % DAY_S + t) % DAY_S
            h = (code // DAY_S) * (self.tod_edges.shape[0] + 1) + jnp.searchsorted(self.tod_edges, clock, side="right")
            m = m + self.tod_off[h]
        return m

    def _red_cdf(self, e: Array, y: Array) -> Array:
        """`F(y) = P(Q >= x_e - y)`: given red at light `e`, P(the stop point is at or before y)."""
        gap = jnp.maximum(self.pos[e] - y, 0.0)
        return ndtr((self.q_mu_e[e] - jnp.log(gap)) / self.q_sig)

    def _log_approach_survival(self, x: Array, k: Array) -> Array:
        """`log S(x)` part-way along the approach to light `k`, else 0."""
        e = jnp.clip(k, 0, self.n_el)
        on = (k < self.n_el) & self.is_light[e] & (x != self.prev_pos[e]) & ~self._served(x, k)
        return jnp.where(on, jnp.log1p(-jnp.minimum(self.p_red_e[e] * self._red_cdf(e, x), 1 - 1e-16)), 0.0)

    def _light_point(self, e: Array, x: Array, pre: Array, hi: Array, f_s: Array) -> Array:
        """Where a bus stops for a red at light `e`, from `F(stop point) = f_s`
        (a step from `x` reaching `hi`; `pre`: from the approach's start)."""
        log_gap = self.q_mu_e[e] - self.q_sig * ndtri(jnp.clip(f_s, LOG_FLOOR, 1.0))
        s = self.pos[e] - jnp.exp(log_gap)
        s = jnp.where(pre & (f_s <= self.f_start_e[e]), self.prev_pos[e], s)  # the clipped queue
        return jnp.minimum(jnp.maximum(s, x), hi)

    def _log_departure(self, kind: Array, entry: Array, el: Array, sched: Array, t_cur: Array, d: Array,
                       censored: Array | bool) -> Array:
        """log P(departure = d | departure >= t_cur) for an episode (or, if
        `censored`, log P(departure >= d | departure >= t_cur))."""
        nmax = self.nmax
        e = jnp.clip(el, 0, max(self.n_el - 1, 0))
        n0 = jnp.clip(t_cur - entry, 0, nmax + 1)
        n = jnp.clip(d - entry, 0, nmax)
        n_ge = jnp.clip(d - entry, 0, nmax + 1)
        n_cdf = jnp.clip(sched - entry, 0, nmax)
        lp_pmf, lp_ge, lp_ge0 = self.log_pmf[e, n], self.log_sge[e, n_ge], self.log_sge[e, n0]
        lp_cdf = self.log_cdf[e, n_cdf]
        if self.early:  # an episode at a stop reached before its scheduled departure: the early dwell
            ea = (entry < sched) & (kind != LIGHT)
            lp_pmf = jnp.where(ea, self.log_pmf_early[e, n], lp_pmf)
            lp_ge = jnp.where(ea, self.log_sge_early[e, n_ge], lp_ge)
            lp_ge0 = jnp.where(ea, self.log_sge_early[e, n0], lp_ge0)
            lp_cdf = jnp.where(ea, self.log_cdf_early[e, n_cdf], lp_cdf)
        ninf = -jnp.inf
        plain = jnp.where(censored, lp_ge, lp_pmf) - lp_ge0
        dh_num = jnp.where(censored, jnp.where(sched >= d, 0.0, lp_ge),
                           jnp.where(d < sched, ninf, jnp.where(d == sched, lp_cdf, lp_pmf)))
        dh = dh_num - jnp.where(sched >= t_cur, 0.0, lp_ge0)
        hold = jnp.where(censored, jnp.where(sched >= d, 0.0, ninf), jnp.where(d == sched, 0.0, ninf))
        return jnp.where((kind == LIGHT) | (kind == DWELL), plain, jnp.where(kind == DWELL_HOLD, dh, hold))

    # ------------------------------------------------------------------ one particle's step, in stages

    def _begin(self, s: State, t: Array, b: Array, trip: Array, u0: Array, u1: Array, z: Array, shift: Array
               ) -> tuple[State, Array, Array, "Walk"]:
        """Departure (with the episode's hazard), queue entry / exit, the step's
        target (log-normal around `mu + shift`: the persistent speed state), and
        a served red's crossing: the walk through the elements starts here."""
        x, k, mode, kind, entry = s.x, s.k, s.mode, s.kind, s.entry
        code = trip[b, self.n_el + 1]
        el = jnp.maximum(k - 1, 0)
        lp = self._log_departure(kind, entry, el, trip[b, el], t - 1, t - 1, False)
        go = (mode == AT) & (u0 < jnp.exp(lp))
        mode = jnp.where(go, MOVE, mode)
        kind = jnp.where(go, NONE, kind)
        entry = jnp.where(go, t if self.n_acc else -1, entry)

        law = self._law(x, k)
        enter = (mode == MOVE) & (u1 < self.a[law])
        resume = (mode == QUEUE) & (u1 < self.r)
        moving = ((mode == MOVE) & ~enter) | resume
        mode = jnp.where(enter, QUEUE, jnp.where(resume, MOVE, mode))
        log_d = self._mean(law, s.regime, t, code) + shift + self.sig[law] * z
        if self.n_acc:  # acceleration from standstill
            entry = jnp.where(enter, -1, jnp.where(resume, t, entry))
            log_d = log_d + self._accel(entry, t, moving)
        target = x + jnp.exp(log_d)

        # A served red: pass the light without a check, if the step gets there.
        srv = self._served(x, k)
        cross = srv & (self.prev_pos[k] <= target)
        xc = jnp.where(cross, self.prev_pos[k], x)
        walk = Walk(k, xc, moving & (~srv | cross), jnp.zeros((), bool), x, k, kind)
        return State(x, k, mode, kind, entry, still=s.still, regime=s.regime), moving, target, walk

    def _accel(self, start: Array, t: Array, moving: Array) -> Array:
        """The log speed factor of step `t` of a bus that started moving in step `start` after a standstill
        (-1: not in the acceleration zone)."""
        a = t - start
        zone = moving & (start >= 0) & (a < self.n_acc)
        return jnp.where(zone, self.acc[jnp.clip(a, 0, self.n_acc - 1)], 0.0)

    def _p_stop(self, e: Array, early: Array) -> Array:
        """P(dwell) at element `e`, reached early (before its scheduled departure) or not."""
        if self.early:
            return jnp.where(early, self.p_stop_early_e[e], self.p_stop_e[e])
        return self.p_stop_e[e]

    def _cross(self, w: "Walk", target: Array, t: Array, b: Array, trip: Array, u1: Array, u2: Array, first: bool,
               place: bool) -> tuple["Walk", "RedStop"]:
        """One crossing pass: deal with the next element `e = km` of a walking
        lane. A light: the stopping hazard over `[xc, min(target, x_e)]`; a
        stop, if reached: dwell, or hold if early. Only the first pass can
        start part-way along an approach (later ones start at an element).
        With `place`, a red's stop point is computed here, else left to
        `_light_point` on the few lanes that need it (`RedStop`)."""
        e = w.km
        light, pe = self.is_light[e], self.pos[e]
        reach = pe <= target
        hi = jnp.minimum(target, pe)
        pre = (w.xc == self.prev_pos[e]) if first else jnp.ones((), bool)
        f_lo = jnp.where(pre, 0.0, self._red_cdf(e, w.xc)) if first else jnp.zeros(())
        f_hi = self._red_cdf(e, hi)
        pr = self.p_red_e[e]
        stop_l = u1 < jnp.clip(pr * (f_hi - f_lo) / jnp.maximum(1 - pr * f_lo, LOG_FLOOR), 0.0, 1.0)
        f_s = f_lo + u2 * (f_hi - f_lo)
        early = t < trip[b, e]
        dwell, hold = u1 < self._p_stop(e, early), u2 < self.p_hold_e[e]
        wait = reach & (dwell | (hold & early))
        kind_stop = jnp.where(light, LIGHT, jnp.where(dwell, jnp.where(hold, DWELL_HOLD, DWELL), HOLD))
        stop = w.walking & jnp.where(light, stop_l, wait)
        passing = w.walking & ~stop & reach
        x_l = self._light_point(e, w.xc, pre, hi, f_s) if place else pe
        walk = Walk(jnp.where(passing, e + 1, w.km), jnp.where(passing, pe, w.xc), passing, w.stopped | stop,
                    jnp.where(stop, jnp.where(light, x_l, pe), w.x_stop), jnp.where(stop, e + 1, w.k_stop),
                    jnp.where(stop, kind_stop, w.kind_stop))
        return walk, RedStop(e, w.xc, pre, hi, f_s)

    def _walk_rest(self, w: "Walk", target: Array, t: Array, b: Array, trip: Array, u: Array) -> "Walk":
        """Crossing passes 2 … n_cross of a lane that passed an element in the first."""
        for c in range(self.n_cross - 1):
            w, _ = self._cross(w, target, t, b, trip, u[2 * c], u[2 * c + 1], first=False, place=True)
        return w

    def _finish(self, s: State, moving: Array, target: Array, w: "Walk", t: Array, u_reg: Array
                ) -> tuple[State, Array]:
        """The state at the end of the step (with a new regime if it ended on
        another speed segment), and whether the walk was cut short by the crossing cap."""
        cut = w.walking & (w.km < self.n_el) & (self.is_light[w.km] | (self.pos[w.km] <= target))
        done = target >= self.length
        fin = moving & ~w.stopped
        x = jnp.where(w.stopped, w.x_stop, jnp.where(fin, jnp.where(done, self.length, target), s.x))
        k = jnp.where(w.stopped, w.k_stop, jnp.where(fin, w.km, s.k))
        mode = jnp.where(w.stopped, AT, jnp.where(fin & done, DONE, s.mode))
        kind = jnp.where(w.stopped, w.kind_stop, s.kind)
        entry = jnp.where(w.stopped, t, s.entry)
        if self.n_acc:  # a moving bus keeps its start only while its next step is in the acceleration zone
            entry = jnp.where((mode == AT) | ((mode == MOVE) & (t + 1 - entry < self.n_acc)), entry, -1)
        regime = s.regime
        if self.regimes:
            assert regime is not None
            law = self._law(x, k)
            new = (law != self._law(s.x, s.k)) & (mode != DONE)
            regime = jnp.where(new, (u_reg < self.reg_p[law]).astype(I32), regime)
            regime = jnp.where(mode == DONE, 0, regime)  # at the end the regime is irrelevant: 0
        return State(x, k, mode, kind, entry, still=s.still, regime=regime), cut

    def _subset(self, mask: Array, frac: float, fn: Any, args: Any, default: Any) -> Any:
        """`fn` (vectorised over a leading axis) on the lanes where `mask`, the
        others keeping `default`. With `compact`, on a gathered subset of
        `ceil(frac · lanes)` lanes when they fit (else on all of them: a
        `lax.cond` on a scalar, so the result is the same either way)."""
        n = mask.shape[0]

        def everywhere(_: Any) -> Any:
            out = fn(args)
            return tree_map(lambda d, o: jnp.where(mask.reshape(mask.shape + (1,) * (d.ndim - 1)), o, d), default, out)

        size = max(math.ceil(frac * n), 1)
        if not self.compact or size >= n:
            return everywhere(None)

        def compacted(_: Any) -> Any:
            idx = jnp.nonzero(mask, size=size, fill_value=n)[0]
            out = fn(tree_map(lambda a: a[jnp.minimum(idx, n - 1)], args))
            return tree_map(lambda d, o: d.at[idx].set(o, mode="drop"), default, out)

        return jax.lax.cond(mask.sum() <= size, compacted, everywhere, None)

    # ------------------------------------------------------------------ protocol

    def sched_elements(self, sched: Array, tod: Array | None = None) -> Array:
        """`[B, E + 2]`, the trip data: each stop element's scheduled departure,
        -1 for lights and the sentinel; then the trip's time code (`tod`, `[B]`;
        0 if not given)."""
        out = jnp.full((sched.shape[0], self.n_el + 2), -1, dtype=I32)
        if sched.shape[1]:
            out = out.at[:, self.stop_el].set(sched.astype(I32))
        code = jnp.zeros(sched.shape[0], dtype=I32) if tod is None else jnp.asarray(tod, dtype=I32)
        return out.at[:, self.n_el + 1].set(code)

    def trip_data(self, batch: FilterBatch) -> Array:
        return self.sched_elements(batch.sched, batch.tod)

    def initial(self, key: Array, batch: FilterBatch, trip: Array, n: int) -> State:
        y0 = batch.y[:, 0]
        b = y0.shape[0]
        sig, eps, length = self.sigma, self.eps, self.length
        log_eps = jnp.log(jnp.maximum(eps, LOG_FLOOR))
        inside = (t_cdf_diff(-y0 / sig, (length - y0) / sig, self.nu) if self.student
                  else ndtr_diff(-y0 / sig, (length - y0) / sig))
        comps = [(jnp.log1p(-eps) + jnp.log(jnp.maximum(inside, LOG_FLOOR)))[:, None],
                 jnp.broadcast_to(log_eps, (b, 1))]
        n_stops = self.stop_el.shape[0]
        if n_stops:
            z = (y0[:, None] - self.pos[self.stop_el][None]) / sig
            lp = jnp.logaddexp(jnp.log1p(-eps) + self._log_error(z) - jnp.log(sig), log_eps - jnp.log(length))
            comps.append(jnp.where(batch.sched > 0, jnp.log(self.initial_hold_ft) + lp, -jnp.inf))
        logits = jnp.concatenate(comps, 1)
        # (Three keys without regimes, as before they existed: the same draws.)
        keys = jax.random.split(key, 4 if self.regimes else 3)
        k_comp, k_norm, k_unif = keys[0], keys[1], keys[2]
        comp = jax.random.categorical(k_comp, logits[:, None, :], axis=-1, shape=(b, n)).astype(I32)
        # The persistent speed state from its prior (own keys, so the plain model's draws are unchanged).
        u0 = self.trip_tau * jax.random.normal(jax.random.fold_in(key, 101), (b, n))
        z0 = self.ar_tau * jax.random.normal(jax.random.fold_in(key, 102), (b, n))
        mean = jnp.broadcast_to(y0[:, None], (b, n))
        u_norm = jax.random.uniform(k_norm, (b, n))
        x_norm = (trunc_t(u_norm, mean, sig, self.nu, jnp.zeros_like(mean), length) if self.student
                  else truncnorm(u_norm, mean, sig, jnp.zeros_like(mean), length))
        x_unif = jax.random.uniform(k_unif, (b, n)) * length
        x = jnp.where(comp == 0, x_norm, x_unif)
        k = jnp.searchsorted(self.pos[: self.n_el], x, side="right").astype(I32)
        mode = jnp.full((b, n), MOVE, dtype=I32)
        kind = jnp.full((b, n), NONE, dtype=I32)
        entry = jnp.full((b, n), -1, dtype=I32)
        if n_stops:
            held = comp >= 2
            el = self.stop_el[jnp.clip(comp - 2, 0, n_stops - 1)]
            x = jnp.where(held, self.pos[el], x)
            k = jnp.where(held, el + 1, k)
            mode = jnp.where(held, AT, mode)
            kind = jnp.where(held, START, kind)
            entry = jnp.where(held, 0, entry)
        regime = None
        if self.regimes:
            law = jax.vmap(jax.vmap(self._law))(x, k)
            regime = (jax.random.uniform(keys[3], (b, n)) < self.reg_p[law]).astype(I32)
        s = State(x, k, mode, kind, entry, regime=regime, still=jnp.ones((b, n), dtype=bool) if self.held else None)
        return self._with_speed(s, u0, z0)

    def _own_fields(self, s: State) -> State:
        """`s` with only the optional state fields this model carries (others None)."""
        return replace(s, regime=s.regime if self.regimes else None, still=s.still if self.held else None,
                       u=s.u if self.speed_trip else None, z=s.z if self.speed_ar else None)

    def condition_initial(self, s: State, ref0: State) -> State:
        """The conditional filter's initial states: lane 0 is the reference's,
        and every lane carries the trip's `u` (the reference's: it's fixed in
        the conditional filter and updated by a Gibbs step between sweeps)."""
        ref0 = self._own_fields(ref0)
        if self.speed_trip:
            assert ref0.u is not None
            s = replace(s, u=jnp.broadcast_to(ref0.u[:, None], s.x.shape).astype(s.x.dtype))
        return set_lane0(s, ref0)

    def step(self, key: Array, s: State, t: Array, trip: Array) -> tuple[State, Array]:
        b_size, n = s.x.shape
        lanes = b_size * n
        flat = tree_map(lambda f: f.reshape(lanes), s)
        b_l = jnp.repeat(jnp.arange(b_size, dtype=I32), n)
        t_l = jnp.repeat(t, n)
        k_u, k_z, k_more = jax.random.split(key, 3)
        u = jax.random.uniform(k_u, (lanes, 5 if self.regimes else 4))
        z = jax.random.normal(k_z, (lanes,))
        # The persistent speed state: z moves first (every lane, every mode), then the move uses u + z.
        su, sz = self._u(flat), self._z(flat)
        if self.speed_ar:
            sz = self.ar_rho * sz + self.ar_sd * jax.random.normal(jax.random.fold_in(key, 103), (lanes,))
        shift = su + sz

        def lanewise(fn: Any, **static: Any) -> Any:
            return jax.vmap(partial(fn, trip=trip, **static))

        s1, moving, target, w = lanewise(self._begin)(flat, t_l, b_l, u0=u[:, 0], u1=u[:, 1], z=z, shift=shift)
        w, red = lanewise(self._cross, first=True, place=False)(w, target, t_l, b_l, u1=u[:, 2], u2=u[:, 3])
        # Where the (few) lanes that stopped for a red in the first pass stop.
        stopped_red = w.stopped & (w.kind_stop == LIGHT)
        x_red = self._subset(stopped_red, self.compact_frac,
                             lambda r: jax.vmap(self._light_point)(r.e, r.x, r.pre, r.hi, r.f_s), red, w.x_stop)
        w = replace(w, x_stop=x_red)
        if self.n_cross > 1:
            # Further passes for the (few) lanes that passed an element.
            def rest(a: tuple[Walk, Array, Array, Array]) -> Walk:
                ww, tg, tt, bb = a
                uu = jax.random.uniform(k_more, (tg.shape[0], 2 * (self.n_cross - 1)))
                return lanewise(self._walk_rest)(ww, tg, tt, bb, u=uu)

            w = self._subset(w.walking, self.compact_frac, rest, (w, target, t_l, b_l), w)
        u_reg = u[:, 4] if self.regimes else u[:, 0]
        out, cut = jax.vmap(self._finish)(s1, moving, target, w, t_l, u_reg)
        if self.held:
            assert flat.still is not None
            out = replace(out, still=flat.still & (out.x == flat.x))
        out = self._with_speed(out, su, sz)
        return tree_map(lambda f: f.reshape(b_size, n), out), cut.reshape(b_size, n)

    def _log_error(self, z: Array) -> Array:
        """log density of the standardised error (normal, or Student-t)."""
        return t_logpdf(z, self.nu) if self.student else -0.5 * z * z - 0.5 * LOG_2PI

    def log_obs(self, s: State, y: Array, repeat: Array) -> Array:
        z = (y[:, None] - s.x) / self.sigma
        inlier = jnp.log1p(-self.eps) + self._log_error(z) - jnp.log(self.sigma)
        fresh = jnp.logaddexp(inlier, jnp.log(jnp.maximum(self.eps, LOG_FLOOR)) - jnp.log(self.length))
        if not self.held:
            return fresh
        rep = repeat[:, None]
        assert s.still is not None
        return jnp.where(s.still, jnp.where(rep, self.log_hs, self.log1m_hs + fresh),
                         jnp.where(rep, self.log_hm, self.log1m_hm + fresh))

    def after_ping(self, s: State) -> State:
        return replace(s, still=jnp.ones_like(s.still)) if s.still is not None else s

    def positions(self, s: State) -> Array:
        return s.x

    def reference_aux(self, path: State, last: Array, mask: Array | None = None,
                      repeat: Array | None = None) -> RefAux:
        """The reference's episode departures; with `mask` and `repeat` (`[B, T + 1]`), also its next pings."""
        n_steps = path.x.shape[0] - 1
        at = path.mode == AT
        dep_last = jnp.where(at[n_steps], n_steps, -1)

        def back(dep_next: Array, xs: tuple[Array, ...]) -> tuple[Array, Array]:
            t, at_t, at_n, e_t, e_n, k_t, k_n = xs
            same = at_t & at_n & (e_n == e_t) & (k_n == k_t)
            dep = jnp.where(same, dep_next, jnp.where(at_t, t, -1))
            return dep, dep

        xs = (jnp.arange(n_steps, dtype=I32), at[:-1], at[1:], path.entry[:-1], path.entry[1:], path.k[:-1], path.k[1:])
        _, dep = jax.lax.scan(back, dep_last, xs, reverse=True)
        dep = jnp.concatenate([dep, dep_last[None]], 0).astype(I32)
        next_x = next_obs = None
        if self.held and mask is not None and repeat is not None:
            steps = jnp.arange(n_steps + 1, dtype=I32)[:, None]
            obs = jnp.where(mask.T & (steps <= last[None]), jnp.where(repeat.T, REPEAT, FRESH), NO_PING).astype(I32)

            def nxt(carry: tuple[Array, Array], xs: tuple[Array, Array]
                    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
                o, x = xs
                new = (jnp.where(o != NO_PING, x, carry[0]), jnp.where(o != NO_PING, o, carry[1]))
                return new, new

            init = (jnp.zeros_like(path.x[0]), jnp.zeros(path.x.shape[1], dtype=I32))
            _, (next_x, next_obs) = jax.lax.scan(nxt, init, (obs, path.x), reverse=True)
        return RefAux(dep, at & (dep >= last[None]), next_x, next_obs)

    def _regime_terms(self, regime: Array | None, seg: Array, ref: State) -> tuple[Array, Array]:
        """For ancestor weights with regimes: whether a particle in `regime` on
        speed segment `seg` is compatible with the reference's regime at `t + 1`,
        and the log-probability of the reference's regime if it was drawn
        afresh (its step ended on another speed segment; 0 otherwise). A
        reference on the same segment must have the particle's regime; at the
        trip's end the regime is 0 whatever it was."""
        if not self.regimes:
            return jnp.ones((), bool), jnp.zeros(())
        assert regime is not None and ref.regime is not None
        ref_law = self._law(ref.x, ref.k)
        same = ref_law == seg
        done = ref.mode == DONE
        ok = ~same | (regime == ref.regime) | done
        fresh = jnp.where(same | done, 0.0, jnp.where(ref.regime == 1, self.reg_lp[ref_law], self.reg_lq[ref_law]))
        return ok, fresh

    def _log_ancestor_one(self, s: State, ref: State, t: Array, sched_e: Array, cum: Array, dep: Array,
                          cens: Array) -> Array:
        """One particle's ancestor weight for the reference state `ref` at `t + 1` (`cum`: the trip's
        cumulative log-probabilities of passing the elements at `t + 1`)."""
        x, k, mode, kind, entry = s.x, s.k, s.mode, s.kind, s.entry
        t1 = t + 1
        ninf = -jnp.inf
        seg = self._law(x, k)
        reg_ok, reg_new = self._regime_terms(s.regime, seg, ref)
        # The speed state: z's AR(1) transition (whatever happens to the position), u must be the reference's,
        # and the move's log-normal is around mu + u + z_ref (the step moves z first).
        speed = self._log_ar(self._z(s), self._z(ref))
        if self.speed_trip:
            speed = jnp.where(self._u(s) == self._u(ref), speed, ninf)
        shift = self._ancestor_shift(s, ref)
        out = jnp.where((mode == DONE) & (ref.mode == DONE), 0.0, ninf)

        # Waiting particles: still waiting with the reference (at the same point), or departing now.
        el = jnp.maximum(k - 1, 0)
        se = sched_e[jnp.minimum(el, max(self.n_el - 1, 0))]
        ref_waiting = (ref.mode == AT) & (ref.entry <= t)
        same = (mode == AT) & ref_waiting & (k == ref.k) & (x == ref.x) & reg_ok
        out = jnp.where(same, self._log_departure(kind, entry, el, se, t, dep, cens), out)
        departing = (mode == AT) & ~ref_waiting
        lp_dep = self._log_departure(kind, entry, el, se, t, t, False)

        origin = (mode == MOVE) | (mode == QUEUE) | departing
        free = (mode == MOVE) | departing
        origin = origin & reg_ok
        base = jnp.where(departing, lp_dep, 0.0) + reg_new
        l_draw = base + jnp.where(free, self.log1m_a[seg], self.log_r)
        l_stay = base + jnp.where(free, self.log_a[seg], self.log1m_r)

        def passes(k_from: Array, k_to: Array) -> Array:
            return cum[jnp.clip(k_to, 0, self.n_el)] - cum[jnp.clip(k_from, 0, self.n_el)]

        first = -self._log_approach_survival(x, k)  # a particle part-way along a light's approach: 1 / S(x)
        mu, sig = self._mean(seg, s.regime, t1, sched_e[self.n_el + 1]) + shift, self.sig[seg]
        moved_entry = jnp.ones((), bool)
        if self.n_acc:  # the step's law after a standstill, and the start a moving reference must carry
            start = jnp.where(departing | (mode == QUEUE), t1, jnp.where(mode == MOVE, entry, -1))
            mu = mu + self._accel(start, t1, jnp.ones((), bool))
            keep = (start >= 0) & (t1 + 1 - start < self.n_acc)
            moved_entry = ref.entry == jnp.where(keep, start, -1)
        queued = origin & (ref.mode == QUEUE) & (x == ref.x) & (k == ref.k)
        out = jnp.where(queued, l_stay, out)
        gap = ref.x - x
        ref_served = self._served(ref.x, ref.k)
        moved = (origin & (ref.mode == MOVE) & (gap > 0) & (k <= ref.k) & (~ref_served | (k == ref.k))
                 & moved_entry)
        lp_move = l_draw + lognormal_logpdf(jnp.maximum(gap, 1e-12), mu, sig) + passes(k, ref.k) + first
        out = jnp.where(moved, lp_move, out)
        if self.n_el:
            f = jnp.clip(ref.k - 1, 0, self.n_el - 1)
            entered = origin & (ref.mode == AT) & (ref.entry == t1) & (k <= f) & (gap >= 0)
            out = jnp.where(entered, l_draw + lognormal_logsf(gap, mu, sig) + passes(k, f) + first, out)
        done = origin & (ref.mode == DONE)
        lp_done = l_draw + lognormal_logsf(self.length - x, mu, sig) + passes(k, jnp.asarray(self.n_el)) + first
        return jnp.where(done, lp_done, out) + speed

    def log_ancestor(self, s: State, ref_next: State, t: Array, trip: Array, aux_next: Any) -> Array:
        assert isinstance(aux_next, RefAux)
        e = self.n_el
        early = (t + 1) < trip[:, :e]  # [P, E]
        log1m_stop = self.log1m_stop_e[None, :e]
        if self.early:
            log1m_stop = jnp.where(early, self.log1m_stop_early_e[None, :e], log1m_stop)
        lpass = jnp.where(self.is_light[None, :e], self.log1m_red_e[None, :e],
                          log1m_stop + jnp.where(early, self.log1m_hold_e[None, :e], 0.0))
        cum = jnp.concatenate([jnp.zeros((lpass.shape[0], 1)), jnp.cumsum(lpass, 1)], 1)  # [P, E + 1]
        one = jax.vmap(self._log_ancestor_one, in_axes=(0, None, None, None, None, None, None))
        out = jax.vmap(one, in_axes=(0, 0, None, 0, 0, 0, 0))(
            s, ref_next, t, trip, cum, aux_next.departure, aux_next.censored)
        if self.held and aux_next.next_x is not None and aux_next.next_obs is not None:  # the reference's next ping: repeat or fresh, given whether it's still where particle i was
            still = aux_next.next_x[:, None] == s.x
            rep = (aux_next.next_obs == REPEAT)[:, None]
            held = jnp.where(still, jnp.where(rep, self.log_hs, self.log1m_hs),
                             jnp.where(rep, self.log_hm, self.log1m_hm))
            out = out + jnp.where((aux_next.next_obs != NO_PING)[:, None], held, 0.0)
        return out

    def continue_reference(self, ref_t: State, prev: State, t: Array) -> State:
        cont = (ref_t.mode == AT) & (ref_t.entry < t) & (prev.mode == AT) & (prev.k == ref_t.k) & (prev.x == ref_t.x)
        return State(ref_t.x, ref_t.k, ref_t.mode, jnp.where(cont, prev.kind, ref_t.kind),
                     jnp.where(cont, prev.entry, ref_t.entry),
                     regime=ref_t.regime if self.regimes else None,
                     still=prev.still & (ref_t.x == prev.x) if self.held and prev.still is not None else None,
                     u=ref_t.u if self.speed_trip else None, z=ref_t.z if self.speed_ar else None)
