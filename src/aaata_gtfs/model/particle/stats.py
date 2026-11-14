"""Complete-data sufficient statistics of particle-model paths, and the M-step.

A path from the conditional particle filter (`model.State`, `[T + 1, B]`,
numpy) fixes every position, mode, episode kind and departure. A few latent
quantities don't change the path's likelihood given those, and are drawn
here from their exact conditionals (a Gibbs step given the path and θ):

- the length `D` of a step that ended at an element (or the end): `log D`
  truncated to reach it;
- a wait's whole seconds `N` where the departure doesn't fix it (a dwell
  ended by a hold at the scheduled departure; an episode still going at the
  trip's last step);
- a light's cycle red time `R | N` (a two-part mixture, see
  `sample_red_time`), and a dwell's length in `[N, N + 1)`;
- a red's queue position `Q` where it was clipped at the previous element
  (`log Q` from the normal's tail beyond the clip), and, for the Q–W
  diagnostic only, the wait `W | N, R ~ Uniform(N, min(N + 1, R))`;
- the hold choice at a stop passed late (it made no difference);
- each observation's outlier label, and with Student-t errors its scale
  `λ ~ Gamma((ν + 1) / 2, rate (ν + r² / σ²) / 2)` (Lange, Little & Taylor
  1989: the t as a scale mixture of normals), so `σ²`'s M-step is the
  weighted mean `Σ λ r² / n`.

With held fixes, a ping that repeats the previous one is a repeat whatever
the path (a fresh draw equals it with probability 0), so it carries no
outlier label or residual; each ping after a trip's first counts towards
`held_still` or `held_moved` by whether the path moved since the previous
ping.

A trip that starts part-way along a light's approach has that approach's
outcome conditioned on not having stopped before the start; its red / green
and `Q` are left out of the statistics (dropping a factor of the
complete-data likelihood keeps the M-step's estimating equations unbiased).

**Persistent speed** (`ParticleParams.speed_trip` / `speed_ar`): a step's
log length has mean `seg_mu + u + z_t`, so the segment statistics are of the
residual `log D - u - z_t` (and a censored step's `log D` is drawn around
that mean). The AR(1) deviation `z` is part of the sampled path, so its
statistics (`z_0²`, and `z_{t-1}²`, `z_t²`, `z_{t-1} z_t` over each trip's
steps) are exact. The per-trip factor `u` is not sampled by the conditional
filter (which holds it fixed per trip): `draw_trip_speed` draws it from its
exact conditional given the path (normal, conjugate to the step log lengths:
the censored ones drawn first given the current `u`), as a Gibbs step
between sweeps, and the statistics use the path's `u` (`Σ u²` per trip).

Statistics are sums over trips, so SAEM can average them; `m_step`
turns them into the closed-form MLE, with small pseudo-counts towards the
`Prior` so unvisited elements stay defined.

**Optional parts of the step law** (E029 acceleration from standstill, E030
time-of-day offsets and regimes): a drawn step's log length is `log D ~
N(seg_mu[s] + accel_log_factor[a] + tod_offset[h] + c regime_shift,
seg_sigma[s])`, where `a` is its index after the last standstill (none past
the first `K`), `h` its time-of-day bin and `c` the regime it started in. The
step sums are kept per cell (speed segment, acceleration index (0: none, 1 +
a), time-of-day bin, regime) (`step_cell_n`, `step_cell_sum`; `[S, 1, 1, 1]`
with every part off), the sums of squares per segment (`seg_sumsq`), with the
regime draws per segment (`regime_visits`, `regime_slow`: the trip's first
state, and every step that ends on another speed segment, as `simulate.py`
draws them). A censored step's `log D` is drawn around its full mean. With
any part on, `step_law_mstep` maximises the complete-data likelihood of the
steps plus the priors jointly in `seg_mu`, `seg_sigma` and the parts' shared
parameters: given the spreads the means solve one set of normal equations
(the parts share steps, e.g. an accelerating step at 8 am, so they are solved
together), the spreads follow in closed form, and the two alternate to a
stationary point. With every part off it is the closed form as before.
`SpeedPrior` sets the optional hierarchical (empirical Bayes) shrinkage of
`seg_mu` / `seg_sigma` (`_shrunk_step_law`; parts off only). With early-aware
stops, dwells of arrivals before the scheduled departure are kept apart
(`stop_*_early`), and their whole seconds are drawn from the early dwell's
table.
"""

import math
from dataclasses import dataclass, field, fields, replace

import numpy as np

from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.model import State
from aaata_gtfs.model.particle.params import ParticleParams, tod_bin
from aaata_gtfs.model.particle.simulate import AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, MOVE, QUEUE
from scipy.special import gammaln

from aaata_gtfs.model.particle.tables import LOG_2PI, ModelTables, lognormal_cdf_diff, ndtr, truncnorm


@dataclass(frozen=True)
class SuffStats:
    seg_decisions: np.ndarray  # [S] steps starting free to move
    seg_entries: np.ndarray  # [S] of which entered the queue
    seg_n: np.ndarray  # [S] steps drawn
    seg_sum: np.ndarray  # [S] Σ log D
    seg_sumsq: np.ndarray  # [S] Σ (log D)²
    queue_steps: np.ndarray  # [] steps starting queued
    queue_exits: np.ndarray  # []
    light_arrivals: np.ndarray  # [I] approaches decided (red or green)
    light_reds: np.ndarray  # [I] of which red
    light_waits: np.ndarray  # [I] red waits (including approaches started part-way)
    light_sum: np.ndarray  # [I] Σ log R over the waits
    light_sumsq: np.ndarray  # [I]
    q_sum: np.ndarray  # [I] Σ log Q over the reds
    q_sumsq: np.ndarray  # [I]
    w_sum: np.ndarray  # [I] Σ W over the reds (diagnostic: the Q–W correlation)
    w_sumsq: np.ndarray  # [I]
    qw_sum: np.ndarray  # [I] Σ W log Q
    stop_arrivals: np.ndarray  # [J]
    stop_early: np.ndarray  # [J] arrivals before the scheduled departure (informative for p_hold)
    stop_dwells: np.ndarray  # [J]
    stop_holds: np.ndarray  # [J]
    stop_sum: np.ndarray  # [J] Σ log dwell
    stop_sumsq: np.ndarray  # [J]
    obs_n: np.ndarray  # []
    obs_outliers: np.ndarray  # []
    obs_sumsq: np.ndarray  # [] Σ λ (y - x)² over the fresh non-outliers (λ = 1 for normal errors)
    held_still_n: np.ndarray  # [] pings after a trip's first with the path not moved since the previous (held fixes)
    held_still_rep: np.ndarray  # [] of which repeats
    held_moved_n: np.ndarray  # [] pings after a trip's first with the path moved since the previous
    held_moved_rep: np.ndarray  # [] of which repeats
    # The step law's cells: (speed segment, acceleration index 0 (none) or 1 + a, time-of-day bin, regime).
    step_cell_n: np.ndarray  # [S, K + 1, H, C] steps drawn
    step_cell_sum: np.ndarray  # [S, K + 1, H, C] Σ log D
    regime_visits: np.ndarray  # [S] regime draws (regimes on; else 0)
    regime_slow: np.ndarray  # [S] of which slow
    # Early-aware stops: of the dwells, those of arrivals before the scheduled departure.
    stop_dwells_early: np.ndarray  # [J]
    stop_sum_early: np.ndarray  # [J]
    stop_sumsq_early: np.ndarray  # [J]
    # The persistent speed parts (zero when off).
    trip_n: np.ndarray = field(default_factory=lambda: np.zeros(()))  # [] trips with a speed factor u
    trip_sumsq: np.ndarray = field(default_factory=lambda: np.zeros(()))  # [] Σ u²
    ar_n0: np.ndarray = field(default_factory=lambda: np.zeros(()))  # [] trips with an AR(1) deviation (z_0's)
    ar_s0: np.ndarray = field(default_factory=lambda: np.zeros(()))  # [] Σ z_0²
    ar_n: np.ndarray = field(default_factory=lambda: np.zeros(()))  # [] transitions z_{t-1} → z_t
    ar_s00: np.ndarray = field(default_factory=lambda: np.zeros(()))  # [] Σ z_{t-1}²
    ar_s11: np.ndarray = field(default_factory=lambda: np.zeros(()))  # [] Σ z_t²
    ar_s01: np.ndarray = field(default_factory=lambda: np.zeros(()))  # [] Σ z_{t-1} z_t

    @property
    def acc_n(self) -> np.ndarray:
        """`[S, K]`: steps drawn `a = 0 … K - 1` steps after a standstill (acceleration)."""
        return np.asarray(self.step_cell_n)[:, 1:].sum((2, 3))

    @property
    def acc_sum(self) -> np.ndarray:
        """`[S, K]`: their Σ log D."""
        return np.asarray(self.step_cell_sum)[:, 1:].sum((2, 3))

    def blend(self, new: "SuffStats", gamma: float) -> "SuffStats":
        """`(1 - gamma) self + gamma new` (the SAEM update)."""
        return SuffStats(**{f.name: (1 - gamma) * getattr(self, f.name) + gamma * getattr(new, f.name)
                            for f in fields(self)})


@dataclass(frozen=True)
class Prior:
    """Pseudo-counts: `weight` pseudo-observations at these values."""

    weight: float = 1.0
    seg_mu: float = math.log(30.0)  # ~20 mph
    seg_sigma: float = 0.5
    seg_queue: float = 0.05
    queue_exit: float = 0.3
    p: float = 0.5  # P(red), P(stop), P(hold)
    red_log_mean: float = math.log(60.0)
    red_tau: float = 0.3
    red_q_log_mean: float = math.log(100.0)
    red_q_sigma: float = 0.7
    dwell_mu: float = math.log(15.0)
    dwell_sigma: float = 0.7
    sigma_ft: float = 20.0
    outlier: float = 0.01
    #: Pseudo-observations for σ (an inverse-gamma prior on σ² centred on
    #: `sigma_ft`, as the MAP's pseudo-residuals); None: `weight`.
    sigma_weight: float | None = None
    held_still: float = 0.5
    held_moved: float = 0.01
    regime_p: float = 0.2  # P(slow) per segment visit
    regime_shift: float = math.log(0.5)  # one pseudo-observation's worth (in precision 1 / 0.5²)
    regime_shift_sd: float = 0.5
    tod_sd: float = 0.3  # time-of-day offsets ~ N(0, 0.3), weight 1 in precision (unvisited bins stay at 0)
    accel_sd: float | None = None  # acceleration factors ~ N(0, this) (weight 1 in precision); None: seg_sigma's
    speed_trip_tau: float = 0.2  # (the persistent speed parts, when on)
    speed_ar_tau: float = 0.2


@dataclass(frozen=True)
class SpeedPrior:
    """Hierarchical shrinkage of the segments' step laws (E030, variant a):
    `(seg_mu[s], seg_sigma[s]²) ~ Normal-scaled-inverse-χ²(m0, κ0, ν0, s0²)`
    shared by the segments, the hyperparameters estimated from the
    statistics in every M-step by maximising the segments' marginal
    likelihood (empirical Bayes), and each segment's law set to its
    posterior mode given them (MAP). `nu0` / `kappa0` fix those strengths
    instead of estimating them (in pseudo-steps)."""

    nu0: float | None = None
    kappa0: float | None = None


def sample_table(tb: ModelTables, el: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                 rng: np.random.Generator, early: np.ndarray | None = None) -> np.ndarray:
    """Draw `N` in `[lo, hi]` from each element `el`'s wait table (`tb.sge`, `P(N >= n)`; `tb.sge_early`
    where `early`)."""
    nmax = tb.nmax
    lo = np.clip(lo, 0, nmax)
    hi = np.maximum(np.clip(hi, 0, nmax), lo)
    use_early = np.zeros(lo.shape, dtype=bool) if early is None else np.asarray(early, dtype=bool)
    sge = np.where(use_early[:, None], tb.sge_early[el], tb.sge[el]) if use_early.any() else tb.sge[el]
    rows = np.arange(len(lo))
    top, bottom = sge[rows, lo], sge[rows, hi + 1]
    v = bottom + rng.random(lo.shape) * (top - bottom)
    n = np.zeros(lo.shape, dtype=np.int64)
    for e in np.unique(el):  # P(N >= n) is non-increasing: N = #{n: P(N >= n) >= v} - 1
        for ea in (False, True):
            i = np.flatnonzero((el == e) & (use_early == ea))
            if len(i):
                n[i] = np.searchsorted(-(tb.sge_early if ea else tb.sge)[e], -v[i], side="right") - 1
    return np.minimum(np.maximum(n, lo), hi)


def sample_red_time(n: np.ndarray, m: np.ndarray, tau: float, rng: np.random.Generator,
                    rounds: int = 200) -> np.ndarray:
    """`log R | floor(W) = n` with `W | R ~ Uniform(0, R)`, `log R ~ Normal(m, tau)`.

    The posterior is `∝ LN(R; m, τ) (R - n) / R` on `(n, n + 1)` and
    `∝ LN(R; m, τ) / R` beyond; with `LN(m)/R = c LN(m - τ²)`, the second
    part is a truncated log-normal and the first one by rejection from it."""
    nf = n.astype(float)
    c = np.exp(-m + tau**2 / 2)
    m2 = m - tau**2
    part_a = np.maximum(lognormal_cdf_diff(nf, nf + 1, m, tau) - nf * c * lognormal_cdf_diff(nf, nf + 1, m2, tau), 0.0)
    part_b = c * ndtr(-(np.log(nf + 1) - m2) / tau)
    in_a = rng.random(m.shape) * (part_a + part_b) < part_a
    log_r = truncnorm(m2, tau, np.log(nf + 1), np.full(m.shape, math.inf), rng)
    pending = in_a.copy()
    with np.errstate(divide="ignore"):
        log_n = np.log(nf)
    for _ in range(rounds):
        idx = np.flatnonzero(pending)
        if not len(idx):
            break
        prop = truncnorm(m2[idx], tau, log_n[idx], np.log(nf[idx] + 1), rng)
        accept = rng.random(len(idx)) < (np.exp(prop) - nf[idx])
        log_r[idx[accept]] = prop[accept]
        pending[idx[accept]] = False
    log_r[pending] = np.log(nf[pending] + 1)  # rejection ran out (vanishingly rare): R at the top of (n, n + 1)
    return log_r


@dataclass(frozen=True)
class StepLengths:
    """Every step of a batch of paths (`[T, B]`, step `t` at row `t - 1`):
    which drew a length, of which speed segment, its log length `log_d`
    (exact, or drawn where it ended at an element or the end), the step law's
    optional parts (acceleration index, time-of-day bin, regime, and their
    shift `part` of the mean) and the persistent speed shift `u + z_t`. A
    step's law is `log D ~ N(seg_mu[seg] + part + shift, seg_sigma[seg])`."""

    free: np.ndarray  # started free to move (moving, or departing an episode)
    queued: np.ndarray  # started queued
    stay: np.ndarray  # queued in this step (entered or stayed)
    seg: np.ndarray  # speed segment
    drew: np.ndarray  # drew a length
    entered: np.ndarray  # reached an element and began an episode there
    log_d: np.ndarray  # log D where `drew`
    shift: np.ndarray  # u + z_t
    acc_ix: np.ndarray  # index a after the last standstill (-1: none, or acceleration off)
    h_step: np.ndarray  # time-of-day bin (0 with the offsets off)
    c_prev: np.ndarray  # the regime the step started in (0 with regimes off)
    part: np.ndarray  # accel_log_factor[a] + tod_offset[h] + c regime_shift


def speed_state(path: State) -> tuple[np.ndarray, np.ndarray]:
    """The path's `u` and `z` (`[T + 1, B]`; zeros for the parts it doesn't carry)."""
    zero = np.zeros(np.shape(path.x))
    return (zero if path.u is None else np.asarray(path.u, dtype=float),
            zero if path.z is None else np.asarray(path.z, dtype=float))


def step_lengths(tb: ModelTables, path: State, batch: TripBatch, rng: np.random.Generator) -> StepLengths:
    """`StepLengths` of the paths at the tables' parameters (censored log
    lengths drawn from the log-normal around the step's full mean, truncated to reach)."""
    p = tb.params
    n_seg = tb.layout.n_segments
    x, k, mode, entry = (np.asarray(f) for f in (path.x, path.k, path.mode, path.entry))
    k = k.astype(np.int64)
    n_steps = x.shape[0] - 1
    steps = np.arange(1, n_steps + 1)[:, None]
    t_index = np.broadcast_to(steps, (n_steps, x.shape[1]))
    valid = steps <= batch.last[None]
    px, pk, pmode = x[:-1], k[:-1], mode[:-1]
    cx, ck, cmode, centry = x[1:], k[1:], mode[1:], entry[1:]
    u, z = speed_state(path)
    shift = u[1:] + z[1:]
    cont = (pmode == AT) & (cmode == AT) & (centry == entry[:-1]) & (ck == pk)
    departed = (pmode == AT) & ~cont
    free = valid & ((pmode == MOVE) | departed)
    queued = valid & (pmode == QUEUE)
    stay = (cmode == QUEUE) & (cx == px)
    seg = np.clip(tb.law(px, pk), 0, n_seg - 1)
    # The step law's optional parts: each step's acceleration index (-1: none), time-of-day bin and regime.
    n_acc = p.n_accel
    acc_ix = np.full(px.shape, -1, dtype=np.int64)
    part = np.zeros(px.shape)
    if n_acc:
        start = np.where(departed | (pmode == QUEUE), t_index, np.where(pmode == MOVE, entry[:-1], -1))
        a_all = t_index - start
        acc_ix = np.where((start >= 0) & (a_all < n_acc), a_all, -1)
        part = part + np.where(acc_ix >= 0, np.asarray(p.accel_log_factor, dtype=float)[np.maximum(acc_ix, 0)], 0.0)
    c_prev = np.zeros(px.shape, dtype=np.int64)
    if p.regime_p is not None and path.regime is not None:
        c_prev = np.asarray(path.regime)[:-1].astype(np.int64)
        part = part + float(p.regime_shift) * c_prev
    h_step = np.zeros(px.shape, dtype=np.int64)
    if p.tod_offset is not None:
        h_step = tod_bin(batch.tod_codes[None, :], t_index).astype(np.int64)
        part = part + np.asarray(p.tod_offset, dtype=float)[h_step]
    step_mean = np.asarray(p.seg_mu, dtype=float)[seg] + part + shift
    # Step lengths: exact when the step ended moving, else truncated to reach the element or the end.
    drew = (free | queued) & ~stay
    entered = (cmode == AT) & (centry == steps)
    exact = drew & (cmode == MOVE)
    cens_el = drew & entered
    censored_step = cens_el | (drew & (cmode == DONE))
    log_d = np.zeros_like(px)
    # A step so short it doesn't change x in float64 (only with absurdly wide step laws) is
    # censored above, at the spacing of floats at x: log D is drawn below that, not log(0).
    unresolved = exact & (cx <= px)
    exact &= ~unresolved
    log_d[exact] = np.log((cx - px)[exact])
    if unresolved.any():
        su = seg[unresolved]
        hi = np.log(np.maximum(np.spacing(np.abs(px[unresolved])), 1e-300))
        log_d[unresolved] = truncnorm(step_mean[unresolved], np.asarray(p.seg_sigma)[su],
                                      np.full(len(hi), -math.inf), hi, rng)
    if censored_step.any():
        target = np.where(cens_el, cx, tb.length)
        gap = (target - px)[censored_step]
        sc = seg[censored_step]
        with np.errstate(divide="ignore"):
            lo = np.where(gap > 0, np.log(np.maximum(gap, 1e-300)), -math.inf)
        log_d[censored_step] = truncnorm(step_mean[censored_step], np.asarray(p.seg_sigma)[sc], lo,
                                         np.full(len(gap), math.inf), rng)
    return StepLengths(free, queued, stay, seg, drew, entered, log_d, shift, acc_ix, h_step, c_prev, part)


def draw_trip_speed(tb: ModelTables, path: State, batch: TripBatch, rng: np.random.Generator) -> np.ndarray:
    """`[B]` draws of each trip's log speed factor `u` given its path (an
    exact Gibbs step): its steps' log lengths `log D ~ Normal(seg_mu + part +
    u + z_t, seg_sigma)` (the censored ones drawn first at the path's current
    `u`; `part` the step law's other parts) and the prior `u ~ Normal(0,
    speed_trip_tau²)` make it normal."""
    p = tb.params
    st = step_lengths(tb, path, batch, rng)
    _, z = speed_state(path)
    mu, sd = np.asarray(p.seg_mu, dtype=float)[st.seg], np.asarray(p.seg_sigma, dtype=float)[st.seg]
    prec_step = np.where(st.drew, 1 / sd**2, 0.0)
    resid = np.where(st.drew, st.log_d - mu - st.part - z[1:], 0.0)
    prec = 1 / float(p.speed_trip_tau) ** 2 + prec_step.sum(0)
    mean = (resid * prec_step).sum(0) / prec
    return mean + rng.standard_normal(len(mean)) / np.sqrt(prec)


def draw_ar_speed(tb: ModelTables, path: State, batch: TripBatch, rng: np.random.Generator) -> np.ndarray:
    """`[T + 1, B]` draws of each trip's AR(1) deviation path `z` given its
    path (an exact Gibbs step, forward filtering and backward sampling): given
    the steps' log lengths (the censored ones drawn first at the path's current
    `u` and `z`), `log D_t - seg_mu - part - u ~ Normal(z_t, seg_sigma²)` at
    the steps that drew one, and `z` is a linear Gaussian state-space model. The
    conditional filter samples `z` jointly with the positions, but with ρ near 1
    a reference's `z` is compatible with few particles' and freezes (E027);
    this redraws it whole."""
    p = tb.params
    rho, tau = float(p.speed_ar_rho), float(p.speed_ar_tau)
    q = tau**2 * max(1 - rho**2, 1e-12)
    st = step_lengths(tb, path, batch, rng)
    u, _ = speed_state(path)
    mu, sd = np.asarray(p.seg_mu, dtype=float)[st.seg], np.asarray(p.seg_sigma, dtype=float)[st.seg]
    y = st.log_d - mu - st.part - u[1:]  # [T, B]
    r = sd**2
    n_steps, b_size = y.shape
    m = np.zeros((n_steps + 1, b_size))
    v = np.zeros((n_steps + 1, b_size))
    m[0], v[0] = 0.0, tau**2
    for t in range(1, n_steps + 1):
        mp, vp = rho * m[t - 1], rho**2 * v[t - 1] + q
        obs = st.drew[t - 1]
        k = np.where(obs, vp / (vp + r[t - 1]), 0.0)
        m[t] = mp + k * np.where(obs, y[t - 1] - mp, 0.0)
        v[t] = (1 - k) * vp
    z = np.zeros((n_steps + 1, b_size))
    z[-1] = m[-1] + np.sqrt(v[-1]) * rng.standard_normal(b_size)
    for t in range(n_steps - 1, -1, -1):
        j = v[t] * rho / (rho**2 * v[t] + q)
        z[t] = m[t] + j * (z[t + 1] - rho * m[t]) + np.sqrt(np.maximum(v[t] * (1 - j * rho), 0.0)) \
            * rng.standard_normal(b_size)
    return z


def with_ar_speed(path: State, z: np.ndarray) -> State:
    """The path with the AR(1) deviation `z` (`[T + 1, B]`)."""
    return replace(path, z=np.asarray(z, dtype=float).copy())  # pyrefly: ignore[bad-argument-type]


def with_trip_speed(path: State, u: np.ndarray) -> State:
    """The path with each trip's `u` (`[B]`) at every step."""
    full = np.broadcast_to(np.asarray(u, dtype=float)[None], np.shape(path.x)).copy()
    return replace(path, u=full)  # pyrefly: ignore[bad-argument-type]  (a host path holds numpy arrays)


def path_statistics(tb: ModelTables, path: State, batch: TripBatch, departure: np.ndarray, censored: np.ndarray,
                    rng: np.random.Generator) -> SuffStats:
    """The sufficient statistics of a batch of paths (`[T + 1, B]`, numpy),
    with the Gibbs draws above at the tables' parameters. `departure` and
    `censored` (`[T + 1, B]`, `model.RefAux`) are each step's episode in
    progress's last step, and whether that lasts to the trip's last step."""
    p = tb.params
    n_el = tb.n_el
    n_seg = tb.layout.n_segments  # speed segments
    n_lights, n_stops = len(p.p_red), len(p.p_stop)
    x, k, mode, kind, entry = (np.asarray(f) for f in (path.x, path.k, path.mode, path.kind, path.entry))
    k = k.astype(np.int64)
    n_steps = x.shape[0] - 1
    steps = np.arange(1, n_steps + 1)[:, None]
    valid = steps <= batch.last[None]
    px, pk, pmode = x[:-1], k[:-1], mode[:-1]
    cx, ck, cmode, ckind, centry = x[1:], k[1:], mode[1:], kind[1:], entry[1:]
    b_index = np.broadcast_to(np.arange(batch.size)[None], (n_steps, batch.size))
    t_index = np.broadcast_to(steps, (n_steps, batch.size))

    sl = step_lengths(tb, path, batch, rng)
    free, queued, stay, seg, drew, entered = sl.free, sl.queued, sl.stay, sl.seg, sl.drew, sl.entered
    # The step law's optional parts: the cells of each step (acceleration index, time-of-day bin, regime).
    acc_ix, h_step, c_prev = sl.acc_ix, sl.h_step, sl.c_prev
    regimes = p.regime_p is not None
    n_a, n_c = p.n_accel + 1, 2 if regimes else 1
    n_h = 1 if p.tod_offset is None else len(p.tod_offset)
    reg_path = np.zeros(x.shape, dtype=np.int64) if (not regimes or path.regime is None) else \
        np.asarray(path.regime).astype(np.int64)
    # A trip started part-way along a light's approach: that approach's outcome is left out.
    k0, x0 = k[0], x[0]
    partial = (mode[0] == MOVE) & (k0 < n_el) & (x0 != tb.prev_pos[k0])
    if n_el:
        partial &= tb.is_light[np.clip(k0, 0, n_el - 1)]
    first_light = np.where(partial, k0, -1)

    def count(index: np.ndarray, weights: np.ndarray, size: int) -> np.ndarray:
        return np.bincount(index.reshape(-1), weights.reshape(-1).astype(float), minlength=size)

    seg_decisions = count(seg, free, n_seg)
    seg_entries = count(seg, free & stay, n_seg)
    queue_steps = float(queued.sum())
    queue_exits = float((queued & ~stay).sum())

    # The segments' step laws, from the residuals of the persistent speed state (the cells model the other parts).
    log_d = sl.log_d - sl.shift
    seg_n = count(seg, drew, n_seg)
    seg_sum = count(seg[drew], log_d[drew], n_seg)
    seg_sumsq = count(seg[drew], log_d[drew] ** 2, n_seg)
    cell = ((seg * n_a + acc_ix + 1) * n_h + h_step) * n_c + c_prev
    size = n_seg * n_a * n_h * n_c
    step_cell_n = count(cell, drew, size).reshape(n_seg, n_a, n_h, n_c)
    step_cell_sum = count(cell[drew], log_d[drew], size).reshape(n_seg, n_a, n_h, n_c)
    regime_visits, regime_slow = np.zeros(n_seg), np.zeros(n_seg)
    if regimes:
        law0 = np.clip(tb.law(x[0], k[0]), 0, n_seg - 1)
        regime_visits += np.bincount(law0, minlength=n_seg)
        regime_slow += np.bincount(law0, (reg_path[0] == 1).astype(float), minlength=n_seg)
        claw = np.clip(tb.law(cx, ck), 0, n_seg - 1)
        drawn = valid & (claw != seg) & (cmode != DONE)
        regime_visits += count(claw, drawn, n_seg)
        regime_slow += count(claw, drawn & (reg_path[1:] == 1), n_seg)

    # Elements passed (reached without waiting) in each step.
    k_end = ck - entered.astype(np.int64)
    n_pass = np.maximum(np.where(drew, k_end - pk, 0), 0).reshape(-1)
    rep = np.repeat(np.arange(n_pass.size), n_pass)
    offset = np.arange(rep.size) - np.repeat(np.cumsum(n_pass) - n_pass, n_pass)
    pass_el = pk.reshape(-1)[rep] + offset
    pass_t = t_index.reshape(-1)[rep]
    pass_b = b_index.reshape(-1)[rep]
    sched_e = tb.sched_elements(batch.sched)
    light_arrivals, light_reds, light_waits, light_sum, light_sumsq, q_sum, q_sumsq, w_sum, w_sumsq, qw_sum = (
        np.zeros(n_lights) for _ in range(10))
    stop_arrivals, stop_early, stop_dwells, stop_holds, stop_sum, stop_sumsq = (np.zeros(n_stops) for _ in range(6))
    stop_dwells_early, stop_sum_early, stop_sumsq_early = (np.zeros(n_stops) for _ in range(3))
    if pass_el.size:
        is_l = tb.is_light[pass_el]
        ki = tb.kidx[pass_el]
        counted = is_l & (pass_el != first_light[pass_b])
        np.add.at(light_arrivals, ki[counted], 1.0)
        sk = ki[~is_l]
        early = pass_t[~is_l] < sched_e[pass_b[~is_l], pass_el[~is_l]]
        np.add.at(stop_arrivals, sk, 1.0)
        np.add.at(stop_early, sk, early.astype(float))
        # Late passes: the hold choice made no difference, so it's a draw from the prior.
        hold = ~early & (rng.random(sk.size) < tb.p_hold_e[pass_el[~is_l]])
        np.add.at(stop_holds, sk, hold.astype(float))

    # Episodes: the kind fixes the choices; their lengths give R and the dwell.
    ent = entered & valid  # (START episodes begin at step 0, so never here)
    if ent.any():
        f_el = (ck - 1)[ent]
        ekind = ckind[ent]
        a = t_index[ent]
        bb = b_index[ent]
        dep = departure[1:][ent]
        cens = censored[1:][ent]
        last = batch.last[bb]
        ki = tb.kidx[f_el]
        sched = sched_e[bb, f_el]
        exact_n = dep - a
        is_l = ekind == LIGHT
        # N: exact, or a draw where the departure doesn't fix it.
        lo = np.where(cens, last - a, exact_n)
        hi = np.where(cens, tb.nmax, exact_n)
        held_end = (ekind == DWELL_HOLD) & ~cens & (dep == sched)
        lo = np.where(held_end, 0, lo)
        hi = np.where(held_end, sched - a, hi)
        lo = np.where((ekind == DWELL_HOLD) & cens & (sched >= last), 0, lo)
        early_ep = ~is_l & (a < sched)  # reached a stop before its scheduled departure
        n_wait = sample_table(tb, f_el, lo, hi, rng, early_ep if p.early_dwell else None)
        if is_l.any():
            li = ki[is_l]
            nw = n_wait[is_l]
            log_r = sample_red_time(nw, np.asarray(p.red_log_mean, dtype=float)[li], float(p.red_tau), rng)
            np.add.at(light_waits, li, 1.0)
            np.add.at(light_sum, li, log_r)
            np.add.at(light_sumsq, li, log_r**2)
            # Where it waited: Q exactly, or from the tail where clipped at the previous element.
            fe = f_el[is_l]
            xs = cx[ent][is_l]
            gap = tb.pos[fe] - xs
            clipped = xs <= tb.prev_pos[fe]
            q_mu = tb.q_mu_e[fe]
            lo_q = np.log(np.maximum(gap, 1e-300))
            log_q = np.where(clipped, truncnorm(q_mu, float(p.red_q_sigma), lo_q, np.full(len(lo_q), math.inf), rng),
                             lo_q)
            nwf = nw.astype(float)
            w = nwf + rng.random(nw.shape) * (np.minimum(nwf + 1, np.exp(log_r)) - nwf)
            keep = fe != first_light[bb[is_l]]
            lk = li[keep]
            np.add.at(light_arrivals, lk, 1.0)
            np.add.at(light_reds, lk, 1.0)
            for acc, v in ((q_sum, log_q), (q_sumsq, log_q**2), (w_sum, w), (w_sumsq, w**2), (qw_sum, w * log_q)):
                np.add.at(acc, lk, v[keep])
        st = ~is_l
        if st.any():
            sk = ki[st]
            ks = ekind[st]
            np.add.at(stop_arrivals, sk, 1.0)
            np.add.at(stop_early, sk, (a[st] < sched[st]).astype(float))
            np.add.at(stop_holds, sk, ((ks == DWELL_HOLD) | (ks == HOLD)).astype(float))
            dw = (ks == DWELL) | (ks == DWELL_HOLD)
            np.add.at(stop_dwells, sk, dw.astype(float))
            if dw.any():
                nd = n_wait[st][dw].astype(float)
                ed = early_ep[st][dw]
                _, mu_e, sd_e = p.stop_arrays(True)
                mu = np.where(ed, np.asarray(mu_e, dtype=float)[sk[dw]], np.asarray(p.dwell_mu, dtype=float)[sk[dw]])
                sd = np.where(ed, np.asarray(sd_e, dtype=float)[sk[dw]], np.asarray(p.dwell_sigma, dtype=float)[sk[dw]])
                with np.errstate(divide="ignore"):
                    lo_l = np.where(nd > 0, np.log(np.maximum(nd, 1e-300)), -math.inf)
                log_dw = truncnorm(mu, sd, lo_l, np.log(nd + 1), rng)
                np.add.at(stop_sum, sk[dw], log_dw)
                np.add.at(stop_sumsq, sk[dw], log_dw**2)
                np.add.at(stop_dwells_early, sk[dw], ed.astype(float))
                np.add.at(stop_sum_early, sk[dw], np.where(ed, log_dw, 0.0))
                np.add.at(stop_sumsq_early, sk[dw], np.where(ed, log_dw**2, 0.0))

    # Observations: held fixes, then outlier labels (and t scales) of the fresh pings given the true position.
    held = np.zeros(4)
    fresh_mask = batch.mask
    if p.held:
        repeat = batch.repeats()
        for b in range(batch.size):
            ts = np.flatnonzero(batch.mask[b])
            if len(ts) < 2:
                continue
            still = x[ts[1:], b] == x[ts[:-1], b]
            rep_b = repeat[b, ts[1:]]
            held += [still.sum(), (still & rep_b).sum(), (~still).sum(), (~still & rep_b).sum()]
        fresh_mask = batch.mask & ~repeat
    mask = fresh_mask.T  # [T + 1, B]
    y = batch.y.T[mask]
    xo = x[mask]
    sigma, eps, nu = float(p.sigma_ft), float(p.outlier), float(p.obs_nu)
    z = (y - xo) / sigma
    if nu > 0:
        l_err = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(nu * math.pi)
                 - (nu + 1) / 2 * np.log1p(z * z / nu))
    else:
        l_err = -0.5 * z * z - 0.5 * LOG_2PI
    l_norm = math.log1p(-eps) + l_err - math.log(sigma)
    l_out = math.log(max(eps, 1e-300)) - math.log(tb.length)
    with np.errstate(over="ignore"):
        resp = 1.0 / (1.0 + np.exp(l_norm - l_out))
    out = rng.random(resp.shape) < resp
    lam = rng.gamma((nu + 1) / 2, 2 / (nu + z * z)) if nu > 0 else np.ones_like(z)
    # The persistent speed state.
    u, z = speed_state(path)
    speed: dict[str, np.ndarray] = {}
    if p.speed_trip:
        speed.update(trip_n=np.asarray(float(batch.size)), trip_sumsq=np.asarray(float((u[0] ** 2).sum())))
    if p.speed_ar:
        speed.update(ar_n0=np.asarray(float(batch.size)), ar_s0=np.asarray(float((z[0] ** 2).sum())),
                     ar_n=np.asarray(float(valid.sum())), ar_s00=np.asarray(float((z[:-1] ** 2)[valid].sum())),
                     ar_s11=np.asarray(float((z[1:] ** 2)[valid].sum())),
                     ar_s01=np.asarray(float((z[:-1] * z[1:])[valid].sum())))
    return SuffStats(
        seg_decisions, seg_entries, seg_n, seg_sum, seg_sumsq, np.asarray(queue_steps), np.asarray(queue_exits),
        light_arrivals, light_reds, light_waits, light_sum, light_sumsq, q_sum, q_sumsq, w_sum, w_sumsq, qw_sum,
        stop_arrivals, stop_early, stop_dwells, stop_holds, stop_sum, stop_sumsq,
        np.asarray(float(mask.sum())), np.asarray(float(out.sum())),
        np.asarray(float((lam * (y - xo) ** 2)[~out].sum())),
        held_still_n=np.asarray(float(held[0])), held_still_rep=np.asarray(float(held[1])),
        held_moved_n=np.asarray(float(held[2])), held_moved_rep=np.asarray(float(held[3])),
        step_cell_n=step_cell_n, step_cell_sum=step_cell_sum, regime_visits=regime_visits, regime_slow=regime_slow,
        stop_dwells_early=stop_dwells_early, stop_sum_early=stop_sum_early, stop_sumsq_early=stop_sumsq_early,
        **speed,
    )


def _normal_mle(n: np.ndarray, s: np.ndarray, ss: np.ndarray, mu0: float, sd0: float, w: float,
                floor: float) -> tuple[np.ndarray, np.ndarray]:
    mu = (s + w * mu0) / (n + w)
    var = (ss - 2 * mu * s + n * mu**2 + w * sd0**2) / (n + w)
    return mu, np.sqrt(np.maximum(var, floor**2))


def step_law_mstep(st: SuffStats, prior: Prior, use_tod: bool, regimes: bool, iters: int = 500,
                   tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, float]:
    """`seg_mu`, `seg_sigma`, `accel_log_factor`, `tod_offset`, `regime_shift`
    maximising the complete-data log-likelihood of the steps, `log D ~
    N(seg_mu[s] + acc[a] + tod_offset[h] + c shift, seg_sigma[s])` (the parts
    that are on: acceleration if `step_cell_n` has K > 0 acceleration cells),
    plus the priors: each segment's `prior.weight` pseudo-observations (a
    normal-scaled-inverse-χ² prior: `w (seg_mu - prior.seg_mu)² + w
    prior.seg_sigma²` in its squares), and `acc[a] ~ N(0, accel_sd)`,
    `tod_offset[h] ~ N(0, tod_sd)`, `shift ~ N(prior shift, its sd)`, each with
    weight `w` in precision. Given the spreads, the means solve one linear
    system (the normal equations of all of them together); the spreads then
    follow in closed form; the two alternate until the means change by less
    than `tol` (at most `iters` rounds): coordinate ascent on a concave
    problem in the means for given spreads, so it ends at a stationary point
    (`step_law_objective`'s gradient is 0 there; tested)."""
    w = prior.weight
    n, sm = np.asarray(st.step_cell_n, dtype=float), np.asarray(st.step_cell_sum, dtype=float)
    ss = np.asarray(st.seg_sumsq, dtype=float)
    n_seg, n_a, n_h, n_c = n.shape
    n_k = n_a - 1
    n_s = n.sum((1, 2, 3))
    hh = n_h if use_tod else 0
    rr = 1 if regimes else 0
    o_acc, o_tod, o_reg = n_seg, n_seg + n_k, n_seg + n_k + hh
    size = o_reg + rr
    acc_sd = prior.seg_sigma if prior.accel_sd is None else prior.accel_sd
    var = np.full(n_seg, prior.seg_sigma**2)
    mu = np.full(n_seg, prior.seg_mu)
    acc, tod, shift = np.zeros(n_k), np.zeros(n_h), (prior.regime_shift if regimes else 0.0)
    seg = np.arange(n_seg)
    for _ in range(iters):
        prec = 1.0 / var
        nw, mw = n * prec[:, None, None, None], sm * prec[:, None, None, None]
        a = np.zeros((size, size))
        b = np.zeros(size)
        a[seg, seg] = (n_s + w) * prec
        b[:n_seg] = mw.sum((1, 2, 3)) + w * prior.seg_mu * prec
        ai = o_acc + np.arange(n_k)
        if n_k:
            n_sa = nw[:, 1:].sum((2, 3))  # [S, K]
            a[:n_seg, ai] = n_sa
            a[ai, :n_seg] = n_sa.T
            a[ai, ai] = n_sa.sum(0) + w / acc_sd**2
            b[ai] = mw[:, 1:].sum((0, 2, 3))
        hi = o_tod + np.arange(n_h)
        if use_tod:
            n_sh = nw.sum((1, 3))  # [S, H]
            a[:n_seg, hi] = n_sh
            a[hi, :n_seg] = n_sh.T
            a[hi, hi] = n_sh.sum(0) + w / prior.tod_sd**2
            b[hi] = mw.sum((0, 1, 3))
            if n_k:
                n_ah = nw[:, 1:].sum((0, 3))  # [K, H]
                a[np.ix_(ai, hi)] = n_ah
                a[np.ix_(hi, ai)] = n_ah.T
        if regimes:
            ri = o_reg
            slow = nw[..., 1]  # [S, A, H]
            a[:n_seg, ri] = a[ri, :n_seg] = slow.sum((1, 2))
            a[ri, ri] = slow.sum() + w / prior.regime_shift_sd**2
            b[ri] = mw[..., 1].sum() + w * prior.regime_shift / prior.regime_shift_sd**2
            if n_k:
                a[ai, ri] = a[ri, ai] = slow[:, 1:].sum((0, 2))
            if use_tod:
                a[hi, ri] = a[ri, hi] = slow.sum((0, 1))
        sol = np.linalg.solve(a, b)
        change = np.abs(sol[:n_seg] - mu).max()
        mu = sol[:n_seg]
        if n_k:
            new_acc = sol[ai]
            change = max(change, float(np.abs(new_acc - acc).max()))
            acc = new_acc
        if use_tod:
            new_tod = sol[hi]
            change = max(change, float(np.abs(new_tod - tod).max()))
            tod = new_tod
        if regimes:
            change = max(change, abs(float(sol[o_reg]) - shift))
            shift = float(sol[o_reg])
        var = _step_law_var(n, sm, ss, mu, acc, tod, shift, prior)
        if change < tol:
            break
    return mu, np.sqrt(var), acc, (tod if use_tod else None), shift


def _cell_means(n_a: int, n_h: int, n_c: int, mu: np.ndarray, acc: np.ndarray, tod: np.ndarray,
                shift: float) -> np.ndarray:
    """`[S, A, H, C]`: each cell's mean log step."""
    acc_full = np.concatenate([[0.0], acc]) if len(acc) else np.zeros(1)
    tod_full = tod if len(tod) == n_h else np.zeros(n_h)
    return (mu[:, None, None, None] + acc_full[None, :n_a, None, None] + tod_full[None, None, :, None]
            + shift * np.arange(n_c, dtype=float)[None, None, None, :])


def _step_law_var(n: np.ndarray, sm: np.ndarray, ss: np.ndarray, mu: np.ndarray, acc: np.ndarray, tod: np.ndarray,
                  shift: float, prior: Prior) -> np.ndarray:
    """Each segment's step variance given the means (closed form, floored at 0.02²)."""
    w = prior.weight
    m = _cell_means(n.shape[1], n.shape[2], n.shape[3], mu, acc, tod, shift)
    rss = ss - 2 * (m * sm).sum((1, 2, 3)) + (n * m**2).sum((1, 2, 3))
    return np.maximum((rss + w * (mu - prior.seg_mu) ** 2 + w * prior.seg_sigma**2) / (n.sum((1, 2, 3)) + w), 0.02**2)


def step_law_objective(st: SuffStats, prior: Prior, mu: np.ndarray, log_sigma: np.ndarray, acc: np.ndarray,
                       tod: np.ndarray, shift: float, use_tod: bool, regimes: bool) -> float:
    """The function `step_law_mstep` maximises (up to a constant), for checks."""
    w = prior.weight
    n, sm = np.asarray(st.step_cell_n, dtype=float), np.asarray(st.step_cell_sum, dtype=float)
    ss = np.asarray(st.seg_sumsq, dtype=float)
    var = np.exp(2 * log_sigma)
    m = _cell_means(n.shape[1], n.shape[2], n.shape[3], mu, acc, tod if use_tod else np.zeros(0),
                    shift if regimes else 0.0)
    rss = ss - 2 * (m * sm).sum((1, 2, 3)) + (n * m**2).sum((1, 2, 3))
    out = -0.5 * ((rss + w * (mu - prior.seg_mu) ** 2 + w * prior.seg_sigma**2) / var).sum() \
        - 0.5 * ((n.sum((1, 2, 3)) + w) * np.log(var)).sum()
    acc_sd = prior.seg_sigma if prior.accel_sd is None else prior.accel_sd
    out -= 0.5 * w * (acc**2).sum() / acc_sd**2
    if use_tod:
        out -= 0.5 * w * (tod**2).sum() / prior.tod_sd**2
    if regimes:
        out -= 0.5 * w * (shift - prior.regime_shift) ** 2 / prior.regime_shift_sd**2
    return float(out)


def _shrunk_step_law(n: np.ndarray, s: np.ndarray, ss: np.ndarray, sp: SpeedPrior
                     ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Variant (a): the segments' step laws shrunk to shared hyperparameters.
    `(μ_s, σ_s²) ~ NIχ²(m0, κ0, ν0, s0²)`; the hyperparameters maximise
    `Σ_s log p(steps_s)` (the conjugate marginal likelihood, closed form in
    each segment's count, mean and sum of squared deviations) unless fixed in
    `sp`; each segment then takes its posterior mode (`μ_s = (κ0 m0 + n x̄) /
    κn`, `σ_s² = νn sn² / (νn + 3)`). Returns them and the hyperparameters."""
    from scipy.optimize import minimize
    from scipy.special import gammaln

    n = np.asarray(n, dtype=float)
    ok = n > 1
    xbar = np.where(n > 0, s / np.maximum(n, 1e-300), 0.0)
    dev = np.maximum(ss - n * xbar**2, 0.0)

    def parts(theta: np.ndarray) -> tuple[float, float, float, float]:
        m0, lk, lnu, ls2 = theta
        k0 = math.exp(lk) if sp.kappa0 is None else sp.kappa0
        nu0 = math.exp(lnu) if sp.nu0 is None else sp.nu0
        return m0, k0, nu0, math.exp(ls2)

    def neg(theta: np.ndarray) -> float:
        m0, k0, nu0, s2 = parts(theta)
        nn, xb, d = n[ok], xbar[ok], dev[ok]
        kn, nun = k0 + nn, nu0 + nn
        nus = nu0 * s2 + d + k0 * nn / kn * (xb - m0) ** 2
        ll = (gammaln(nun / 2) - gammaln(nu0 / 2) + 0.5 * np.log(k0 / kn) + nu0 / 2 * math.log(nu0 * s2)
              - nun / 2 * np.log(nus) - nn / 2 * math.log(math.pi))
        return -float(ll.sum())

    v = dev[ok] / np.maximum(n[ok] - 1, 1)
    x0 = np.array([float(np.average(xbar[ok], weights=n[ok])) if ok.any() else math.log(30.0), 0.0,
                   math.log(4.0), math.log(float(np.median(v)) if ok.any() else 0.25)])
    res = minimize(neg, x0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
    m0, k0, nu0, s2 = parts(res.x)
    kn, nun = k0 + n, nu0 + n
    mu = (k0 * m0 + n * xbar) / kn
    nus = nu0 * s2 + dev + k0 * n / kn * (xbar - m0) ** 2
    var = np.maximum(nus / (nun + 3), 0.02**2)
    return mu, np.sqrt(var), {"m0": m0, "kappa0": k0, "nu0": nu0, "s0": math.sqrt(s2)}


def m_step(st: SuffStats, prior: Prior = Prior(), fixed_sigma_ft: float | None = None, *,
           obs_nu: float = 0.0, early_dwell: bool = False, speed_prior: SpeedPrior | None = None) -> ParticleParams:
    """The closed-form complete-data MLE from (averaged) statistics, with
    `prior.weight` pseudo-observations at the prior's values (`sigma_weight`
    for σ). With `fixed_sigma_ft`, the observation noise σ is held there (not
    estimated); everything else, the outlier share included, is fitted as
    usual. `obs_nu` (fixed, not fitted) is carried into the result: the
    statistics must have been drawn with the same value. Held fixes are on in
    the result when the statistics have counted any (`held_*_n`). The step
    law's optional parts (acceleration, time-of-day offsets, regimes) are
    fitted jointly with the segments' laws (`step_law_mstep`) when the
    statistics have their cells; `speed_prior` shrinks the step laws
    hierarchically instead of the pseudo-observation (with every part off
    only). With `early_dwell`, early arrivals' P(dwell) and dwell law
    separately from late ones'."""
    w = prior.weight
    cells = np.shape(st.step_cell_n)
    n_a, n_h, n_c = cells[1:] if len(cells) == 4 else (1, 1, 1)  # (statistics built by hand: no parts)
    use_tod, regimes = n_h > 1, n_c > 1

    def prop(k: np.ndarray, n: np.ndarray, p0: float) -> np.ndarray:
        return (k + w * p0) / (n + w)

    accel = np.zeros(0)
    tod_offset, regime_p, regime_shift = None, None, 0.0
    if n_a > 1 or use_tod or regimes:
        if speed_prior is not None:
            raise ValueError("the step-law shrinkage isn't implemented with the step law's optional parts")
        seg_mu, seg_sigma, accel, tod_offset, regime_shift = step_law_mstep(st, prior, use_tod, regimes)
        if regimes:
            regime_p = prop(st.regime_slow, st.regime_visits, prior.regime_p)
    elif speed_prior is not None:
        seg_mu, seg_sigma, _ = _shrunk_step_law(st.seg_n, st.seg_sum, st.seg_sumsq, speed_prior)
    else:
        seg_mu, seg_sigma = _normal_mle(st.seg_n, st.seg_sum, st.seg_sumsq, prior.seg_mu, prior.seg_sigma, w, 0.02)
    red_mean = (st.light_sum + w * prior.red_log_mean) / (st.light_waits + w)
    red_ss = (st.light_sumsq - 2 * red_mean * st.light_sum + st.light_waits * red_mean**2).sum()
    red_tau = math.sqrt(max((red_ss + w * prior.red_tau**2) / (st.light_waits.sum() + w), 0.01**2))
    q_mean = (st.q_sum + w * prior.red_q_log_mean) / (st.light_reds + w)
    q_ss = (st.q_sumsq - 2 * q_mean * st.q_sum + st.light_reds * q_mean**2).sum()
    q_sigma = math.sqrt(max((q_ss + w * prior.red_q_sigma**2) / (st.light_reds.sum() + w), 0.01**2))
    if early_dwell:  # late arrivals' dwells here, early ones' below
        late_n, late_dw = st.stop_arrivals - st.stop_early, st.stop_dwells - st.stop_dwells_early
        dwell_mu, dwell_sigma = _normal_mle(late_dw, st.stop_sum - st.stop_sum_early,
                                            st.stop_sumsq - st.stop_sumsq_early, prior.dwell_mu, prior.dwell_sigma, w,
                                            0.02)
        e_mu, e_sigma = _normal_mle(st.stop_dwells_early, st.stop_sum_early, st.stop_sumsq_early, prior.dwell_mu,
                                    prior.dwell_sigma, w, 0.02)
        p_stop, p_early = prop(late_dw, late_n, prior.p), prop(st.stop_dwells_early, st.stop_early, prior.p)
    else:
        dwell_mu, dwell_sigma = _normal_mle(st.stop_dwells, st.stop_sum, st.stop_sumsq, prior.dwell_mu,
                                            prior.dwell_sigma, w, 0.02)
        p_stop = prop(st.stop_dwells, st.stop_arrivals, prior.p)
        p_early, e_mu, e_sigma = np.zeros(0), np.zeros(0), np.zeros(0)
    trip_tau = (math.sqrt((float(st.trip_sumsq) + w * prior.speed_trip_tau**2) / (float(st.trip_n) + w))
                if float(np.sum(st.trip_n)) > 0 else 0.0)
    ar_rho, ar_tau = ar1_mle(st, prior) if float(np.sum(st.ar_n)) > 0 else (0.0, 0.0)
    n_in = st.obs_n - st.obs_outliers
    ws = w if prior.sigma_weight is None else prior.sigma_weight
    sigma = (float(fixed_sigma_ft) if fixed_sigma_ft is not None
             else math.sqrt(max(float((st.obs_sumsq + ws * prior.sigma_ft**2) / (n_in + ws)), 1.0)))
    held = float(st.held_still_n + st.held_moved_n) > 0
    return ParticleParams(
        seg_mu=seg_mu,
        seg_sigma=seg_sigma,
        seg_queue=prop(st.seg_entries, st.seg_decisions, prior.seg_queue),
        queue_exit=float(prop(st.queue_exits, st.queue_steps, prior.queue_exit)),
        p_red=prop(st.light_reds, st.light_arrivals, prior.p),
        red_log_mean=red_mean,
        red_tau=red_tau,
        red_q_log_mean=q_mean,
        red_q_sigma=q_sigma,
        p_stop=p_stop,
        dwell_mu=dwell_mu,
        dwell_sigma=dwell_sigma,
        p_hold=prop(st.stop_holds, st.stop_arrivals, prior.p),
        sigma_ft=sigma,
        outlier=float(prop(st.obs_outliers, st.obs_n, prior.outlier)),
        held_still=float(prop(st.held_still_rep, st.held_still_n, prior.held_still)) if held else 0.0,
        held_moved=float(prop(st.held_moved_rep, st.held_moved_n, prior.held_moved)) if held else 0.0,
        obs_nu=float(obs_nu),
        accel_log_factor=accel,
        p_stop_early=p_early,
        dwell_mu_early=e_mu,
        dwell_sigma_early=e_sigma,
        tod_offset=tod_offset,
        regime_p=regime_p,
        regime_shift=float(regime_shift),
        speed_trip_tau=trip_tau,
        speed_ar_rho=ar_rho,
        speed_ar_tau=ar_tau,
    )


#: The largest per-second autocorrelation the M-step gives the AR(1) speed deviation.
MAX_AR_RHO = 0.9999


def ar1_mle(st: SuffStats, prior: Prior = Prior()) -> tuple[float, float]:
    """`(rho, tau)` of the stationary AR(1) `z_0 ~ N(0, tau²)`, `z_t | z_{t-1} ~
    N(rho z_{t-1}, (1 - rho²) tau²)` from the (averaged) statistics, with
    `prior.weight` pseudo-observations of `z_0²` at `prior.speed_ar_tau²`.
    Given rho, `tau²` is closed form; rho maximises the profile likelihood on
    `[0, MAX_AR_RHO]` (one bounded scalar search)."""
    from scipy.optimize import minimize_scalar

    w = prior.weight
    n0, s0, n = float(st.ar_n0) + w, float(st.ar_s0) + w * prior.speed_ar_tau**2, float(st.ar_n)
    s00, s11, s01 = float(st.ar_s00), float(st.ar_s11), float(st.ar_s01)

    def tau2(rho: float) -> float:
        q = s11 - 2 * rho * s01 + rho**2 * s00
        return max((s0 + q / (1 - rho**2)) / (n0 + n), 1e-12)

    def neg(rho: float) -> float:
        return 0.5 * (n0 + n) * math.log(tau2(rho)) + 0.5 * n * math.log(1 - rho**2)

    res = minimize_scalar(neg, bounds=(0.0, MAX_AR_RHO), method="bounded", options={"xatol": 1e-7})
    rho = float(res.x)
    for cand in (0.0, MAX_AR_RHO):  # the bounded search doesn't evaluate the ends
        if neg(cand) < neg(rho):
            rho = cand
    return rho, math.sqrt(tau2(rho))


def queue_wait_correlation(st: SuffStats) -> tuple[float, float]:
    """The Q–W diagnostic: the correlation of `log Q` and the wait `W` over the
    sampled reds, within lights (each light's means removed), and pooled."""
    n = st.light_reds
    ok = n > 0
    nz = np.where(ok, n, 1.0)
    cqw = (st.qw_sum - st.q_sum * st.w_sum / nz)[ok].sum()
    cqq = (st.q_sumsq - st.q_sum**2 / nz)[ok].sum()
    cww = (st.w_sumsq - st.w_sum**2 / nz)[ok].sum()
    within = float(cqw / math.sqrt(cqq * cww)) if cqq > 0 and cww > 0 else float("nan")
    tot = n.sum()
    if tot <= 1:
        return within, float("nan")
    pq = st.q_sumsq.sum() - st.q_sum.sum() ** 2 / tot
    pw = st.w_sumsq.sum() - st.w_sum.sum() ** 2 / tot
    pqw = st.qw_sum.sum() - st.q_sum.sum() * st.w_sum.sum() / tot
    return within, float(pqw / math.sqrt(pq * pw)) if pq > 0 and pw > 0 else float("nan")
