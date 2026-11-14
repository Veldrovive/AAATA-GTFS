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
- each observation's outlier label.

A trip that starts part-way along a light's approach has that approach's
outcome conditioned on not having stopped before the start; its red / green
and `Q` are left out of the statistics (dropping a factor of the
complete-data likelihood keeps the M-step's estimating equations unbiased).

Statistics are sums over trips, so SAEM can average them; `m_step`
turns them into the closed-form MLE, with small pseudo-counts towards the
`Prior` so unvisited elements stay defined.

**Optional parts of the speed law** (E030): the step sums are also kept per
(speed segment, time-of-day bin, regime) (`step_cell_n`, `step_cell_sum`;
`[S, 1, 1]` without them), with the regime draws per segment
(`regime_visits`, `regime_slow`: the trip's first state, and every step that
ends on another speed segment, as `simulate.py` draws them). With either
part on, the M-step for `seg_mu`, `seg_sigma`, `tod_offset` and
`regime_shift` maximises the complete-data likelihood jointly by coordinate
ascent (`_step_law_mstep`); with both off it is the closed form as before.
`SpeedPrior` sets the optional hierarchical (empirical Bayes) shrinkage of
`seg_mu` / `seg_sigma` (`_shrunk_step_law`).
"""

import math
from dataclasses import dataclass, fields

import numpy as np

from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.model import State
from aaata_gtfs.model.particle.params import ParticleParams, tod_bin
from aaata_gtfs.model.particle.simulate import AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, MOVE, QUEUE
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
    obs_sumsq: np.ndarray  # [] Σ (y - x)² over the non-outliers
    step_cell_n: np.ndarray  # [S, H, C] steps drawn per (segment, time-of-day bin, regime)
    step_cell_sum: np.ndarray  # [S, H, C] Σ log D
    regime_visits: np.ndarray  # [S] regime draws (regimes on; else 0)
    regime_slow: np.ndarray  # [S] of which slow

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
    regime_p: float = 0.2  # P(slow) per segment visit
    regime_shift: float = math.log(0.5)  # one pseudo-observation's worth (in precision 1 / 0.5²)
    regime_shift_sd: float = 0.5
    tod_sd: float = 0.3  # time-of-day offsets ~ N(0, 0.3), weight 1 in precision (unvisited bins stay at 0)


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
                 rng: np.random.Generator) -> np.ndarray:
    """Draw `N` in `[lo, hi]` from each element `el`'s wait table (`tb.sge`, `P(N >= n)`)."""
    nmax = tb.nmax
    lo = np.clip(lo, 0, nmax)
    hi = np.maximum(np.clip(hi, 0, nmax), lo)
    top, bottom = tb.sge[el, lo], tb.sge[el, hi + 1]
    v = bottom + rng.random(lo.shape) * (top - bottom)
    n = np.zeros(lo.shape, dtype=np.int64)
    for e in np.unique(el):  # P(N >= n) is non-increasing: N = #{n: P(N >= n) >= v} - 1
        i = np.flatnonzero(el == e)
        n[i] = np.searchsorted(-tb.sge[e], -v[i], side="right") - 1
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

    cont = (pmode == AT) & (cmode == AT) & (centry == entry[:-1]) & (ck == pk)
    departed = (pmode == AT) & ~cont
    free = valid & ((pmode == MOVE) | departed)
    queued = valid & (pmode == QUEUE)
    stay = (cmode == QUEUE) & (cx == px)
    seg = np.clip(tb.law(px, pk), 0, n_seg - 1)
    regimes = p.regime_p is not None
    n_c = 2 if regimes else 1
    n_h = 1 if p.tod_offset is None else len(p.tod_offset)
    reg_path = np.zeros(x.shape, dtype=np.int64) if (not regimes or path.regime is None) else \
        np.asarray(path.regime).astype(np.int64)
    c_prev = reg_path[:-1]
    h_step = np.zeros(px.shape, dtype=np.int64) if p.tod_offset is None else \
        tod_bin(batch.tod_codes[None, :], t_index).astype(np.int64)
    # Each drawn step's mean log step (the segment's, plus its regime's shift and its time-of-day offset).
    step_mean = np.asarray(p.seg_mu, dtype=float)[seg] + float(p.regime_shift) * c_prev * regimes
    if p.tod_offset is not None:
        step_mean = step_mean + np.asarray(p.tod_offset, dtype=float)[h_step]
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

    # Step lengths: exact when the step ended moving, else truncated to reach the element or the end.
    drew = (free | queued) & ~stay
    entered = (cmode == AT) & (centry == t_index)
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
    seg_n = count(seg, drew, n_seg)
    seg_sum = count(seg[drew], log_d[drew], n_seg)
    seg_sumsq = count(seg[drew], log_d[drew] ** 2, n_seg)
    cell = (seg * n_h + h_step) * n_c + c_prev
    step_cell_n = count(cell, drew, n_seg * n_h * n_c).reshape(n_seg, n_h, n_c)
    step_cell_sum = count(cell[drew], log_d[drew], n_seg * n_h * n_c).reshape(n_seg, n_h, n_c)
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
        n_wait = sample_table(tb, f_el, lo, hi, rng)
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
                mu = np.asarray(p.dwell_mu, dtype=float)[sk[dw]]
                sd = np.asarray(p.dwell_sigma, dtype=float)[sk[dw]]
                with np.errstate(divide="ignore"):
                    lo_l = np.where(nd > 0, np.log(np.maximum(nd, 1e-300)), -math.inf)
                log_dw = truncnorm(mu, sd, lo_l, np.log(nd + 1), rng)
                np.add.at(stop_sum, sk[dw], log_dw)
                np.add.at(stop_sumsq, sk[dw], log_dw**2)

    # Observations: outlier labels given the true position.
    mask = batch.mask.T  # [T + 1, B]
    y = batch.y.T[mask]
    xo = x[mask]
    sigma, eps = float(p.sigma_ft), float(p.outlier)
    z = (y - xo) / sigma
    l_norm = math.log1p(-eps) - 0.5 * z * z - math.log(sigma) - 0.5 * LOG_2PI
    l_out = math.log(max(eps, 1e-300)) - math.log(tb.length)
    with np.errstate(over="ignore"):
        resp = 1.0 / (1.0 + np.exp(l_norm - l_out))
    out = rng.random(resp.shape) < resp
    return SuffStats(
        seg_decisions, seg_entries, seg_n, seg_sum, seg_sumsq, np.asarray(queue_steps), np.asarray(queue_exits),
        light_arrivals, light_reds, light_waits, light_sum, light_sumsq, q_sum, q_sumsq, w_sum, w_sumsq, qw_sum,
        stop_arrivals, stop_early, stop_dwells, stop_holds, stop_sum, stop_sumsq,
        np.asarray(float(mask.sum())), np.asarray(float(out.sum())), np.asarray(float(((y - xo) ** 2)[~out].sum())),
        step_cell_n, step_cell_sum, regime_visits, regime_slow,
    )


def _normal_mle(n: np.ndarray, s: np.ndarray, ss: np.ndarray, mu0: float, sd0: float, w: float,
                floor: float) -> tuple[np.ndarray, np.ndarray]:
    mu = (s + w * mu0) / (n + w)
    var = (ss - 2 * mu * s + n * mu**2 + w * sd0**2) / (n + w)
    return mu, np.sqrt(np.maximum(var, floor**2))


def _step_law_mstep(st: SuffStats, prior: Prior, use_tod: bool, regimes: bool, iters: int = 30
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """`seg_mu`, `seg_sigma`, `tod_offset`, `regime_shift` maximising the
    complete-data log-likelihood of the steps, `log D ~ N(seg_mu[s] +
    tod_offset[h] + c shift, seg_sigma[s])`, plus the priors: each segment's
    `prior.weight` pseudo-observations (a normal-scaled-inverse-χ² prior:
    `w (seg_mu - prior.seg_mu)² + w prior.seg_sigma²` in its squares), and
    `tod_offset[h] ~ N(0, tod_sd)`, `shift ~ N(prior shift, its sd)` with
    weight `w` in precision. Given the spreads, the means solve one linear
    system (the normal equations); the spreads then follow in closed form;
    `iters` rounds of the two (the spreads only weight the shared offsets, so
    this converges in a few)."""
    w = prior.weight
    n, sm = np.asarray(st.step_cell_n, dtype=float), np.asarray(st.step_cell_sum, dtype=float)
    ss = np.asarray(st.seg_sumsq, dtype=float)
    n_seg, n_h, n_c = n.shape
    n_s = n.sum((1, 2))
    creg = np.arange(n_c, dtype=float)
    hh = n_h if use_tod else 0
    rr = 1 if regimes else 0
    size = n_seg + hh + rr
    var = np.full(n_seg, prior.seg_sigma**2)
    mu, tod, shift = np.full(n_seg, prior.seg_mu), np.zeros(n_h), (prior.regime_shift if regimes else 0.0)
    for _ in range(iters):
        prec = 1.0 / var
        a = np.zeros((size, size))
        b = np.zeros(size)
        seg = np.arange(n_seg)
        a[seg, seg] = (n_s + w) * prec
        b[:n_seg] = (sm.sum((1, 2)) + w * prior.seg_mu) * prec
        if use_tod:
            n_sh = n.sum(2) * prec[:, None]  # [S, H]
            hi = n_seg + np.arange(n_h)
            a[:n_seg, hi] = n_sh
            a[hi, :n_seg] = n_sh.T
            a[hi, hi] = n_sh.sum(0) + w / prior.tod_sd**2
            b[hi] = (sm.sum(2) * prec[:, None]).sum(0)
        if regimes:
            ri = size - 1
            n_s1 = n[:, :, 1].sum(1) * prec
            a[:n_seg, ri] = a[ri, :n_seg] = n_s1
            a[ri, ri] = n_s1.sum() + w / prior.regime_shift_sd**2
            b[ri] = (sm[:, :, 1].sum(1) * prec).sum() + w * prior.regime_shift / prior.regime_shift_sd**2
            if use_tod:
                n_h1 = (n[:, :, 1] * prec[:, None]).sum(0)
                a[n_seg:n_seg + n_h, ri] = a[ri, n_seg:n_seg + n_h] = n_h1
        sol = np.linalg.solve(a, b)
        mu = sol[:n_seg]
        if use_tod:
            tod = sol[n_seg:n_seg + n_h]
        if regimes:
            shift = float(sol[-1])
        m = mu[:, None, None] + tod[None, :, None] + shift * creg[None, None, :]
        rss = ss - 2 * (m * sm).sum((1, 2)) + (n * m**2).sum((1, 2))
        var = np.maximum((rss + w * (mu - prior.seg_mu) ** 2 + w * prior.seg_sigma**2) / (n_s + w), 0.02**2)
    return mu, np.sqrt(var), (tod if use_tod else None), shift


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


def m_step(st: SuffStats, prior: Prior = Prior(), fixed_sigma_ft: float | None = None,
           speed_prior: SpeedPrior | None = None) -> ParticleParams:
    """The closed-form complete-data MLE from (averaged) statistics, with
    `prior.weight` pseudo-observations at the prior's values. With
    `fixed_sigma_ft`, the observation noise σ is held there (not estimated);
    everything else, the outlier share included, is fitted as usual.
    The optional parts of the speed law are fitted (jointly with the step
    laws, `_step_law_mstep`) if the statistics have them (time-of-day bins
    or two regimes in `step_cell_n`); `speed_prior` shrinks the step laws
    hierarchically instead of the pseudo-observation (not with them)."""
    w = prior.weight
    _, n_h, n_c = np.shape(st.step_cell_n)
    use_tod, regimes = n_h > 1, n_c > 1

    def prop(k: np.ndarray, n: np.ndarray, p0: float) -> np.ndarray:
        return (k + w * p0) / (n + w)

    tod_offset, regime_p, regime_shift = None, None, 0.0
    if use_tod or regimes:
        if speed_prior is not None:
            raise ValueError("the step-law shrinkage isn't implemented with time-of-day offsets or regimes")
        seg_mu, seg_sigma, tod_offset, regime_shift = _step_law_mstep(st, prior, use_tod, regimes)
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
    dwell_mu, dwell_sigma = _normal_mle(st.stop_dwells, st.stop_sum, st.stop_sumsq, prior.dwell_mu,
                                        prior.dwell_sigma, w, 0.02)
    n_in = st.obs_n - st.obs_outliers
    sigma = (float(fixed_sigma_ft) if fixed_sigma_ft is not None
             else math.sqrt(max(float((st.obs_sumsq + w * prior.sigma_ft**2) / (n_in + w)), 1.0)))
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
        p_stop=prop(st.stop_dwells, st.stop_arrivals, prior.p),
        dwell_mu=dwell_mu,
        dwell_sigma=dwell_sigma,
        p_hold=prop(st.stop_holds, st.stop_arrivals, prior.p),
        sigma_ft=sigma,
        outlier=float(prop(st.obs_outliers, st.obs_n, prior.outlier)),
        tod_offset=tod_offset,
        regime_p=regime_p,
        regime_shift=float(regime_shift),
    )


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
