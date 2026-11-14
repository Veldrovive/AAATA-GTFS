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

Statistics are sums over trips, so SAEM can average them; `m_step`
turns them into the closed-form MLE, with small pseudo-counts towards the
`Prior` so unvisited elements stay defined.

Optional parts (E029): with acceleration from standstill, the steps in the
zone (`a < K` after a standstill) are kept per (segment, a) apart from the
segment's own steps (`acc_*`; censored ones drawn around `mu_s + acc_a`), and
the M-step fits `mu_s`, `sigma_s` and the factors `acc_a` jointly by
alternating their closed forms (coordinate ascent on the complete-data
log-likelihood, run to convergence: a weighted least-squares problem in the
means for given spreads). With early-aware stops, dwells of arrivals before
the scheduled departure are kept apart (`stop_*_early`), and their whole
seconds are drawn from the early dwell's table.
"""

import math
from dataclasses import dataclass, fields

import numpy as np

from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.model import State
from aaata_gtfs.model.particle.params import ParticleParams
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
    # Acceleration from standstill: steps a = 0 … K - 1 after a standstill (not in seg_n / seg_sum / seg_sumsq).
    acc_n: np.ndarray  # [S, K]
    acc_sum: np.ndarray  # [S, K] Σ log D
    acc_sumsq: np.ndarray  # [S, K]
    # Early-aware stops: of the dwells, those of arrivals before the scheduled departure.
    stop_dwells_early: np.ndarray  # [J]
    stop_sum_early: np.ndarray  # [J]
    stop_sumsq_early: np.ndarray  # [J]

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
    # Acceleration from standstill: each step's index a after the last standstill (-1: the segment's own law).
    n_acc = p.n_accel
    acc_ix = np.full(px.shape, -1, dtype=np.int64)
    if n_acc:
        start = np.where(departed | (pmode == QUEUE), t_index, np.where(pmode == MOVE, entry[:-1], -1))
        a_all = t_index - start
        acc_ix = np.where((start >= 0) & (a_all < n_acc), a_all, -1)
    shift = np.where(acc_ix >= 0, np.asarray(p.accel_log_factor, dtype=float)[np.maximum(acc_ix, 0)]
                     if n_acc else 0.0, 0.0)  # the step's log speed factor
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
        log_d[unresolved] = truncnorm(np.asarray(p.seg_mu)[su] + shift[unresolved], np.asarray(p.seg_sigma)[su],
                                      np.full(len(hi), -math.inf), hi, rng)
    if censored_step.any():
        target = np.where(cens_el, cx, tb.length)
        gap = (target - px)[censored_step]
        sc = seg[censored_step]
        with np.errstate(divide="ignore"):
            lo = np.where(gap > 0, np.log(np.maximum(gap, 1e-300)), -math.inf)
        log_d[censored_step] = truncnorm(np.asarray(p.seg_mu)[sc] + shift[censored_step], np.asarray(p.seg_sigma)[sc],
                                         lo, np.full(len(gap), math.inf), rng)
    plain = drew & (acc_ix < 0)
    seg_n = count(seg, plain, n_seg)
    seg_sum = count(seg[plain], log_d[plain], n_seg)
    seg_sumsq = count(seg[plain], log_d[plain] ** 2, n_seg)
    zone = drew & (acc_ix >= 0)
    cell = seg[zone] * max(n_acc, 1) + acc_ix[zone]
    size = n_seg * n_acc
    acc_n = np.bincount(cell, minlength=size).astype(float).reshape(n_seg, n_acc)
    acc_sum = np.bincount(cell, log_d[zone], minlength=size).reshape(n_seg, n_acc)
    acc_sumsq = np.bincount(cell, log_d[zone] ** 2, minlength=size).reshape(n_seg, n_acc)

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
    return SuffStats(
        seg_decisions, seg_entries, seg_n, seg_sum, seg_sumsq, np.asarray(queue_steps), np.asarray(queue_exits),
        light_arrivals, light_reds, light_waits, light_sum, light_sumsq, q_sum, q_sumsq, w_sum, w_sumsq, qw_sum,
        stop_arrivals, stop_early, stop_dwells, stop_holds, stop_sum, stop_sumsq,
        np.asarray(float(mask.sum())), np.asarray(float(out.sum())),
        np.asarray(float((lam * (y - xo) ** 2)[~out].sum())),
        held_still_n=np.asarray(float(held[0])), held_still_rep=np.asarray(float(held[1])),
        held_moved_n=np.asarray(float(held[2])), held_moved_rep=np.asarray(float(held[3])),
        acc_n=acc_n, acc_sum=acc_sum, acc_sumsq=acc_sumsq, stop_dwells_early=stop_dwells_early,
        stop_sum_early=stop_sum_early, stop_sumsq_early=stop_sumsq_early,
    )


def _normal_mle(n: np.ndarray, s: np.ndarray, ss: np.ndarray, mu0: float, sd0: float, w: float,
                floor: float) -> tuple[np.ndarray, np.ndarray]:
    mu = (s + w * mu0) / (n + w)
    var = (ss - 2 * mu * s + n * mu**2 + w * sd0**2) / (n + w)
    return mu, np.sqrt(np.maximum(var, floor**2))


def segment_laws(st: SuffStats, prior: Prior, iterations: int = 200, tol: float = 1e-10
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(seg_mu, seg_sigma, accel_log_factor)`: with acceleration from standstill (`acc_*` non-empty), the
    joint complete-data MLE of `log D ~ Normal(mu_s + acc_a, sigma_s)` (`acc` = 0 for the segment's own
    steps), each factor with `prior.weight` pseudo-observations at 0 (at the prior's step spread), by
    alternating the closed-form updates of the means (given the spreads) and the spreads from 0 factors;
    without, the plain closed form."""
    w = prior.weight
    k_acc = st.acc_n.shape[1] if st.acc_n.ndim == 2 else 0
    if not k_acc:
        mu, sig = _normal_mle(st.seg_n, st.seg_sum, st.seg_sumsq, prior.seg_mu, prior.seg_sigma, w, 0.02)
        return mu, sig, np.zeros(0)
    an, asum, asq = st.acc_n, st.acc_sum, st.acc_sumsq
    n_tot = st.seg_n + an.sum(1)
    acc = np.zeros(k_acc)
    sig = np.full(len(st.seg_n), prior.seg_sigma)
    mu = np.full(len(st.seg_n), prior.seg_mu)
    for _ in range(iterations):
        mu = (st.seg_sum + (asum - an * acc[None]).sum(1) + w * prior.seg_mu) / (n_tot + w)
        m2 = mu[:, None] + acc[None]
        ss = (st.seg_sumsq - 2 * mu * st.seg_sum + st.seg_n * mu**2
              + (asq - 2 * m2 * asum + an * m2**2).sum(1) + w * prior.seg_sigma**2)
        sig = np.sqrt(np.maximum(ss / (n_tot + w), 0.02**2))
        prec = 1 / sig**2
        new = ((asum - an * mu[:, None]) * prec[:, None]).sum(0) / ((an * prec[:, None]).sum(0) + w / prior.seg_sigma**2)
        done = np.abs(new - acc).max() < tol
        acc = new
        if done:
            break
    mu = (st.seg_sum + (asum - an * acc[None]).sum(1) + w * prior.seg_mu) / (n_tot + w)
    m2 = mu[:, None] + acc[None]
    ss = (st.seg_sumsq - 2 * mu * st.seg_sum + st.seg_n * mu**2
          + (asq - 2 * m2 * asum + an * m2**2).sum(1) + w * prior.seg_sigma**2)
    return mu, np.sqrt(np.maximum(ss / (n_tot + w), 0.02**2)), acc


def m_step(st: SuffStats, prior: Prior = Prior(), fixed_sigma_ft: float | None = None, *,
           obs_nu: float = 0.0, early_dwell: bool = False) -> ParticleParams:
    """The closed-form complete-data MLE from (averaged) statistics, with
    `prior.weight` pseudo-observations at the prior's values (`sigma_weight`
    for σ). With `fixed_sigma_ft`, the observation noise σ is held there (not
    estimated); everything else, the outlier share included, is fitted as
    usual. `obs_nu` (fixed, not fitted) is carried into the result: the
    statistics must have been drawn with the same value. Held fixes are on in
    the result when the statistics have counted any (`held_*_n`). With
    acceleration statistics (`acc_n` with K > 0 columns) the factors are fitted
    with the segment laws (`segment_laws`); with `early_dwell`, early arrivals'
    P(dwell) and dwell law separately from late ones'."""
    w = prior.weight

    def prop(k: np.ndarray, n: np.ndarray, p0: float) -> np.ndarray:
        return (k + w * p0) / (n + w)

    seg_mu, seg_sigma, accel = segment_laws(st, prior)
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
