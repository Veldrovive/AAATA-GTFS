"""Complete-data sufficient statistics of particle-model paths, and the M-step.

A path from the conditional particle filter (`PState`, `[T + 1, B]`) fixes
every position, mode, episode kind and departure. A few latent quantities
don't change the path's likelihood given those, and are drawn here from
their exact conditionals (a Gibbs step given the path and θ):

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

Statistics are sums over trips (numpy), so SAEM can average them; `m_step`
turns them into the closed-form MLE, with small pseudo-counts towards the
`Prior` so unvisited elements stay defined.
"""

import math
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor

from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.model import (
    LOG_2PI, ParticleSmc, PState, RefAux, lognormal_cdf_diff, truncnorm,
)
from aaata_gtfs.model.particle.params import ParticleParams
from aaata_gtfs.model.particle.simulate import AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, MOVE, QUEUE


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


def sample_table(sge: Tensor, lo: Tensor, hi: Tensor, gen: torch.Generator) -> Tensor:
    """Draw `N` in `[lo, hi]` from rows of `P(N >= n)` tables (`[rows, nmax + 2]`)."""
    nmax = sge.shape[1] - 2
    lo = lo.clamp(0, nmax)
    hi = torch.maximum(hi.clamp(0, nmax), lo)
    top = torch.gather(sge, 1, lo[:, None])[:, 0]
    bottom = torch.gather(sge, 1, (hi + 1)[:, None])[:, 0]
    u = torch.rand(lo.shape, dtype=sge.dtype, device=sge.device, generator=gen)
    v = bottom + u * (top - bottom)
    n = (sge >= v[:, None]).sum(1) - 1
    return torch.minimum(torch.maximum(n, lo), hi)


def sample_red_time(n: Tensor, m: Tensor, tau: float, gen: torch.Generator, rounds: int = 200) -> Tensor:
    """`R | floor(W) = n` with `W | R ~ Uniform(0, R)`, `log R ~ Normal(m, tau)`.

    The posterior is `∝ LN(R; m, τ) (R - n) / R` on `(n, n + 1)` and
    `∝ LN(R; m, τ) / R` beyond; with `LN(m)/R = c LN(m - τ²)`, the second
    part is a truncated log-normal and the first one by rejection from it."""
    dt = m.dtype
    nf = n.to(dt)
    tau_t = torch.full_like(m, tau)
    c = torch.exp(-m + tau**2 / 2)
    m2 = m - tau**2
    part_a = (lognormal_cdf_diff(nf, nf + 1, m, tau_t) - nf * c * lognormal_cdf_diff(nf, nf + 1, m2, tau_t)).clamp(min=0)
    part_b = c * torch.special.ndtr(-(torch.log(nf + 1) - m2) / tau)
    u = torch.rand(m.shape, dtype=dt, device=m.device, generator=gen)
    in_a = u * (part_a + part_b) < part_a
    log_r = truncnorm(m2, tau_t, torch.log(nf + 1), torch.full_like(m, math.inf), gen)
    pending = in_a.clone()
    for _ in range(rounds):
        idx = torch.nonzero(pending).reshape(-1)
        if not idx.numel():
            break
        prop = truncnorm(m2[idx], tau_t[idx], torch.log(nf[idx]), torch.log(nf[idx] + 1), gen)
        accept = torch.rand(idx.numel(), dtype=dt, device=m.device, generator=gen) < (torch.exp(prop) - nf[idx])
        log_r[idx[accept]] = prop[accept]
        pending[idx[accept]] = False
    if pending.any():  # rejection ran out (vanishingly rare): R at the top of (n, n + 1)
        log_r[pending] = torch.log(nf[pending] + 1)
    return log_r


def path_statistics(model: ParticleSmc, path: PState, batch: TripBatch, aux: RefAux,
                    gen: torch.Generator) -> SuffStats:
    """The sufficient statistics of a batch of paths (`[T + 1, B]`), with the
    Gibbs draws above at the model's parameters."""
    p = model.params
    dev, f64 = model.device, torch.float64
    n_seg = model.n_el + 1
    n_lights, n_stops = len(p.p_red), len(p.p_stop)
    n_steps = path.x.shape[0] - 1
    steps = torch.arange(1, n_steps + 1, device=dev)[:, None]
    valid = steps <= batch.last[None]
    prev = path.map(lambda f: f[:-1])
    cur = path.map(lambda f: f[1:])
    b_index = torch.arange(batch.size, device=dev)[None].expand(n_steps, -1)
    t_index = steps.expand(-1, batch.size)

    cont = (prev.mode == AT) & (cur.mode == AT) & (cur.entry == prev.entry) & (cur.k == prev.k)
    departed = (prev.mode == AT) & ~cont
    free = valid & ((prev.mode == MOVE) | departed)
    queued = valid & (prev.mode == QUEUE)
    stay = (cur.mode == QUEUE) & (cur.x == prev.x)
    seg = model.segment(prev.x, prev.k).clamp(0, n_seg - 1)
    # A trip started part-way along a light's approach: that approach's outcome is left out.
    k0, x0 = path.k[0], path.x[0]
    partial = (path.mode[0] == MOVE) & (k0 < model.n_el) & ~model.at_segment_start(x0, k0)
    if model.n_el:
        partial &= model.is_light[k0.clamp(0, model.n_el - 1)]
    first_light = torch.where(partial, k0, torch.full_like(k0, -1))

    def count(index: Tensor, weights: Tensor, size: int) -> Tensor:
        return torch.zeros(size, dtype=f64, device=dev).index_add(0, index.reshape(-1), weights.reshape(-1).to(f64))

    seg_decisions = count(seg, free, n_seg)
    seg_entries = count(seg, free & stay, n_seg)
    queue_steps = queued.sum().to(f64)
    queue_exits = (queued & ~stay).sum().to(f64)

    # Step lengths: exact when the step ended moving, else truncated to reach the element or the end.
    drew = (free | queued) & ~stay
    entered = (cur.mode == AT) & (cur.entry == t_index)
    exact = drew & (cur.mode == MOVE)
    cens_el = drew & entered
    cens_end = drew & (cur.mode == DONE)
    log_d = torch.zeros_like(prev.x)
    log_d[exact] = torch.log((cur.x - prev.x)[exact])
    censored = cens_el | cens_end
    if censored.any():
        target = torch.where(cens_el, cur.x, torch.full_like(cur.x, model.length))
        gap = (target - prev.x)[censored]
        sc = seg[censored]
        lo = torch.where(gap > 0, torch.log(gap.clamp(min=1e-300)), torch.full_like(gap, -math.inf))
        log_d[censored] = truncnorm(model.mu[sc], model.sig[sc], lo, torch.full_like(gap, math.inf), gen)
    seg_n = count(seg, drew, n_seg)
    seg_sum = count(seg[drew], log_d[drew], n_seg)
    seg_sumsq = count(seg[drew], log_d[drew] ** 2, n_seg)

    # Elements passed (reached without waiting) in each step.
    k_end = cur.k - entered.long()
    n_pass = torch.where(drew, k_end - prev.k, torch.zeros_like(prev.k)).clamp(min=0).reshape(-1)
    rep = torch.repeat_interleave(torch.arange(n_pass.numel(), device=dev), n_pass)
    offset = torch.arange(rep.numel(), device=dev) - torch.repeat_interleave(torch.cumsum(n_pass, 0) - n_pass, n_pass)
    pass_el = prev.k.reshape(-1)[rep] + offset
    pass_t = t_index.reshape(-1)[rep]
    pass_b = b_index.reshape(-1)[rep]
    sched_e = model.sched_elements(batch.sched)
    light_arrivals = torch.zeros(n_lights, dtype=f64, device=dev)
    light_reds, light_waits, light_sum, light_sumsq, q_sum, q_sumsq, w_sum, w_sumsq, qw_sum = (
        torch.zeros_like(light_arrivals) for _ in range(9))
    stop_arrivals = torch.zeros(n_stops, dtype=f64, device=dev)
    stop_early = torch.zeros_like(stop_arrivals)
    stop_dwells = torch.zeros_like(stop_arrivals)
    stop_holds = torch.zeros_like(stop_arrivals)
    stop_sum = torch.zeros_like(stop_arrivals)
    stop_sumsq = torch.zeros_like(stop_arrivals)
    if pass_el.numel():
        is_l = model.is_light[pass_el]
        ki = model.kidx[pass_el]
        counted = is_l & (pass_el != first_light[pass_b])
        light_arrivals.index_add_(0, ki[counted], torch.ones(int(counted.sum()), dtype=f64, device=dev))
        sk = ki[~is_l]
        early = pass_t[~is_l] < sched_e[pass_b[~is_l], pass_el[~is_l]]
        stop_arrivals.index_add_(0, sk, torch.ones(sk.numel(), dtype=f64, device=dev))
        stop_early.index_add_(0, sk, early.to(f64))
        # Late passes: the hold choice made no difference, so it's a draw from the prior.
        hold = ~early & (torch.rand(sk.numel(), dtype=f64, device=dev, generator=gen) < model.p_hold_e[pass_el[~is_l]])
        stop_holds.index_add_(0, sk, hold.to(f64))

    # Episodes: the kind fixes the choices; their lengths give R and the dwell.
    ent = entered & valid  # (START episodes begin at step 0, so never here)
    if ent.any():
        f_el = (cur.k - 1)[ent]
        kind = cur.kind[ent]
        a = t_index[ent]
        bb = b_index[ent]
        dep = aux.departure[1:][ent]
        cens = aux.censored[1:][ent]
        last = batch.last[bb]
        ki = model.kidx[f_el]
        sched = sched_e[bb, f_el]
        sge = model.sge[f_el]
        exact_n = dep - a
        is_l = kind == LIGHT
        # N: exact, or a draw where the departure doesn't fix it.
        lo = torch.where(cens, last - a, exact_n)
        hi = torch.where(cens, torch.full_like(a, model.nmax), exact_n)
        held_end = (kind == DWELL_HOLD) & ~cens & (dep == sched)
        lo = torch.where(held_end, torch.zeros_like(lo), lo)
        hi = torch.where(held_end, sched - a, hi)
        cens_dh = (kind == DWELL_HOLD) & cens & (sched >= last)
        lo = torch.where(cens_dh, torch.zeros_like(lo), lo)
        n_wait = sample_table(sge, lo, hi, gen)
        if is_l.any():
            li = ki[is_l]
            nw = n_wait[is_l]
            log_r = sample_red_time(nw, torch.as_tensor(p.red_log_mean, dtype=f64, device=dev)[li],
                                    float(p.red_tau), gen)
            light_waits.index_add_(0, li, torch.ones(li.numel(), dtype=f64, device=dev))
            light_sum.index_add_(0, li, log_r)
            light_sumsq.index_add_(0, li, log_r**2)
            # Where it waited: Q exactly, or from the tail where clipped at the previous element.
            fe = f_el[is_l]
            xs = cur.x[ent][is_l]
            gap = model.pos[fe] - xs
            clipped = xs <= model.prev_pos[fe]
            q_mu = model.q_mu_e[fe]
            lo = torch.log(gap.clamp(min=1e-300))
            log_q = torch.where(clipped, truncnorm(q_mu, torch.full_like(q_mu, model.q_sig), lo,
                                                   torch.full_like(lo, math.inf), gen), lo)
            u = torch.rand(nw.shape, dtype=f64, device=dev, generator=gen)
            nwf = nw.to(f64)
            w = nwf + u * (torch.minimum(nwf + 1, torch.exp(log_r)) - nwf)
            keep = fe != first_light[bb[is_l]]
            lk = li[keep]
            ones = torch.ones(lk.numel(), dtype=f64, device=dev)
            light_arrivals.index_add_(0, lk, ones)
            light_reds.index_add_(0, lk, ones)
            for acc, v in ((q_sum, log_q), (q_sumsq, log_q**2), (w_sum, w), (w_sumsq, w**2), (qw_sum, w * log_q)):
                acc.index_add_(0, lk, v[keep])
        st = ~is_l
        if st.any():
            sk = ki[st]
            ks = kind[st]
            stop_arrivals.index_add_(0, sk, torch.ones(sk.numel(), dtype=f64, device=dev))
            stop_early.index_add_(0, sk, (a[st] < sched[st]).to(f64))
            stop_holds.index_add_(0, sk, ((ks == DWELL_HOLD) | (ks == HOLD)).to(f64))
            dw = (ks == DWELL) | (ks == DWELL_HOLD)
            stop_dwells.index_add_(0, sk, dw.to(f64))
            if dw.any():
                nd = n_wait[st][dw].to(f64)
                mu = torch.as_tensor(p.dwell_mu, dtype=f64, device=dev)[sk[dw]]
                sd = torch.as_tensor(p.dwell_sigma, dtype=f64, device=dev)[sk[dw]]
                lo_l = torch.where(nd > 0, torch.log(nd.clamp(min=1e-300)), torch.full_like(nd, -math.inf))
                log_dw = truncnorm(mu, sd, lo_l, torch.log(nd + 1), gen)
                stop_sum.index_add_(0, sk[dw], log_dw)
                stop_sumsq.index_add_(0, sk[dw], log_dw**2)

    # Observations: outlier labels given the true position.
    mask = batch.mask.T  # [T + 1, B]
    y = batch.y.T[mask]
    xo = path.x[mask]
    z = (y - xo) / model.sigma
    l_norm = math.log1p(-model.eps) - 0.5 * z * z - math.log(model.sigma) - 0.5 * LOG_2PI
    l_out = torch.full_like(l_norm, math.log(max(model.eps, 1e-300)) - math.log(model.length))
    resp = torch.sigmoid(l_out - l_norm)
    out = torch.rand(resp.shape, dtype=f64, device=dev, generator=gen) < resp
    obs_sumsq = ((y - xo) ** 2)[~out].sum()

    def np_(v: Tensor) -> np.ndarray:
        return v.detach().cpu().numpy().astype(float)

    return SuffStats(
        np_(seg_decisions), np_(seg_entries), np_(seg_n), np_(seg_sum), np_(seg_sumsq),
        np_(queue_steps), np_(queue_exits),
        np_(light_arrivals), np_(light_reds), np_(light_waits), np_(light_sum), np_(light_sumsq),
        np_(q_sum), np_(q_sumsq), np_(w_sum), np_(w_sumsq), np_(qw_sum),
        np_(stop_arrivals), np_(stop_early), np_(stop_dwells), np_(stop_holds), np_(stop_sum), np_(stop_sumsq),
        np.asarray(float(mask.sum())), np.asarray(float(out.sum())), np_(obs_sumsq),
    )


def _normal_mle(n: np.ndarray, s: np.ndarray, ss: np.ndarray, mu0: float, sd0: float, w: float,
                floor: float) -> tuple[np.ndarray, np.ndarray]:
    mu = (s + w * mu0) / (n + w)
    var = (ss - 2 * mu * s + n * mu**2 + w * sd0**2) / (n + w)
    return mu, np.sqrt(np.maximum(var, floor**2))


def m_step(st: SuffStats, prior: Prior = Prior()) -> ParticleParams:
    """The closed-form complete-data MLE from (averaged) statistics, with
    `prior.weight` pseudo-observations at the prior's values."""
    w = prior.weight

    def prop(k: np.ndarray, n: np.ndarray, p0: float) -> np.ndarray:
        return (k + w * p0) / (n + w)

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
    sigma = math.sqrt(max(float((st.obs_sumsq + w * prior.sigma_ft**2) / (n_in + w)), 1.0))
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
