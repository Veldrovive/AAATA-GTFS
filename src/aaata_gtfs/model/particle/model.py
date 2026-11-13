"""The particle model for the filters (`smc.SmcModel`), in torch.

Propagates the chain of `simulate.py` with every wait's length integrated
out: a bus at an element departs with the hazard `P(d = t | d >= t)` of its
episode (from the kind, entry step and the scheduled departure). The state
of a particle is `PState`: `x`, `k`, `mode`, `kind`, `entry` (as in
`simulate.py`), so it's Markov, and the filters never carry the (future)
length of a wait.

**Where a bus waits for a red** is revealed lazily, as a stopping hazard over
the approach to the light (the simulator draws red and `Q` explicitly).
Approaching light `i` from the start of its segment `x_p` (the previous
element), let `F(y) = P(x_i - Q <= y) = P(Q >= x_i - y)` (with the clipped
mass, `F(x_p)`, an atom at `x_p`); the bus survives to `y` without stopping
with probability `S(y) = 1 - p_red F(y)`. A step from `x` towards `x'` stops
with probability `(S(x) - S(min(x', x_i))) / S(x)`, at a point drawn from
`F` restricted to that stretch (`light_stop`); at the segment's start
(`x == x_p`, nothing decided yet) `S(x) = 1` and the atom is included. A bus
that has waited is *red served* (`simulate.served`: `k - 1` is a light and
`x < x_{k-1}`), so nothing in the state but `x`, `k` changes.

**Ancestor sampling.** The path is semi-Markov in the waits: the weight
`p(x_ref_{t+1:T} | x^i_{0:t})` depends on particle `i`'s history only through
its state at `t` and, if it's waiting, when its episode began. The cases,
for the reference's state at `t + 1`:

- *still waiting at element e (entered before t + 1)*: only particles
  waiting at `e`, at the same point (a red's stop point), are compatible, with weight `P(d = d_ref | d >= t; kind_i,
  entry_i)` (or `P(d >= T | d >= t)` if the reference is still there at the
  trip's last step `T`), whatever their entry step: this is the ratio of
  wait densities and survival functions;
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

The reference keeps its kinds at its own episode entries; an episode in
progress at `t + 1` takes its kind and entry step from the chosen ancestor
(`continue_reference`).
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.layout import ParticleLayout
from aaata_gtfs.model.particle.params import ParticleParams
from aaata_gtfs.model.particle.simulate import (
    AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, MOVE, NONE, QUEUE, START, element_of_stop,
)
from aaata_gtfs.model.particle.smc import Tensors

#: Longest wait (whole seconds) in the hazard tables; longer waits end there.
NMAX = 1800

#: Prior mass (in feet of the uniform prior) of being held at each early stop
#: at the first observation (the discrete model's one 25 ft cell).
INITIAL_HOLD_FT = 25.0

LOG_FLOOR = 1e-300
LOG_2PI = math.log(2 * math.pi)


@dataclass(frozen=True)
class PState(Tensors):
    x: Tensor  # float64, ft
    k: Tensor  # long: elements dealt with
    mode: Tensor  # long: MOVE, QUEUE, AT, DONE
    kind: Tensor  # long: episode kind while AT, else NONE
    entry: Tensor  # long: the step the episode began (AT), else -1


@dataclass(frozen=True)
class RefAux:
    departure: Tensor  # [T + 1, B] the last step of the episode in progress (AT), else -1
    censored: Tensor  # [T + 1, B] that episode lasts to the trip's last step


def _log(x: Tensor) -> Tensor:
    return torch.log(x.clamp(min=LOG_FLOOR))


def ndtr_diff(za: Tensor, zb: Tensor) -> Tensor:
    """Φ(zb) - Φ(za) for za <= zb, accurate in both tails."""
    upper = torch.special.ndtr(-za) - torch.special.ndtr(-zb)
    lower = torch.special.ndtr(zb) - torch.special.ndtr(za)
    return torch.where(za > 0, upper, lower).clamp(min=0)


def lognormal_cdf_diff(a: Tensor, b: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
    """P(a <= X < b) for log X ~ Normal(mu, sigma), a >= 0."""
    return ndtr_diff((torch.log(a) - mu) / sigma, (torch.log(b) - mu) / sigma)


def light_pmf(log_mean: Tensor, tau: float, nmax: int) -> Tensor:
    """`[n_lights, nmax + 1]`: P(floor(W) = n), `W ~ Uniform(0, R)`,
    `log R ~ Normal(log_mean, tau)`; the last column is P(floor(W) >= nmax).

    With c = E[1/R] = exp(-m + τ²/2) and m' = m - τ² (so LN(m)/R = c LN(m')):
    P(N = n) = P_m(n <= R < n+1) - n c P_m'(n <= R < n+1) + c P_m'(R >= n+1)."""
    m = log_mean[:, None]
    dt = log_mean.dtype
    tau_t = torch.tensor(tau, dtype=dt, device=log_mean.device)
    n = torch.arange(nmax + 1, dtype=dt, device=log_mean.device)[None]
    c = torch.exp(-m + tau**2 / 2)
    m2 = m - tau**2
    pmf = (lognormal_cdf_diff(n, n + 1, m, tau_t) - n * c * lognormal_cdf_diff(n, n + 1, m2, tau_t)
           + c * torch.special.ndtr(-(torch.log(n + 1) - m2) / tau))
    tail = (torch.special.ndtr(-(math.log(nmax) - m) / tau)
            - nmax * c * torch.special.ndtr(-(math.log(nmax) - m2) / tau))
    pmf = torch.cat([pmf[:, :-1].clamp(min=0), tail.clamp(min=0)], 1)
    return pmf / pmf.sum(1, keepdim=True)


def dwell_pmf(mu: Tensor, sigma: Tensor, nmax: int) -> Tensor:
    """`[n_stops, nmax + 1]`: P(floor(dwell) = n), the last column P(>= nmax)."""
    n = torch.arange(nmax + 1, dtype=mu.dtype, device=mu.device)[None]
    pmf = lognormal_cdf_diff(n, n + 1, mu[:, None], sigma[:, None])
    tail = torch.special.ndtr(-(math.log(nmax) - mu[:, None]) / sigma[:, None])
    pmf = torch.cat([pmf[:, :-1], tail], 1)
    return pmf / pmf.sum(1, keepdim=True)


def lognormal_logpdf(d: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
    ld = torch.log(d)
    z = (ld - mu) / sigma
    return -ld - torch.log(sigma) - 0.5 * LOG_2PI - 0.5 * z * z


def lognormal_logsf(c: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
    """log P(D >= c) (0 for c <= 0)."""
    return torch.special.log_ndtr(-(torch.log(c.clamp(min=0)) - mu) / sigma)


def truncnorm(mean: Tensor, sd: Tensor, lo: Tensor, hi: Tensor, gen: torch.Generator) -> Tensor:
    """Normal(mean, sd) truncated to [lo, hi] (±inf allowed), by inverse CDF
    on the side of the lower tail (extreme truncations land on the bound)."""
    a, b = (lo - mean) / sd, (hi - mean) / sd
    flip = a > 0
    a2, b2 = torch.where(flip, -b, a), torch.where(flip, -a, b)
    pa, pb = torch.special.ndtr(a2), torch.special.ndtr(b2)
    u = torch.rand(mean.shape, dtype=mean.dtype, device=mean.device, generator=gen)
    z = torch.special.ndtri((pa + u * (pb - pa)).clamp(LOG_FLOOR, 1 - 1e-16))
    z = torch.minimum(torch.maximum(z, a2), b2)
    return mean + sd * torch.where(flip, -z, z)


class ParticleSmc:
    """The particle model at one parameter value, on one layout."""

    def __init__(self, layout: ParticleLayout, params: ParticleParams, device: torch.device | str = "cpu",
                 nmax: int = NMAX, initial_hold_ft: float = INITIAL_HOLD_FT) -> None:
        dev = torch.device(device)
        f64 = torch.float64
        self.layout, self.params, self.device, self.nmax = layout, params, dev, nmax
        self.initial_hold_ft = initial_hold_ft

        def t(a: np.ndarray | float, dtype: torch.dtype = f64) -> Tensor:
            return torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)

        p = params
        self.n_el = layout.n_elements
        self.length = float(layout.length_ft)
        self.pos = t(layout.positions())
        is_light = layout.is_light()
        kidx = layout.kind_index()
        self.is_light = t(is_light, torch.bool)
        self.kidx = t(kidx, torch.long)
        self.stop_el = t(element_of_stop(layout), torch.long)
        p_red = np.where(is_light, p.p_red[np.where(is_light, kidx, 0)] if len(p.p_red) else 0.0, 0.0)
        p_stop = np.where(~is_light, p.p_stop[np.where(~is_light, kidx, 0)] if len(p.p_stop) else 0.0, 0.0)
        p_hold = np.where(~is_light, p.p_hold[np.where(~is_light, kidx, 0)] if len(p.p_hold) else 0.0, 0.0)
        self.p_red_e, self.p_stop_e, self.p_hold_e = t(p_red), t(p_stop), t(p_hold)
        self.log1m_red_e = _log(1 - self.p_red_e)
        self.log1m_stop_e = _log(1 - self.p_stop_e)
        self.log1m_hold_e = _log(1 - self.p_hold_e)
        self.mu, self.sig = t(p.seg_mu), t(p.seg_sigma)
        self.a = t(p.seg_queue)
        self.log_a, self.log1m_a = _log(self.a), _log(1 - self.a)
        # Queue positions for a red: each segment's start (the clip point), and log Q per light element.
        self.prev_pos = torch.cat([torch.zeros(1, dtype=f64, device=dev), self.pos])
        self.light_prev = torch.cat([torch.zeros(1, dtype=torch.bool, device=dev), self.is_light])
        q_mu = np.where(is_light, p.red_q_log_mean[np.where(is_light, kidx, 0)] if len(p.p_red) else 0.0, 0.0)
        self.q_mu_e = t(q_mu)
        self.q_sig = float(p.red_q_sigma)
        self.r = float(p.queue_exit)
        self.log_r, self.log1m_r = math.log(max(self.r, LOG_FLOOR)), math.log(max(1 - self.r, LOG_FLOOR))
        self.sigma, self.eps = float(p.sigma_ft), float(p.outlier)

        # Episode length tables per element: lights' waits, stops' dwells.
        pmf = torch.zeros((self.n_el, nmax + 1), dtype=f64, device=dev)
        if len(p.p_red):
            pmf[self.is_light] = light_pmf(t(p.red_log_mean), float(p.red_tau), nmax)[self.kidx[self.is_light]]
        if len(p.p_stop):
            pmf[~self.is_light] = dwell_pmf(t(p.dwell_mu), t(p.dwell_sigma), nmax)[self.kidx[~self.is_light]]
        self.pmf = pmf
        # sge[n] = P(N >= n), n = 0 … nmax + 1 (the last is 0).
        sge = torch.flip(torch.cumsum(torch.flip(pmf, [1]), 1), [1])
        self.sge = torch.cat([sge, torch.zeros((self.n_el, 1), dtype=f64, device=dev)], 1)
        self.log_pmf, self.log_sge = _log(pmf), _log(self.sge)
        self.log_cdf = _log(torch.cumsum(pmf, 1))

    # ------------------------------------------------------------------ helpers

    def served(self, x: Tensor, k: Tensor) -> Tensor:
        """Waited for a red at light `k - 1` and not yet past it."""
        return self.light_prev[k] & (x < self.prev_pos[k])

    def segment(self, x: Tensor, k: Tensor) -> Tensor:
        """The segment whose speed law applies: `k - 1` while a red is served, else `k`."""
        return k - self.served(x, k).long()

    def at_segment_start(self, x: Tensor, k: Tensor) -> Tensor:
        """At the start of segment `k`, before the next light's queue (and its atom) is decided."""
        return x == self.prev_pos[k]

    def red_cdf(self, e: Tensor, y: Tensor) -> Tensor:
        """`F(y) = P(Q >= x_e - y)` for light `e`: given red, P(the stop point is at or before y)."""
        gap = (self.pos[e] - y).clamp(min=0)
        return torch.special.ndtr((self.q_mu_e[e] - torch.log(gap)) / self.q_sig)

    def log_approach_survival(self, x: Tensor, k: Tensor) -> Tensor:
        """`log S(x)` on the approach to element `k` if it's a light and `x` is
        part-way along it (not at the segment's start, not red served); else 0."""
        e = k.clamp(0, max(self.n_el - 1, 0))
        on = (k < self.n_el) & self.is_light[e] & ~self.at_segment_start(x, k) & ~self.served(x, k)
        return torch.where(on, torch.log1p(-(self.p_red_e[e] * self.red_cdf(e, x)).clamp(max=1 - 1e-16)),
                           torch.zeros_like(x))

    def light_stop(self, e: Tensor, x: Tensor, pre: Tensor, hi: Tensor, u1: Tensor, u2: Tensor
                   ) -> tuple[Tensor, Tensor]:
        """For a bus at `x` on the approach to light `e` (`pre`: at the
        segment's start) whose step would reach `hi` (at most `x_e`): whether
        it stops for a red in `[x, hi]`, and where (uniforms `u1`, `u2`)."""
        start = self.prev_pos[e]
        f_lo = torch.where(pre, torch.zeros_like(x), self.red_cdf(e, x))
        f_hi = self.red_cdf(e, hi)
        pr = self.p_red_e[e]
        p_stop = (pr * (f_hi - f_lo) / (1 - pr * f_lo).clamp(min=LOG_FLOOR)).clamp(0, 1)
        stop = u1 < p_stop
        f_s = f_lo + u2 * (f_hi - f_lo)
        log_gap = self.q_mu_e[e] - self.q_sig * torch.special.ndtri(f_s.clamp(LOG_FLOOR, 1.0))
        s = self.pos[e] - torch.exp(log_gap)
        s = torch.where(pre & (f_s <= self.red_cdf(e, start)), start, s)  # the clipped queue
        return stop, torch.minimum(torch.maximum(s, x), hi)

    def sched_elements(self, sched: Tensor) -> Tensor:
        """`[B, n_elements]`: each stop element's scheduled departure, -1 for lights."""
        out = torch.full((sched.shape[0], self.n_el), -1, dtype=torch.long, device=sched.device)
        if self.n_el and sched.shape[1]:
            out[:, self.stop_el] = sched
        return out

    def log_departure(self, kind: Tensor, entry: Tensor, el: Tensor, sched_e: Tensor, t_cur: Tensor | int,
                      d: Tensor | int, censored: Tensor | bool) -> Tensor:
        """log P(departure = d | departure >= t_cur) for an episode (or, if
        `censored`, log P(departure >= d | departure >= t_cur))."""
        nmax = self.nmax
        e = el.clamp(0, max(self.n_el - 1, 0))
        n0 = (t_cur - entry).clamp(0, nmax + 1)
        n = (d - entry).clamp(0, nmax)
        n_ge = (d - entry).clamp(0, nmax + 1)
        lp_pmf = self.log_pmf[e, n]
        lp_ge = self.log_sge[e, n_ge]
        lp_ge0 = self.log_sge[e, n0]
        lp_cdf = self.log_cdf[e, (sched_e - entry).clamp(0, nmax)]
        cens = torch.as_tensor(censored, device=e.device)
        d_t = torch.as_tensor(d, device=e.device)
        tc = torch.as_tensor(t_cur, device=e.device)
        ninf = torch.tensor(-math.inf, dtype=torch.float64, device=e.device)
        zero = torch.zeros((), dtype=torch.float64, device=e.device)
        plain = torch.where(cens, lp_ge, lp_pmf) - lp_ge0
        dh_num = torch.where(cens, torch.where(sched_e >= d_t, zero, lp_ge),
                             torch.where(d_t < sched_e, ninf, torch.where(d_t == sched_e, lp_cdf, lp_pmf)))
        dh = dh_num - torch.where(sched_e >= tc, zero, lp_ge0)
        hold = torch.where(cens, torch.where(sched_e >= d_t, zero, ninf), torch.where(d_t == sched_e, zero, ninf))
        return torch.where((kind == LIGHT) | (kind == DWELL), plain, torch.where(kind == DWELL_HOLD, dh, hold))

    # ------------------------------------------------------------------ protocol

    def initial(self, batch: TripBatch, n: int, gen: torch.Generator) -> PState:
        dev, f64 = self.device, torch.float64
        y0 = batch.y[:, 0]
        b = y0.shape[0]
        sig, eps, length = self.sigma, self.eps, self.length
        c_norm = math.log1p(-eps) + _log(ndtr_diff(-y0 / sig, (length - y0) / sig))
        c_unif = torch.full_like(y0, math.log(max(eps, LOG_FLOOR)))
        comps = [c_norm, c_unif]
        n_stops = self.stop_el.numel()
        if n_stops:
            pos_s = self.pos[self.stop_el]
            z = (y0[:, None] - pos_s[None]) / sig
            lp = torch.logaddexp(math.log1p(-eps) - 0.5 * z * z - math.log(sig) - 0.5 * LOG_2PI,
                                 torch.full_like(z, math.log(max(eps, LOG_FLOOR)) - math.log(length)))
            lp = math.log(self.initial_hold_ft) + lp
            comps.append(torch.where(batch.sched > 0, lp, torch.full_like(lp, -math.inf)))
        logits = torch.cat([c[:, None] if c.dim() == 1 else c for c in comps], 1)
        comp = torch.multinomial(torch.softmax(logits, 1), n, replacement=True, generator=gen)
        mean = y0[:, None].expand(b, n)
        x_norm = truncnorm(mean, torch.full_like(mean, sig), torch.zeros_like(mean), torch.full_like(mean, length), gen)
        x_unif = torch.rand((b, n), dtype=f64, device=dev, generator=gen) * length
        x = torch.where(comp == 0, x_norm, x_unif)
        k = torch.searchsorted(self.pos, x.contiguous(), right=True) if self.n_el else torch.zeros_like(comp)
        mode = torch.full_like(comp, MOVE)
        kind = torch.full_like(comp, NONE)
        entry = torch.full_like(comp, -1)
        if n_stops:
            held = comp >= 2
            el = self.stop_el[(comp - 2).clamp(0, n_stops - 1)]
            x = torch.where(held, self.pos[el], x)
            k = torch.where(held, el + 1, k)
            mode = torch.where(held, AT, mode)
            kind = torch.where(held, START, kind)
            entry = torch.where(held, 0, entry)
        return PState(x, k, mode, kind, entry)

    def step(self, s: PState, t: Tensor, sched: Tensor, gen: torch.Generator) -> PState:
        dev, f64 = self.device, torch.float64
        b, n = s.x.shape
        x, k, mode, kind, entry = (f.reshape(-1).clone() for _, f in s.tensors())
        lanes = b * n
        tl = t.repeat_interleave(n)
        lane_b = torch.arange(b, device=dev).repeat_interleave(n)
        sched_e = self.sched_elements(sched)

        # Waiting at an element: depart (and move this step) with the episode's hazard.
        idx = torch.nonzero(mode == AT).reshape(-1)
        if idx.numel():
            el = k[idx] - 1
            lp = self.log_departure(kind[idx], entry[idx], el, sched_e[lane_b[idx], el], tl[idx] - 1, tl[idx] - 1,
                                    False)
            go = idx[torch.rand(idx.numel(), dtype=f64, device=dev, generator=gen) < torch.exp(lp)]
            mode[go], kind[go], entry[go] = MOVE, NONE, -1

        # Queue entry from moving, queue exit (and a move) from queued.
        u = torch.rand(lanes, dtype=f64, device=dev, generator=gen)
        seg = self.segment(x, k)
        from_move, from_queue = mode == MOVE, mode == QUEUE
        enter = from_move & (u < self.a[seg])
        resume = from_queue & (u < self.r)
        mode[enter] = QUEUE
        mode[resume] = MOVE
        mi = torch.nonzero((from_move & ~enter) | resume).reshape(-1)
        if mi.numel():
            sm = seg[mi]
            z = torch.randn(mi.numel(), dtype=f64, device=dev, generator=gen)
            target = x[mi] + torch.exp(self.mu[sm] + self.sig[sm] * z)
            km = k[mi].clone()
            xc = x[mi].clone()  # where the walk through elements has got to
            walking = torch.ones(mi.numel(), dtype=torch.bool, device=dev)
            stopped = torch.zeros(mi.numel(), dtype=torch.bool, device=dev)
            if self.n_el:
                # A served red: pass the light without a check, if the step gets there.
                srv = sm < km
                cross = srv & (self.prev_pos[km] <= target)
                xc = torch.where(cross, self.prev_pos[km], xc)
                walking = ~srv | cross
            while self.n_el:
                walking &= km < self.n_el
                if not bool(walking.any()):
                    break
                e = km.clamp(max=self.n_el - 1)
                light = self.is_light[e]
                li = torch.nonzero(walking & light).reshape(-1)
                si = torch.nonzero(walking & ~light).reshape(-1)
                if li.numel():
                    el, xl, tg = e[li], xc[li], target[li]
                    pe = self.pos[el]
                    u1 = torch.rand(li.numel(), dtype=f64, device=dev, generator=gen)
                    u2 = torch.rand(li.numel(), dtype=f64, device=dev, generator=gen)
                    stop, s_ft = self.light_stop(el, xl, xl == self.prev_pos[el], torch.minimum(tg, pe), u1, u2)
                    sl = mi[li[stop]]
                    mode[sl], x[sl], k[sl] = AT, s_ft[stop], el[stop] + 1
                    kind[sl], entry[sl] = LIGHT, tl[sl]
                    stopped[li[stop]] = True
                    walking[li[stop]] = False
                    passing = ~stop & (pe <= tg)
                    km[li[passing]] = el[passing] + 1
                    xc[li[passing]] = pe[passing]
                    walking[li[~stop & ~passing]] = False
                if si.numel():
                    ec, tg = e[si], target[si]
                    reach = self.pos[ec] <= tg
                    walking[si[~reach]] = False
                    ci, ec = si[reach], ec[reach]
                    lane = mi[ci]
                    u1 = torch.rand(ci.numel(), dtype=f64, device=dev, generator=gen)
                    u2 = torch.rand(ci.numel(), dtype=f64, device=dev, generator=gen)
                    dwell = u1 < self.p_stop_e[ec]
                    hold = u2 < self.p_hold_e[ec]
                    early = tl[lane] < sched_e[lane_b[lane], ec]
                    wait = dwell | (hold & early)
                    kc = torch.where(dwell, torch.where(hold, DWELL_HOLD, DWELL), HOLD)
                    wl = lane[wait]
                    mode[wl], x[wl], k[wl] = AT, self.pos[ec[wait]], ec[wait] + 1
                    kind[wl], entry[wl] = kc[wait], tl[wl]
                    stopped[ci[wait]] = True
                    walking[ci[wait]] = False
                    km[ci[~wait]] = ec[~wait] + 1
                    xc[ci[~wait]] = self.pos[ec[~wait]]
            fi = torch.nonzero(~stopped).reshape(-1)
            lane = mi[fi]
            tg = target[fi]
            done = tg >= self.length
            x[lane] = torch.where(done, torch.full_like(tg, self.length), tg)
            k[lane] = km[fi]
            mode[lane[done]] = DONE
        return PState(x.reshape(b, n), k.reshape(b, n), mode.reshape(b, n), kind.reshape(b, n), entry.reshape(b, n))

    def log_obs(self, s: PState, y: Tensor) -> Tensor:
        z = (y[:, None] - s.x) / self.sigma
        normal = math.log1p(-self.eps) - 0.5 * z * z - math.log(self.sigma) - 0.5 * LOG_2PI
        return torch.logaddexp(normal, torch.full_like(normal, math.log(max(self.eps, LOG_FLOOR)) - math.log(self.length)))

    def positions(self, s: PState) -> Tensor:
        return s.x

    def reference_aux(self, path: PState, batch: TripBatch) -> RefAux:
        n_steps = path.x.shape[0] - 1
        dep = torch.full_like(path.mode, -1)
        at = path.mode == AT
        steps = torch.arange(n_steps + 1, device=path.x.device)
        dep[n_steps] = torch.where(at[n_steps], n_steps, -1)
        for t in range(n_steps - 1, -1, -1):
            same = at[t] & at[t + 1] & (path.entry[t + 1] == path.entry[t]) & (path.k[t + 1] == path.k[t])
            dep[t] = torch.where(same, dep[t + 1], torch.where(at[t], steps[t], -1))
        return RefAux(dep, at & (dep >= batch.last[None]))

    def log_ancestor(self, s: PState, ref_next: PState, t: int, rows: Tensor, aux: Any, batch: TripBatch) -> Tensor:
        assert isinstance(aux, RefAux)
        x, k, mode, kind, entry = s.x, s.k, s.mode, s.kind, s.entry
        rx, rk, rmode, rentry = (f[:, None] for f in (ref_next.x, ref_next.k, ref_next.mode, ref_next.entry))
        t1 = t + 1
        f64 = torch.float64
        sched_e = self.sched_elements(batch.sched[rows])
        ninf = torch.full(x.shape, -math.inf, dtype=f64, device=x.device)
        out = torch.where((mode == DONE) & (rmode == DONE), torch.zeros_like(ninf), ninf)

        # Waiting particles: still waiting with the reference (at the same point), or departing now.
        el = (k - 1).clamp(min=0)
        se = torch.gather(sched_e, 1, el.clamp(max=max(self.n_el - 1, 0))) if self.n_el else torch.full_like(k, -1)
        ref_waiting = (rmode == AT) & (rentry <= t)
        same = (mode == AT) & ref_waiting & (k == rk) & (x == rx)
        dep = aux.departure[t1, rows][:, None]
        cens = aux.censored[t1, rows][:, None]
        out = torch.where(same, self.log_departure(kind, entry, el, se, t, dep, cens), out)
        departing = (mode == AT) & ~ref_waiting
        lp_dep = self.log_departure(kind, entry, el, se, t, t, False)

        origin = (mode == MOVE) | (mode == QUEUE) | departing
        free = (mode == MOVE) | departing
        seg = self.segment(x, k)
        base = torch.where(departing, lp_dep, torch.zeros_like(lp_dep))
        l_draw = base + torch.where(free, self.log1m_a[seg], torch.full_like(base, self.log_r))
        l_stay = base + torch.where(free, self.log_a[seg], torch.full_like(base, self.log1m_r))

        # Log-probability of passing each element at t + 1, cumulated (a light
        # from the start of its approach: 1 - p_red).
        early = t1 < sched_e
        lpass = torch.where(self.is_light[None], self.log1m_red_e[None],
                            self.log1m_stop_e[None] + torch.where(early, self.log1m_hold_e[None],
                                                                   torch.zeros_like(self.log1m_hold_e[None])))
        cum = torch.cat([torch.zeros((lpass.shape[0], 1), dtype=f64, device=x.device), torch.cumsum(lpass, 1)], 1)

        def passes(k_from: Tensor, k_to: Tensor) -> Tensor:
            k_to = k_to.expand_as(k_from).clamp(0, self.n_el)
            return torch.gather(cum, 1, k_to) - torch.gather(cum, 1, k_from.clamp(0, self.n_el))

        # A particle part-way along a light's approach has survived to x: 1 / S(x).
        first = -self.log_approach_survival(x, k)

        mu, sig = self.mu[seg], self.sig[seg]
        queued = origin & (rmode == QUEUE) & (x == rx) & (k == rk)
        out = torch.where(queued, l_stay, out)
        gap = rx - x
        # A reference still serving a red can only come from the same served approach.
        ref_served = self.served(rx, rk)
        # (Surviving the reference's own approach to x', S(x'), is common to all of them.)
        moved = origin & (rmode == MOVE) & (gap > 0) & (k <= rk) & (~ref_served | (k == rk))
        lp_move = l_draw + lognormal_logpdf(gap.clamp(min=1e-12), mu, sig) + passes(k, rk) + first
        out = torch.where(moved, lp_move, out)
        if self.n_el:
            # Reached element f (a stop, or a red's stop point short of light f) and waits there.
            f = (rk - 1).clamp(0, self.n_el - 1)
            reach = rx - x
            entered = origin & (rmode == AT) & (rentry == t1) & (k <= f) & (reach >= 0)
            out = torch.where(entered, l_draw + lognormal_logsf(reach, mu, sig) + passes(k, f) + first, out)
        done = origin & (rmode == DONE)
        lp_done = l_draw + lognormal_logsf(self.length - x, mu, sig) + passes(k, torch.full_like(k, self.n_el)) + first
        return torch.where(done, lp_done, out)

    def continue_reference(self, ref_t: PState, prev: PState, t: int) -> PState:
        cont = (ref_t.mode == AT) & (ref_t.entry < t) & (prev.mode == AT) & (prev.k == ref_t.k) & (prev.x == ref_t.x)
        return PState(ref_t.x, ref_t.k, ref_t.mode, torch.where(cont, prev.kind, ref_t.kind),
                      torch.where(cont, prev.entry, ref_t.entry))
