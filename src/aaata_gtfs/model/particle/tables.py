"""The particle model's per-element arrays and episode-length tables, in numpy.

`ModelTables.build(layout, params)` turns `ParticleParams` into what the
filter (`model.ParticleModel`) and the statistics (`stats.py`) look up:
each element's probabilities and queue-position mean, each segment's step
law, and per element the distribution of a wait's whole seconds `N`
(`light_pmf` for a red, `dwell_pmf` for a dwell) with its survival and
cumulative tables, from which the filter's departure hazards follow.

The normal CDF and its inverse come from `scipy.special` (float64; host
arrays of any shape, nothing to compile), which agrees with
`jax.scipy.special` in the filter to rounding.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import special

from aaata_gtfs.model.particle.layout import ParticleLayout
from aaata_gtfs.model.particle.params import ParticleParams
from aaata_gtfs.model.particle.simulate import element_of_stop

#: Longest wait (whole seconds) in the episode tables; longer waits end there.
NMAX = 1800

#: Prior mass (in feet of the uniform prior) of being held at each early stop
#: at the first observation (the discrete model's one 25 ft cell).
INITIAL_HOLD_FT = 25.0

LOG_FLOOR = 1e-300
LOG_2PI = math.log(2 * math.pi)


def ndtr(x: np.ndarray | float) -> np.ndarray:
    """Φ(x), float64."""
    return np.asarray(special.ndtr(np.asarray(x, dtype=float)))


def ndtri(p: np.ndarray | float) -> np.ndarray:
    """Φ⁻¹(p), float64."""
    return np.asarray(special.ndtri(np.asarray(p, dtype=float)))


def clip_log(x: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(x, LOG_FLOOR))


def ndtr_diff(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
    """Φ(zb) - Φ(za) for za <= zb, accurate in both tails."""
    upper = ndtr(-za) - ndtr(-zb)
    lower = ndtr(zb) - ndtr(za)
    return np.maximum(np.where(za > 0, upper, lower), 0.0)


def lognormal_cdf_diff(a: np.ndarray, b: np.ndarray, mu: np.ndarray, sigma: np.ndarray | float) -> np.ndarray:
    """P(a <= X < b) for log X ~ Normal(mu, sigma), a >= 0."""
    with np.errstate(divide="ignore"):
        return ndtr_diff((np.log(a) - mu) / sigma, (np.log(b) - mu) / sigma)


def truncnorm(mean: np.ndarray, sd: np.ndarray | float, lo: np.ndarray, hi: np.ndarray,
              rng: np.random.Generator) -> np.ndarray:
    """Normal(mean, sd) truncated to [lo, hi] (±inf allowed), by inverse CDF
    on the side of the lower tail (extreme truncations land on the bound)."""
    mean = np.asarray(mean, dtype=float)
    sd = np.broadcast_to(np.asarray(sd, dtype=float), mean.shape)
    a, b = (lo - mean) / sd, (hi - mean) / sd
    flip = a > 0
    a2, b2 = np.where(flip, -b, a), np.where(flip, -a, b)
    pa, pb = ndtr(a2), ndtr(b2)
    u = rng.random(mean.shape)
    z = ndtri(np.clip(pa + u * (pb - pa), LOG_FLOOR, 1 - 1e-16))
    z = np.minimum(np.maximum(z, a2), b2)
    return mean + sd * np.where(flip, -z, z)


def light_pmf(log_mean: np.ndarray, tau: float, nmax: int) -> np.ndarray:
    """`[n_lights, nmax + 1]`: P(floor(W) = n), `W ~ Uniform(0, R)`,
    `log R ~ Normal(log_mean, tau)`; the last column is P(floor(W) >= nmax).

    With c = E[1/R] = exp(-m + τ²/2) and m' = m - τ² (so LN(m)/R = c LN(m')):
    P(N = n) = P_m(n <= R < n+1) - n c P_m'(n <= R < n+1) + c P_m'(R >= n+1)."""
    m = np.asarray(log_mean, dtype=float)[:, None]
    n = np.arange(nmax + 1, dtype=float)[None]
    c = np.exp(-m + tau**2 / 2)
    m2 = m - tau**2
    pmf = (lognormal_cdf_diff(n, n + 1, m, tau) - n * c * lognormal_cdf_diff(n, n + 1, m2, tau)
           + c * ndtr(-(np.log(n + 1) - m2) / tau))
    tail = ndtr(-(math.log(nmax) - m) / tau) - nmax * c * ndtr(-(math.log(nmax) - m2) / tau)
    pmf = np.concatenate([np.maximum(pmf[:, :-1], 0.0), np.maximum(tail, 0.0)], 1)
    return pmf / pmf.sum(1, keepdims=True)


def dwell_pmf(mu: np.ndarray, sigma: np.ndarray, nmax: int) -> np.ndarray:
    """`[n_stops, nmax + 1]`: P(floor(dwell) = n), the last column P(>= nmax)."""
    mu, sigma = np.asarray(mu, dtype=float)[:, None], np.asarray(sigma, dtype=float)[:, None]
    n = np.arange(nmax + 1, dtype=float)[None]
    pmf = lognormal_cdf_diff(n, n + 1, mu, sigma)
    tail = ndtr(-(math.log(nmax) - mu) / sigma)
    pmf = np.concatenate([pmf[:, :-1], tail], 1)
    return pmf / pmf.sum(1, keepdims=True)


@dataclass(frozen=True)
class ModelTables:
    """The particle model at one parameter value on one layout, as arrays
    indexed by element (`[E]`), segment (`[E + 1]`) or both."""

    layout: ParticleLayout
    params: ParticleParams
    nmax: int
    initial_hold_ft: float
    pos: np.ndarray  # [E] element positions
    is_light: np.ndarray  # [E]
    kidx: np.ndarray  # [E] index among the lights or the stops
    stop_el: np.ndarray  # [n_stops] element of each stop
    prev_pos: np.ndarray  # [E + 1] where element segment k starts (element k - 1, 0 for k = 0)
    bounds: np.ndarray  # [n boundaries] speed-law changes between elements
    light_prev: np.ndarray  # [E + 1] element k - 1 is a light
    p_red_e: np.ndarray  # [E] (0 at stops)
    p_stop_e: np.ndarray  # [E] (0 at lights)
    p_hold_e: np.ndarray  # [E] (0 at lights)
    q_mu_e: np.ndarray  # [E] mean log Q per light (0 at stops)
    pmf: np.ndarray  # [E, nmax + 1] P(N = n) of the element's wait (red) or dwell
    sge: np.ndarray  # [E, nmax + 2] P(N >= n), n = 0 … nmax + 1 (the last is 0)
    # Early-aware stops (`ParticleParams.early_dwell`): the same for arrivals before the scheduled
    # departure (equal to the above when off, and at lights).
    p_stop_early_e: np.ndarray  # [E]
    pmf_early: np.ndarray  # [E, nmax + 1]
    sge_early: np.ndarray  # [E, nmax + 2]

    @staticmethod
    def build(layout: ParticleLayout, params: ParticleParams, nmax: int = NMAX,
              initial_hold_ft: float = INITIAL_HOLD_FT) -> "ModelTables":
        p = params
        is_light, kidx = layout.is_light(), layout.kind_index()
        n_el = layout.n_elements

        def per(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
            v = np.asarray(values, dtype=float)
            return np.where(mask, v[np.where(mask, kidx, 0)] if len(v) else 0.0, 0.0)

        def survival(pmf: np.ndarray) -> np.ndarray:
            return np.concatenate([np.flip(np.cumsum(np.flip(pmf, 1), 1), 1), np.zeros((n_el, 1))], 1)

        pmf = np.zeros((n_el, nmax + 1))
        if len(p.p_red):
            pmf[is_light] = light_pmf(p.red_log_mean, float(p.red_tau), nmax)[kidx[is_light]]
        pmf_early = pmf
        if len(p.p_stop):
            pmf[~is_light] = dwell_pmf(p.dwell_mu, p.dwell_sigma, nmax)[kidx[~is_light]]
            if p.early_dwell:
                pmf_early = pmf.copy()
                pmf_early[~is_light] = dwell_pmf(p.dwell_mu_early, p.dwell_sigma_early, nmax)[kidx[~is_light]]
        sge = survival(pmf)
        p_stop_e = per(p.p_stop, ~is_light)
        early = p.early_dwell and len(p.p_stop) > 0
        return ModelTables(
            layout, params, nmax, initial_hold_ft, layout.positions(), is_light, kidx, element_of_stop(layout),
            layout.previous_positions(), layout.boundary_positions(), np.concatenate([[False], is_light]),
            per(p.p_red, is_light), p_stop_e, per(p.p_hold, ~is_light), per(p.red_q_log_mean, is_light),
            pmf, sge, per(p.p_stop_early, ~is_light) if early else p_stop_e, pmf_early if early else pmf,
            survival(pmf_early) if early else sge,
        )

    @property
    def n_el(self) -> int:
        return self.layout.n_elements

    @property
    def length(self) -> float:
        return float(self.layout.length_ft)

    def served(self, x: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Waited for a red at light `k - 1` and not yet past it."""
        return self.light_prev[k] & (x < self.prev_pos[k])

    def segment(self, x: np.ndarray, k: np.ndarray) -> np.ndarray:
        """The element segment a bus is on: `k - 1` while a red is served, else `k`."""
        return k - self.served(x, k).astype(k.dtype)

    def law(self, x: np.ndarray, k: np.ndarray) -> np.ndarray:
        """The speed segment whose parameters apply: the element segment plus the boundaries at or before `x`."""
        return self.segment(x, k) + np.searchsorted(self.bounds, x, side="right").astype(k.dtype)

    def red_cdf(self, e: np.ndarray, y: np.ndarray) -> np.ndarray:
        """`F(y) = P(Q >= x_e - y)` for light `e`: given red, P(the stop point is at or before y)."""
        gap = np.maximum(self.pos[e] - y, 0.0)
        with np.errstate(divide="ignore"):
            return ndtr((self.q_mu_e[e] - np.log(gap)) / float(self.params.red_q_sigma))

    def f_start(self) -> np.ndarray:
        """`[E]` F(the approach's start) per light: the clipped queue's atom (0 at stops)."""
        e = np.arange(self.n_el)
        return np.where(self.is_light, self.red_cdf(e, self.prev_pos[:-1]), 0.0) if self.n_el else np.zeros(0)

    def sched_elements(self, sched: np.ndarray) -> np.ndarray:
        """`[B, E]`: each stop element's scheduled departure, -1 for lights."""
        out = np.full((sched.shape[0], self.n_el), -1, dtype=np.int64)
        if self.n_el and sched.shape[1]:
            out[:, self.stop_el] = sched
        return out
