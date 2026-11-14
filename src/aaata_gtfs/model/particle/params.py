"""The particle model's parameters (numpy), with physical-unit summaries.

See `tasks/particle-model.md` for the model. Per segment `s`: moving steps are
`log D ~ Normal(seg_mu[s], seg_sigma[s])` ft, and a moving bus enters the
queue with probability `seg_queue[s]` per step; a queued bus resumes with
probability `queue_exit` per step. Per light: red with `p_red`, the cycle's
red time `log R ~ Normal(red_log_mean, red_tau)` and the wait `Uniform(0, R)`.
On red, the bus waits at `x_i - Q` short of the light, `log Q ~
Normal(red_q_log_mean, red_q_sigma)` (clipped at the previous element).
Per stop: dwell with `p_stop`, `log dwell ~ Normal(dwell_mu, dwell_sigma)`,
hold for the schedule with `p_hold`. Observations: `(1 - outlier)
Normal(x, sigma_ft) + outlier Uniform(0, L)`.

Optional parts of the observation model (E028; each off at its default, which
is the model above exactly):

- **Held fixes** (`held_still > 0`): every ping after a trip's first repeats
  the previous ping's reported position exactly with probability
  `held_still` if the bus hasn't moved since that ping, `held_moved` if it
  has; otherwise it is a fresh draw from the distribution above. (TheRide's
  AVL reports exactly the same position while a bus stands still: 12% of
  consecutive pings on route 4.) A repeat is a probability mass, not a density.
- **Student-t errors** (`obs_nu > 0`): the non-outlier part is a Student-t
  with `obs_nu` degrees of freedom and scale `sigma_ft` instead of the normal
  (`obs_nu` fixed, not fitted).

Optional parts (E029; each off when its arrays are empty, which is the plain
model exactly):

- **Acceleration from standstill** (`accel_log_factor`, `[K]`): the `a`-th
  moving step (`a = 0 … K - 1`) after the bus last stood still (left an
  element it waited at, or resumed from the queue) is `log D ~
  Normal(seg_mu[s] + accel_log_factor[a], seg_sigma[s])`; from the `K`-th on
  the segment's law. All zeros is the plain model's law (with `K` > 0).
- **Early-aware stops** (`p_stop_early`, `dwell_mu_early`,
  `dwell_sigma_early`, `[n_stops]`): a bus that reaches a stop before its
  scheduled departure dwells with `p_stop_early` and `log dwell ~
  Normal(dwell_mu_early, dwell_sigma_early)`; a late one with `p_stop`,
  `dwell_mu`, `dwell_sigma`. Equal to the late ones is the plain model.

Optional parts of the speed law (E030), each `None` (off) by default, so the
model without them is exactly the plain one:

- `tod_offset` (`[n_tod]`): time-of-day offsets added to every segment's mean
  log step, by the clock time of each second (`TOD_EDGES_H` bins × weekday /
  weekend; `tod_bin`);
- `regime_p` (`[n_segments]`) with `regime_shift`: each visit to a speed
  segment draws a regime, slow with probability `regime_p[s]`, that lasts for
  the visit; a slow bus's mean log step is `regime_shift` lower (higher if
  positive) than a free one's.

So a moving step is `log D ~ Normal(seg_mu[s] + tod_offset[h(t)] + c
regime_shift, seg_sigma[s])` for regime `c` in {0, 1}.

Persistent speed (E027; off by default): a per-trip log speed factor `u ~
N(0, speed_trip_tau²)` and / or a per-second AR(1) deviation `z_t` (stationary
sd `speed_ar_tau`, autocorrelation `speed_ar_rho`) add to every step's mean
log step (`simulate.py`).

With every part on, a moving step is `log D ~ Normal(seg_mu[s] +
accel_log_factor[a] + tod_offset[h(t)] + c regime_shift + u + z_t,
seg_sigma[s])`.
"""

import math
from dataclasses import dataclass, field, fields, replace

import numpy as np

from aaata_gtfs.model.particle.layout import ParticleLayout

FTPS_PER_MPH = 5280 / 3600

#: Time-of-day bin edges (local hours) of `ParticleParams.tod_offset`, per day type.
TOD_EDGES_H = (7.0, 9.0, 12.0, 15.0, 18.0)

#: Number of time-of-day offsets: the bins of `TOD_EDGES_H` for weekdays, then for weekends.
N_TOD = 2 * (len(TOD_EDGES_H) + 1)

#: Seconds in a day: a trip's time code is its start's local seconds after midnight, plus this on weekends.
DAY_S = 86_400


def tod_bin(code: np.ndarray | int, t: np.ndarray | int) -> np.ndarray:
    """The `tod_offset` index of step `t` of trips with time code `code`
    (`data.tod_code`): the bin of the clock time, with the start's day type."""
    code = np.asarray(code)
    clock = (code % DAY_S + np.asarray(t)) % DAY_S
    edges = np.asarray(TOD_EDGES_H) * 3600
    return (code // DAY_S) * (len(edges) + 1) + np.searchsorted(edges, clock, side="right")


@dataclass(frozen=True)
class ParticleParams:
    seg_mu: np.ndarray  # [n_segments] mean log step (ft) while moving
    seg_sigma: np.ndarray  # [n_segments]
    seg_queue: np.ndarray  # [n_segments] a_s: P(enter the queue) per moving step
    queue_exit: float  # r: P(resume) per queued step
    p_red: np.ndarray  # [n_lights]
    red_log_mean: np.ndarray  # [n_lights] log of the median red time R (s)
    red_tau: float  # sd of log R, shared
    red_q_log_mean: np.ndarray  # [n_lights] log of the median queue position Q (ft short of the light)
    red_q_sigma: float  # sd of log Q, shared
    p_stop: np.ndarray  # [n_stops]
    dwell_mu: np.ndarray  # [n_stops] mean log dwell (s)
    dwell_sigma: np.ndarray  # [n_stops]
    p_hold: np.ndarray  # [n_stops]
    sigma_ft: float
    outlier: float
    held_still: float = 0.0  # P(a ping repeats the previous one exactly | not moved since); 0: off
    held_moved: float = 0.0  # ... | moved since
    obs_nu: float = 0.0  # Student-t degrees of freedom of the errors; 0: normal
    accel_log_factor: np.ndarray = field(default_factory=lambda: np.zeros(0))  # [K], or empty: off
    p_stop_early: np.ndarray = field(default_factory=lambda: np.zeros(0))  # [n_stops], or empty: off
    dwell_mu_early: np.ndarray = field(default_factory=lambda: np.zeros(0))
    dwell_sigma_early: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tod_offset: np.ndarray | None = None  # [N_TOD] added to the mean log step (off: None)
    regime_p: np.ndarray | None = None  # [n_segments] P(slow) per segment visit (off: None)
    regime_shift: float = 0.0  # mean log step of the slow regime minus the free one's
    speed_trip_tau: float = 0.0  # sd of the per-trip log speed factor u (0: off)
    speed_ar_rho: float = 0.0  # per-second autocorrelation of the AR(1) log speed deviation z
    speed_ar_tau: float = 0.0  # stationary sd of z (0: off)

    @property
    def held(self) -> bool:
        """Whether the held-fix part of the observation model is on."""
        return self.held_still > 0

    @property
    def regimes(self) -> bool:
        return self.regime_p is not None

    @property
    def speed_trip(self) -> bool:
        """The per-trip speed factor is part of the model."""
        return self.speed_trip_tau > 0

    @property
    def speed_ar(self) -> bool:
        """The AR(1) speed deviation is part of the model."""
        return self.speed_ar_tau > 0

    @property
    def n_accel(self) -> int:
        """K: the steps after a standstill with their own speed factor (0: off)."""
        return len(self.accel_log_factor)

    @property
    def early_dwell(self) -> bool:
        """Whether early arrivals at stops have their own P(dwell) and dwell law."""
        return len(self.p_stop_early) > 0

    def stop_arrays(self, early: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`(p_stop, dwell_mu, dwell_sigma)` for arrivals before (`early`) or after the scheduled departure."""
        if early and self.early_dwell:
            return self.p_stop_early, self.dwell_mu_early, self.dwell_sigma_early
        return self.p_stop, self.dwell_mu, self.dwell_sigma

    def with_accel(self, k: int, accel_ftps2: float | None = None, cruise_ftps: float = 30.0) -> "ParticleParams":
        """The same model with acceleration from standstill over `k` steps: every factor 1 (nothing changes
        yet), or with `accel_ftps2`, `accel_start_factors`' constant-acceleration profile."""
        f = np.zeros(k) if accel_ftps2 is None else accel_start_factors(k, accel_ftps2, cruise_ftps)
        return replace(self, accel_log_factor=f)

    def with_early_dwell(self) -> "ParticleParams":
        """The same model with early-aware stops, the early parameters equal to the late ones."""
        return replace(self, p_stop_early=np.array(self.p_stop, dtype=float),
                       dwell_mu_early=np.array(self.dwell_mu, dtype=float),
                       dwell_sigma_early=np.array(self.dwell_sigma, dtype=float))

    def as_dict(self) -> dict[str, np.ndarray]:
        return {f.name: np.asarray(getattr(self, f.name), dtype=float) for f in fields(self)
                if getattr(self, f.name) is not None}

    @staticmethod
    def from_dict(d: dict[str, np.ndarray], prefix: str = "") -> "ParticleParams":
        """From `as_dict`'s arrays (e.g. an .npz), keys optionally prefixed."""
        def a(name: str) -> np.ndarray:
            return np.asarray(d[prefix + name], dtype=float)

        p_red = a("p_red")
        if prefix + "red_q_log_mean" in d:
            q_mean, q_sigma = a("red_q_log_mean"), float(a("red_q_sigma"))
        else:  # saved before the queue position existed: buses waited at the light
            q_mean, q_sigma = np.full(len(p_red), math.log(0.01)), 0.01

        def opt(name: str) -> np.ndarray:  # optional array parts: absent in older files (off)
            return a(name) if prefix + name in d else np.zeros(0)

        return ParticleParams(
            a("seg_mu"), a("seg_sigma"), a("seg_queue"), float(a("queue_exit")), p_red, a("red_log_mean"),
            float(a("red_tau")), q_mean, q_sigma, a("p_stop"), a("dwell_mu"), a("dwell_sigma"), a("p_hold"),
            float(a("sigma_ft")), float(a("outlier")),
            accel_log_factor=opt("accel_log_factor"), p_stop_early=opt("p_stop_early"),
            dwell_mu_early=opt("dwell_mu_early"), dwell_sigma_early=opt("dwell_sigma_early"),
            tod_offset=a("tod_offset") if prefix + "tod_offset" in d else None,
            regime_p=a("regime_p") if prefix + "regime_p" in d else None,
            regime_shift=float(a("regime_shift")) if prefix + "regime_shift" in d else 0.0,
            **{k: float(a(k)) for k in ("held_still", "held_moved", "obs_nu", "speed_trip_tau", "speed_ar_rho",
                                        "speed_ar_tau") if prefix + k in d},
        )

    # ------------------------------------------------------------ physical units

    def moving_speed_mph(self) -> np.ndarray:
        """Mean speed while moving: E[D] per 1 s step (in the free regime, with no time-of-day offset)."""
        return np.exp(self.seg_mu + self.seg_sigma**2 / 2) / FTPS_PER_MPH

    def effective_speed_mph(self) -> np.ndarray:
        """Mean speed with queueing: a step moves with long-run probability r / (a + r)."""
        r = self.queue_exit
        return self.moving_speed_mph() * r / (self.seg_queue + r)

    def mean_red_s(self) -> np.ndarray:
        """Mean red time E[R] (s)."""
        return np.exp(self.red_log_mean + self.red_tau**2 / 2)

    def mean_red_wait_s(self) -> np.ndarray:
        """Mean wait given red: E[R] / 2."""
        return self.mean_red_s() / 2

    def median_red_q_ft(self) -> np.ndarray:
        """Median distance short of the light where a bus waits for a red (ft)."""
        return np.exp(self.red_q_log_mean)

    def mean_dwell_s(self, early: bool = False) -> np.ndarray:
        _, mu, sig = self.stop_arrays(early)
        return np.exp(mu + sig**2 / 2)

    def accel_factor(self) -> np.ndarray:
        """`[K]`: each step after a standstill as a share of the segment's step (median)."""
        return np.exp(self.accel_log_factor)

    def light_delay_s(self) -> np.ndarray:
        return self.p_red * self.mean_red_wait_s()

    def stop_delay_s(self) -> np.ndarray:
        return self.p_stop * self.mean_dwell_s()


def accel_start_factors(k: int, accel_ftps2: float = 4.0, cruise_ftps: float = 30.0) -> np.ndarray:
    """`[k]` log speed factors of a bus accelerating at `accel_ftps2` from rest to `cruise_ftps`: its `a`-th
    second covers `accel_ftps2 (a + 1/2)` ft, as a share of a cruising second (at most 1). Buses accelerate at
    ~3–5 ft/s² (TCQSM; tasks/particle-model.md, "Stops, dwells, holds and signals")."""
    a = np.arange(k, dtype=float)
    return np.log(np.minimum(accel_ftps2 * (a + 0.5) / cruise_ftps, 1.0))


def uninformed_params(layout: ParticleLayout) -> ParticleParams:
    """Starting values that know nothing about the route, as the discrete
    study's: every probability 1/2 (queueing 0.1 / 0.5), 25 mph moving with a
    50% spread, 60 s median red times, waits for a red a median 100 ft short
    of the light (log sd 0.7), 20 s median dwells, 50 ft noise."""
    return uninformed_sized(layout.n_segments, len(layout.lights), len(layout.stops))


def uninformed_sized(s: int, n_lights: int, n_stops: int) -> ParticleParams:
    """`uninformed_params` for `s` speed segments, `n_lights` lights and
    `n_stops` stops (e.g. the rows of parameters shared through a network)."""
    sig = 0.5
    return ParticleParams(
        seg_mu=np.full(s, np.log(25 * FTPS_PER_MPH) - sig**2 / 2),
        seg_sigma=np.full(s, sig),
        seg_queue=np.full(s, 0.1),
        queue_exit=0.5,
        p_red=np.full(n_lights, 0.5),
        red_log_mean=np.full(n_lights, np.log(60.0)),
        red_tau=0.5,
        red_q_log_mean=np.full(n_lights, np.log(100.0)),
        red_q_sigma=0.7,
        p_stop=np.full(n_stops, 0.5),
        dwell_mu=np.full(n_stops, np.log(20.0)),
        dwell_sigma=np.full(n_stops, 0.7),
        p_hold=np.full(n_stops, 0.5),
        sigma_ft=50.0,
        outlier=0.01,
    )


def p_hold_truths(rng: np.random.Generator, n: int) -> np.ndarray:
    """`n` hold probabilities, cycling through near 0, near 1 and in between
    (in a random order), so every kind appears once n >= 3."""
    kinds = rng.permutation(np.arange(n) % 3)
    near0, near1, mid = rng.uniform(0.0, 0.05, n), rng.uniform(0.95, 1.0, n), rng.uniform(0.2, 0.8, n)
    return np.where(kinds == 0, near0, np.where(kinds == 1, near1, mid))


def random_params(
    layout: ParticleLayout,
    rng: np.random.Generator,
    speed_mph: tuple[float, float] = (5.0, 40.0),
    step_sigma: tuple[float, float] = (0.15, 0.5),
    queue_entry: tuple[float, float] = (0.005, 0.06),
    queue_exit: tuple[float, float] = (0.1, 0.3),
    p_red: tuple[float, float] = (0.2, 0.7),
    red_wait_s: tuple[float, float] = (15.0, 60.0),
    red_tau: float = 0.3,
    p_stop: tuple[float, float] = (0.2, 0.9),
    dwell_s: tuple[float, float] = (8.0, 40.0),
    dwell_sigma: tuple[float, float] = (0.3, 0.8),
    sigma_ft: float = 20.0,
    outlier: float = 0.01,
    red_q_ft: tuple[float, float] = (30.0, 300.0),
    red_q_sigma: float = 0.5,
    q_rng: np.random.Generator | None = None,
) -> ParticleParams:
    """Physically varied true parameters for a recovery study (each element's
    value uniform on its range; mean waits and dwells as in the discrete study,
    speeds are while moving, so slow traffic comes from queueing). The median
    queue position of each light is log-uniform on `red_q_ft`, drawn last (from
    `q_rng` if given, so the other truths don't depend on it)."""
    s, n_lights, n_stops = layout.n_segments, len(layout.lights), len(layout.stops)
    sig = rng.uniform(*step_sigma, s)
    mean_ftps = rng.uniform(*speed_mph, s) * FTPS_PER_MPH
    mean_red = 2 * rng.uniform(*red_wait_s, n_lights)
    d_sig = rng.uniform(*dwell_sigma, n_stops)
    mean_dwell = rng.uniform(*dwell_s, n_stops)
    qr = rng if q_rng is None else q_rng
    return ParticleParams(
        seg_mu=np.log(mean_ftps) - sig**2 / 2,
        seg_sigma=sig,
        seg_queue=rng.uniform(*queue_entry, s),
        queue_exit=float(rng.uniform(*queue_exit)),
        p_red=rng.uniform(*p_red, n_lights),
        red_log_mean=np.log(mean_red) - red_tau**2 / 2,
        red_tau=red_tau,
        p_stop=rng.uniform(*p_stop, n_stops),
        dwell_mu=np.log(mean_dwell) - d_sig**2 / 2,
        dwell_sigma=d_sig,
        p_hold=p_hold_truths(rng, n_stops),
        sigma_ft=sigma_ft,
        outlier=outlier,
        red_q_log_mean=np.log(red_q_ft[0]) + (np.log(red_q_ft[1]) - np.log(red_q_ft[0])) * qr.random(n_lights),
        red_q_sigma=red_q_sigma,
    )


#: Starting values of the regimes: P(slow) per segment visit and the slow regime's log speed ratio.
REGIME_P0 = 0.2
REGIME_SHIFT0 = math.log(0.5)


def with_speed_parts(p: ParticleParams, tod: bool = False, regimes: bool = False,
                     regime_p0: float = REGIME_P0, regime_shift0: float = REGIME_SHIFT0) -> ParticleParams:
    """`p` with the optional parts of the speed law turned on (if not already),
    at starting values: zero time-of-day offsets; regimes slow with
    `regime_p0` per visit, `regime_shift0` lower in mean log step. With both
    off, `p` unchanged."""
    out = p
    if tod and out.tod_offset is None:
        out = replace(out, tod_offset=np.zeros(N_TOD))
    if regimes and out.regime_p is None:
        out = replace(out, regime_p=np.full(len(p.seg_mu), regime_p0), regime_shift=regime_shift0)
    return out
