"""The particle model's exact continuous-space simulator (numpy; the reference).

One step is one second. A bus's state at the end of step `t` is its position
`x` (ft, continuous), `k` (the elements it has dealt with: the next element
is `elements[k]`), and its mode:

- `MOVE`: free to move. In step `t` it enters the queue with probability
  `seg_queue[s]` (no movement), else it advances `D`, `log D ~
  Normal(seg_mu[s], seg_sigma[s])`, where `s` is the speed segment it starts
  the step on: its element segment (below) plus the layout's `boundaries`
  at or before `x` (`s = k` on a layout without boundaries). A step that
  crosses a boundary isn't affected by it.
  With the persistent speed parts (`ParticleParams.speed_trip` /
  `speed_ar`) the mean is shifted by the trip's factor `u` and the AR(1)
  deviation `z_t`: `log D ~ Normal(seg_mu[s] + u + z_t, seg_sigma[s])`. `u` is
  drawn once at the start; `z_0` at the start and `z_t` at the beginning of
  every step `t`, before anything else and whatever the mode (so `z` evolves
  through waits, queues and after the end alike).
- `QUEUE`: stopped in traffic at `x`; each step it resumes (and advances
  `D` in that step) with probability `queue_exit`, else stays.
- `AT`: at element `k - 1` in an *episode* of kind `kind`, which it entered
  (reached) at step `entry`. It stays there up to and including its
  departure step `d`, and moves again in step `d + 1`.
- `DONE`: at the end of the trip (absorbing).

Optional parts of the speed law (`ParticleParams`, off by default):

- **time-of-day offsets**: step `t`'s mean log step adds
  `tod_offset[tod_bin(start_tod, t)]` (the clock time at the step's end);
- **regimes per segment visit**: the bus is in regime `c` (0 free, 1 slow),
  which adds `c regime_shift` to the mean log step. A regime is drawn (slow
  with `regime_p[s]`) at the start for the speed segment `s` the bus is on,
  and again whenever a step ends on a different speed segment from the one
  it started on (`law_of`), unless the trip has ended. So it lasts for the
  visit: through queues, a wait for a red (still segment `i`) and the dwell
  at a stop (drawn on arrival, for the segment after it). Segments crossed
  within one step get none (they'd make no difference); at the end of the
  trip the regime is set to 0.

Crossing elements within a step: if `[x, x + D]` contains element `e`, the bus
reaches it in that step and decides whether to wait:

- a light is red with `p_red`; then `log R ~ Normal(red_log_mean, red_tau)`
  (the cycle's red time), `W ~ Uniform(0, R)`, and `d = entry + floor(W)`.
  The bus waits for a red **short of the light**, at `s = x_i - Q` with
  `log Q ~ Normal(red_q_log_mean, red_q_sigma)`, clipped at the previous
  element's distance (`ParticleLayout.previous_positions`; 0 before the first
  element). Red and `Q` are drawn when the bus first needs them on the
  approach to the light (or, for a trip started part-way along it, given
  that it hasn't stopped yet), and it stops in the step that reaches `s`
  (`s` may be where the step starts: a clipped queue). After the wait it has
  dealt with the light (`k = i + 1`) but is still short of it: the **red is
  served**, and it moves on at the approach's speed law (segment `i`) and
  passes the light without a second check. So a bus is on segment `k - 1`
  while element `k - 1` is a light and `x < x_{k-1}` (`served`), else on `k`;
- at a stop the bus dwells with `p_stop` (`log dwell ~ Normal(dwell_mu,
  dwell_sigma)`, ready at `entry + floor(dwell)`), and independently chooses
  to hold for the schedule with `p_hold`: then `d = max(ready, scheduled
  departure)`. With a hold but no dwell, it waits only if early (`entry <
  scheduled`), until the scheduled departure.

So a wait costs the rest of the arrival second plus `floor(W)` whole seconds.
Otherwise the bus carries on through the element, checking any further ones
in the same step. Reaching `length_ft` ends the trip.

Episode kinds: `LIGHT`, `DWELL` (dwell, no hold), `DWELL_HOLD`, `HOLD` (hold
only, early), `START` (held at an early stop at the first observation; not a
model choice, so it's left out of the statistics).

Optional parts (`ParticleParams`; off by default, the plain model exactly):

- **Acceleration from standstill** (`accel_log_factor`, `K` steps): the
  bus's `a`-th moving step after it last stood still (`a = 0` is the step
  after an episode's departure step, or the step it resumes from the queue
  in) draws `log D ~ Normal(seg_mu[s] + accel_log_factor[a], seg_sigma[s])`
  while `a < K`. In the state, a `MOVE` bus within that zone carries the
  step it started moving in as `entry` (else -1): after step `t` it's kept
  while step `t + 1` is still in the zone (`t + 1 - entry < K`), so the
  state stays Markov. Entering the queue ends the zone.
- **Early-aware stops** (`p_stop_early`, ...): at a stop reached before its
  scheduled departure (`t < scheduled`), the dwell choice and dwell length
  use the early parameters.

The filters' model (`model.py`, JAX) propagates the same chain with the
waits integrated out (per-step departure hazards); `test_particle.py`
checks that the two agree in distribution.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from aaata_gtfs.model.chain import NO_HOLD
from aaata_gtfs.model.particle.layout import ParticleLayout
from aaata_gtfs.model.particle.params import ParticleParams, tod_bin

MOVE, QUEUE, AT, DONE = 0, 1, 2, 3
NONE, LIGHT, DWELL, DWELL_HOLD, HOLD, START = -1, 0, 1, 2, 3, 4


@dataclass(frozen=True)
class Episode:
    """A wait at an element: from `entry` (the step it was reached) to
    `departure` (the last step there)."""

    element: int
    kind: int
    entry: int
    departure: int
    whole_s: int  # floor of the wait or dwell (-1 for HOLD and START)
    red_s: float  # the cycle's red time R (lights; nan otherwise)
    wait_s: float  # W (lights) or the dwell (stops); nan for HOLD and START
    position_ft: float = float("nan")  # where it waited (lights: the clipped x_i - Q)
    queue_ft: float = float("nan")  # lights: the drawn Q (before clipping)


@dataclass(frozen=True)
class Arrival:
    """Every element reached, with every choice drawn there (None if n/a)."""

    element: int
    step: int
    red: bool | None
    dwell: bool | None
    hold: bool | None
    early: bool | None  # stops: reached before the scheduled departure
    queue_ft: float | None = None  # a red: the drawn Q
    clipped: bool | None = None  # a red: Q reached back past the previous element


@dataclass(frozen=True)
class SimPath:
    """A simulated trip, every second (`x`, `k`, `mode`, `kind`, `entry` are
    `[T + 1]`, in the particle filter's encoding), with every latent choice."""

    x: np.ndarray
    k: np.ndarray
    mode: np.ndarray
    kind: np.ndarray
    entry: np.ndarray
    episodes: tuple[Episode, ...]
    arrivals: tuple[Arrival, ...]
    log_steps: np.ndarray  # log D of every step drawn
    step_segments: np.ndarray  # the speed segment of each
    step_accel: np.ndarray | None = None  # the step's index a after a standstill (-1: the segment's own law)
    regime: np.ndarray | None = None  # [T + 1] the regime at the end of each step (regimes on)
    step_regimes: np.ndarray | None = None  # the regime of each step drawn (regimes on)
    step_tods: np.ndarray | None = None  # the time-of-day bin of each step drawn (offsets on)
    speed_u: float = 0.0  # the trip's log speed factor (0 without that part)
    speed_z: np.ndarray | None = None  # [T + 1] the AR(1) log speed deviation (None without that part)
    step_shift: np.ndarray = field(default_factory=lambda: np.zeros(0))  # u + z_t of every step drawn (log D's mean is seg_mu + this)

    @property
    def n_steps(self) -> int:
        return len(self.x) - 1


def served(layout: ParticleLayout, x: float, k: int) -> bool:
    """Whether a bus at `x` with `k` elements dealt with has waited for a red
    at light `k - 1` and not yet passed it."""
    return k >= 1 and layout.elements[k - 1].kind == "light" and x < layout.elements[k - 1].dist_ft


def law_of(layout: ParticleLayout, x: float, k: int) -> int:
    """The speed segment whose law applies to a bus at `x` with `k` elements
    dealt with: its element segment (`k - 1` while a red is served, else `k`)
    plus the layout's boundaries at or before `x`."""
    return (k - 1 if served(layout, x, k) else k) + int(np.searchsorted(layout.boundary_positions(), x, side="right"))


def element_of_stop(layout: ParticleLayout) -> np.ndarray:
    """The element index of each stop."""
    return np.array([i for i, e in enumerate(layout.elements) if e.kind == "stop"], dtype=int)


def simulate_path(
    layout: ParticleLayout,
    params: ParticleParams,
    sched_steps: Sequence[int] | np.ndarray,
    rng: np.random.Generator,
    max_steps: int = 20_000,
    linger: int = 60,
    start: tuple[float, int | None] | None = None,
    start_tod: int = 0,
    speed: tuple[float, float] | None = None,
) -> SimPath:
    """A trip from the start: held at the first stop until its scheduled
    departure if that's after step 0, else moving from 0. It runs until
    `linger` steps after reaching the end (or `max_steps`).

    `start = (x, j)` starts it elsewhere instead: held at stop `j` (until
    its scheduled departure), or moving at `x` if `j` is None. `start_tod`:
    the trip's time code (`data.tod_code`), for time-of-day offsets.

    `speed = (u, z_0)` sets the persistent speed state at the start instead
    of drawing it from its prior (the parts that are off stay 0)."""
    p = params
    pos, is_light, kidx = layout.positions(), layout.is_light(), layout.kind_index()
    prev_pos = layout.previous_positions()
    bounds = layout.boundary_positions()
    n_el, length = layout.n_elements, layout.length_ft
    stop_el = element_of_stop(layout)
    sched = np.asarray(sched_steps, dtype=int)
    normal = NormalDist()

    # The red / queue outcome of the light being approached: (element, red, s, Q).
    plan: tuple[int, bool, float, float] | None = None

    def draw_light(e: int, after_ft: float | None = None) -> tuple[int, bool, float, float]:
        """Red and Q for light `e`; given the stop point is past `after_ft` (a start part-way along)."""
        i = int(kidx[e])
        mu, sig = float(p.red_q_log_mean[i]), float(p.red_q_sigma)
        if after_ft is None:
            red = bool(rng.random() < p.p_red[i])
            q = float(np.exp(mu + sig * rng.standard_normal()))
        else:
            g0 = float(pos[e]) - after_ft
            below = normal.cdf((math.log(g0) - mu) / sig) if g0 > 0 else 0.0  # P(Q < g0)
            red = bool(rng.random() * (1 - p.p_red[i] * (1 - below)) < p.p_red[i] * below)
            u = min(max(rng.random() * below, 1e-300), 1 - 1e-16)
            q = float(np.exp(mu + sig * normal.inv_cdf(u))) if red else float("nan")
        return e, red, max(float(pos[e]) - q, float(prev_pos[e])) if red else float("nan"), q

    episodes: list[Episode] = []
    arrivals: list[Arrival] = []
    log_steps: list[float] = []
    step_segments: list[int] = []
    step_accel: list[int] = []
    n_acc = p.n_accel
    acc = np.asarray(p.accel_log_factor, dtype=float)
    since = -1  # the step the bus started moving in after its last standstill (acceleration), else -1
    shifts: list[float] = []
    # The persistent speed state (drawn only for the parts that are on, so the plain model's draws are unchanged).
    u = z = 0.0
    if p.speed_trip:
        u = float(speed[0]) if speed is not None else float(p.speed_trip_tau * rng.standard_normal())
    if p.speed_ar:
        z = float(speed[1]) if speed is not None else float(p.speed_ar_tau * rng.standard_normal())
    ar_sd = float(p.speed_ar_tau * math.sqrt(max(1 - p.speed_ar_rho**2, 0.0)))
    zs = [z]
    if start is not None:
        x0, j0 = start
        if j0 is not None:
            e0 = int(stop_el[j0])
            x, k, mode, kind, entry, dep = float(pos[e0]), e0 + 1, AT, START, 0, int(sched[j0])
            episodes.append(Episode(e0, START, 0, dep, -1, float("nan"), float("nan")))
        else:
            x, k, mode, kind, entry, dep = x0, int(np.searchsorted(pos, x0, side="right")), MOVE, NONE, -1, -1
            if k < n_el and is_light[k] and x0 > prev_pos[k]:
                plan = draw_light(k, x0)
    elif len(stop_el) and sched[0] > 0:
        e0 = int(stop_el[0])
        x, k, mode, kind, entry, dep = float(pos[e0]), e0 + 1, AT, START, 0, int(sched[0])
        episodes.append(Episode(e0, START, 0, dep, -1, float("nan"), float("nan")))
    else:
        x, k, mode, kind, entry, dep = 0.0, int(np.searchsorted(pos, 0.0, side="right")), MOVE, NONE, -1, -1
    regimes = p.regime_p is not None
    regime_p = np.zeros(layout.n_segments) if p.regime_p is None else np.asarray(p.regime_p)
    tod = p.tod_offset
    c = int(rng.random() < regime_p[law_of(layout, x, k)]) if regimes else 0
    xs, ks, modes, kinds, entries, cs = [x], [k], [mode], [kind], [entry], [c]
    step_regimes: list[int] = []
    step_tods: list[int] = []
    done_steps = 0
    for t in range(1, max_steps + 1):
        if p.speed_ar:
            z = float(p.speed_ar_rho * z + ar_sd * rng.standard_normal())
        zs.append(z)
        moving = False
        if mode == AT:
            if t - 1 == dep:
                mode, kind, entry = MOVE, NONE, -1
                since = t if n_acc else -1
            else:
                moving = None  # still waiting
        serving = served(layout, x, k)
        seg = (k - 1 if serving else k) + int(np.searchsorted(bounds, x, side="right"))  # the speed segment
        if mode == DONE:
            done_steps += 1
        elif mode == QUEUE:
            moving = rng.random() < p.queue_exit
            if moving:
                mode = MOVE
                since = t if n_acc else -1
        elif mode == MOVE:
            if rng.random() < p.seg_queue[seg]:
                mode = QUEUE
                since = -1
            else:
                moving = True
        if moving:
            a_idx = t - since if since >= 0 and t - since < n_acc else -1
            mean = float(p.seg_mu[seg]) + c * p.regime_shift + (acc[a_idx] if a_idx >= 0 else 0.0)
            if tod is not None:
                h = int(tod_bin(start_tod, t))
                mean += float(tod[h])
                step_tods.append(h)
            log_d = mean + u + z + p.seg_sigma[seg] * rng.standard_normal()
            log_steps.append(float(log_d))
            step_segments.append(seg)
            step_accel.append(a_idx)
            step_regimes.append(c)
            shifts.append(u + z)
            target = x + float(np.exp(log_d))
            stopped = False
            walking = True
            if serving:  # red served: pass the light without a check, if the step gets there
                walking = bool(pos[k - 1] <= target)
            while walking and k < n_el:
                e = k
                i = int(kidx[e])
                if is_light[e]:
                    if plan is None or plan[0] != e:
                        plan = draw_light(e)
                    _, red, s_ft, q_ft = plan
                    if red and s_ft <= target:
                        r_s = float(np.exp(p.red_log_mean[i] + p.red_tau * rng.standard_normal()))
                        w_s = float(rng.uniform(0, r_s))
                        n = int(np.floor(w_s))
                        arrivals.append(Arrival(e, t, True, None, None, None, q_ft,
                                                bool(q_ft >= pos[e] - prev_pos[e])))
                        x, k, mode, kind, entry, dep = s_ft, e + 1, AT, LIGHT, t, t + n
                        episodes.append(Episode(e, LIGHT, t, dep, n, r_s, w_s, s_ft, q_ft))
                        plan, stopped = None, True
                        break
                    if pos[e] > target:
                        break
                    arrivals.append(Arrival(e, t, False, None, None, None))
                    plan = None
                else:
                    if pos[e] > target:
                        break
                    early = bool(t < sched[i])
                    p_stop, d_mu, d_sig = p.stop_arrays(early)
                    dwell = bool(rng.random() < p_stop[i])
                    hold = bool(rng.random() < p.p_hold[i])
                    arrivals.append(Arrival(e, t, None, dwell, hold, early))
                    if dwell:
                        d_s = float(np.exp(d_mu[i] + d_sig[i] * rng.standard_normal()))
                        n = int(np.floor(d_s))
                        dep = max(t + n, int(sched[i])) if hold else t + n
                        kind = DWELL_HOLD if hold else DWELL
                        x, k, mode, entry = float(pos[e]), e + 1, AT, t
                        episodes.append(Episode(e, kind, t, dep, n, float("nan"), d_s, float(pos[e])))
                        stopped = True
                        break
                    if hold and early:
                        dep = int(sched[i])
                        x, k, mode, kind, entry = float(pos[e]), e + 1, AT, HOLD, t
                        episodes.append(Episode(e, HOLD, t, dep, -1, float("nan"), float("nan"), float(pos[e])))
                        stopped = True
                        break
                k = e + 1
            if not stopped:
                if target >= length:
                    x, mode = length, DONE
                else:
                    x = target
        if mode != MOVE or (since >= 0 and t + 1 - since >= n_acc):
            since = -1  # standing, done, or the next step is past the acceleration zone
        if regimes and mode == DONE:
            c = 0
        elif regimes:
            new = law_of(layout, x, k)
            if new != seg:
                c = int(rng.random() < regime_p[new])
        cs.append(c)
        xs.append(x)
        ks.append(k)
        modes.append(mode)
        kinds.append(kind)
        entries.append(entry if mode == AT else since)
        if mode == DONE and done_steps >= linger:
            break
    return SimPath(
        np.array(xs), np.array(ks), np.array(modes), np.array(kinds), np.array(entries),
        tuple(episodes), tuple(arrivals), np.array(log_steps), np.array(step_segments, dtype=int),
        step_accel=np.array(step_accel, dtype=int),
        regime=np.array(cs) if regimes else None, step_regimes=np.array(step_regimes, dtype=int) if regimes else None,
        step_tods=np.array(step_tods, dtype=int) if tod is not None else None,
        speed_u=u, speed_z=np.array(zs) if p.speed_ar else None, step_shift=np.array(shifts),
    )


def observe(path: SimPath, steps: Sequence[int] | np.ndarray, params: ParticleParams, length_ft: float,
            rng: np.random.Generator) -> np.ndarray:
    """Noisy distances at the given (increasing) steps: `(1 - outlier)` the
    position plus a normal error (Student-t with `obs_nu` degrees of freedom,
    as a scale mixture, if `obs_nu > 0`), `outlier` uniform on the route; with
    held fixes, each ping after the first instead repeats the previous ping
    exactly with probability `held_still` if the bus hasn't moved since it,
    `held_moved` if it has."""
    steps = np.asarray(steps, dtype=int)
    x = path.x[steps]
    n = len(x)
    outlier = rng.random(n) < params.outlier
    uniform, err = rng.uniform(0, length_ft, n), rng.standard_normal(n)
    if params.obs_nu > 0:
        err = err / np.sqrt(rng.gamma(params.obs_nu / 2, 2 / params.obs_nu, n))
    y = np.where(outlier, uniform, x + params.sigma_ft * err)
    if params.held:
        u = rng.random(n)
        for j in range(1, n):
            still = path.x[steps[j]] == path.x[steps[j - 1]]
            if u[j] < (params.held_still if still else params.held_moved):
                y[j] = y[j - 1]
    return y


def nominal_departures(layout: ParticleLayout, params: ParticleParams, rng: np.random.Generator,
                       n_pilots: int = 20) -> np.ndarray:
    """Median step at which a bus with no holds, moving from 0 at step 0, leaves
    each stop (0 for the first)."""
    stop_el = element_of_stop(layout)
    no_holds = np.full(len(stop_el), NO_HOLD)
    out = np.zeros((n_pilots, len(stop_el)))
    for r in range(n_pilots):
        path = simulate_path(layout, params, no_holds, rng, linger=1)
        leave = {a.element: a.step for a in path.arrivals}
        leave.update({ep.element: ep.departure + 1 for ep in path.episodes})
        out[r] = [leave.get(int(e), path.n_steps) for e in stop_el]
    out[:, 0] = 0
    return np.median(out, 0)


def schedules(nominal: np.ndarray, rng: np.random.Generator, first_hold_s: tuple[int, int] = (0, 120),
              slack: tuple[float, float] = (0.9, 1.3)) -> np.ndarray:
    """One trip's scheduled departures at every stop: the first after
    `first_hold_s` (uniform), the others that plus the no-hold departure times
    stretched by one factor per trip from `slack` (so a bus is early at some
    stops on some trips)."""
    first = int(rng.integers(first_hold_s[0], first_hold_s[1] + 1))
    f = rng.uniform(*slack)
    out = first + np.round(f * nominal).astype(int)
    out[0] = first
    return out


def sample_initial(layout: ParticleLayout, sched_steps: np.ndarray, rng: np.random.Generator,
                   initial_hold_ft: float = 25.0) -> tuple[float, int | None]:
    """A start from the filters' prior at the first observation: uniform over
    the route, moving, plus `initial_hold_ft` of mass held at each stop whose
    scheduled departure is after step 0 (for `simulate_path(start=...)`)."""
    early = np.flatnonzero(np.asarray(sched_steps) > 0)
    weights = np.concatenate([[layout.length_ft], np.full(len(early), initial_hold_ft)])
    c = rng.choice(len(weights), p=weights / weights.sum())
    if c == 0:
        return float(rng.uniform(0, layout.length_ft)), None
    return 0.0, int(early[c - 1])


def episode_departures(mode: np.ndarray, k: np.ndarray, entry: np.ndarray) -> np.ndarray:
    """For a path's arrays, the departure step of the episode in progress at
    each step (-1 where not waiting)."""
    dep = np.full(len(mode), -1)
    for t in range(len(mode) - 1, -1, -1):
        if mode[t] != AT:
            continue
        same = t + 1 < len(mode) and mode[t + 1] == AT and entry[t + 1] == entry[t] and k[t + 1] == k[t]
        dep[t] = dep[t + 1] if same else t
    return dep
