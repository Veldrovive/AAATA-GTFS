"""The particle model's optional stop and signal parts (E029), against independent references.

- **Acceleration from standstill** (`ParticleParams.accel_log_factor`): the
  first K steps after a standstill have their own speed factor.
- **Early-aware stops** (`p_stop_early`, `dwell_mu_early`,
  `dwell_sigma_early`): arrivals before the scheduled departure dwell with
  their own probability and law.

As `test_particle.py` does for the plain model: off (or at their neutral
values) they are the plain model draw for draw; the simulator against the
spec; the filters' step against the simulator in distribution; the episode
departure hazards against Monte Carlo; `log_ancestor` against Monte Carlo
one-step transitions of `step`, with deliberately broken versions that must
fail (power); Geweke's joint test for PGAS with both parts on; the
complete-data M-step on true paths; and SAEM recovery on simulated trips.
"""

import math
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from aaata_gtfs.model.particle.data import ParticleTrip, batch_of  # noqa: E402
from aaata_gtfs.model.particle.forecast import propagate  # noqa: E402
from aaata_gtfs.model.particle.model import STATIC_FIELDS, ParticleModel, RefAux, State  # noqa: E402
from aaata_gtfs.model.particle.params import ParticleParams  # noqa: E402
from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig, saem  # noqa: E402
from aaata_gtfs.model.particle.simulate import (  # noqa: E402
    AT, DWELL, DWELL_HOLD, HOLD, LIGHT, MOVE, NONE, QUEUE, START, episode_departures, sample_initial, simulate_path,
)
from aaata_gtfs.model.particle.smc import make_filter_batch, pytree, run_filter  # noqa: E402
from aaata_gtfs.model.particle.stats import m_step, path_statistics  # noqa: E402
from aaata_gtfs.model.particle.tables import ModelTables  # noqa: E402
from tests.test_particle import (  # noqa: E402
    TINY_EDGES, broken, compare_with_simulator, key, lanes, observe_x, start_lanes, tiny_params, tiny_playout,
    tiny_sched, tiny_trips, two_sample_ok, within,
)

#: Strong acceleration factors (each step after a standstill as a share of the segment's), K = 5.
ACCEL = np.log([0.08, 0.25, 0.45, 0.65, 0.85])


def variant_params(accel: bool = True, early: bool = True) -> ParticleParams:
    """`tiny_params` with acceleration from standstill and early-aware stops that differ clearly from late."""
    p = tiny_params()
    if accel:
        p = replace(p, accel_log_factor=ACCEL.copy())
    if early:
        p = replace(p, p_stop_early=np.array([0.5, 0.9, 0.85]), dwell_mu_early=np.log([10.0, 30.0, 25.0]),
                    dwell_sigma_early=np.array([0.5, 0.3, 0.3]))
    return p


# ------------------------------------------------------------------ nesting


def test_neutral_variants_are_the_plain_model() -> None:
    """With every acceleration factor 1 and the early parameters equal to the late ones, the simulator gives
    the plain model's paths draw for draw (only `entry` of moving buses differs), and so does the filters' step."""
    layout, p = tiny_playout(), tiny_params()
    neutral = p.with_accel(4).with_early_dwell()
    assert neutral.n_accel == 4 and neutral.early_dwell and not p.n_accel and not p.early_dwell
    for seed in range(20):
        sched = tiny_sched(np.random.default_rng(100 + seed))
        a = simulate_path(layout, p, sched, np.random.default_rng(seed), linger=5)
        b = simulate_path(layout, neutral, sched, np.random.default_rng(seed), linger=5)
        assert np.array_equal(a.x, b.x) and np.array_equal(a.mode, b.mode) and np.array_equal(a.kind, b.kind)
        assert np.array_equal(a.entry[a.mode == AT], b.entry[b.mode == AT])
        assert np.array_equal(a.log_steps, b.log_steps)
    sched = jnp.asarray([[10, 30, 75]])
    out = []
    for params in (p, neutral):
        model = ParticleModel.build(layout, params)
        states, _ = propagate(model, start_lanes(500, None, layout), jnp.zeros(1, jnp.int32),
                              model.sched_elements(sched), key(1), 60)
        out.append(states)
    assert np.array_equal(np.asarray(out[0].x), np.asarray(out[1].x))
    assert np.array_equal(np.asarray(out[0].mode), np.asarray(out[1].mode))
    # The M-step with the parts on, from statistics of the plain model's paths, starts them neutral-ish:
    # the factors are fitted (near 0 here), the early parameters are separate fits.
    assert ParticleParams.from_dict(neutral.as_dict()).n_accel == 4
    assert ParticleParams.from_dict(p.as_dict()).n_accel == 0  # files without the parts load them off


# ------------------------------------------------------------------ simulator against the spec


def test_simulator_matches_spec_variants() -> None:
    layout, p = tiny_playout(), variant_params()
    rng = np.random.default_rng(5)
    log_steps, segs, accel = [], [], []
    early_arr, late_arr = [], []
    early_d: list[float] = []
    late_d: list[float] = []
    for _ in range(1500):
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, linger=0)
        assert path.step_accel is not None
        log_steps.append(path.log_steps)
        segs.append(path.step_segments)
        accel.append(path.step_accel)
        # The zone in the state: a moving bus carries its start exactly while its next step is in the zone.
        t = np.arange(len(path.x))
        mv = path.mode == MOVE
        zone = path.entry >= 0
        assert (t[mv & zone] + 1 - path.entry[mv & zone] < p.n_accel).all()
        assert (path.entry[(path.mode == QUEUE)] == -1).all()
        for arr in path.arrivals:
            if arr.dwell is not None:
                (early_arr if arr.early else late_arr).append((layout.kind_index()[arr.element], arr.dwell))
        dw = {(ep.element, ep.entry): ep for ep in path.episodes if ep.kind in (DWELL, DWELL_HOLD)}
        for (el, entry), ep in dw.items():
            j = layout.kind_index()[el]
            if j == 1:
                (early_d if entry < sched[1] else late_d).append(math.log(ep.wait_s))
    ls, sg, ac = np.concatenate(log_steps), np.concatenate(segs), np.concatenate(accel)
    # Steps a = 0 … K - 1 after a standstill: log D ~ Normal(mu_s + acc_a, sigma_s); the rest the segment's law.
    for s in (2, 3):
        for a in range(-1, p.n_accel):
            v = ls[(sg == s) & (ac == a)]
            assert len(v) > 200, (s, a)
            mean = p.seg_mu[s] + (p.accel_log_factor[a] if a >= 0 else 0.0)
            assert within(v.mean(), mean, p.seg_sigma[s] / math.sqrt(len(v))), (s, a)
            assert abs(v.std() / p.seg_sigma[s] - 1) < 0.12
    # Early-aware stops: P(dwell) by early / late arrival, and the dwell law.
    for arrs, probs in ((early_arr, p.p_stop_early), (late_arr, p.p_stop)):
        a = np.array(arrs)
        for j in (1, 2):
            d = a[a[:, 0] == j, 1]
            assert len(d) > 300 and within(d.mean(), probs[j], math.sqrt(probs[j] * (1 - probs[j]) / len(d))), j
    for v, mu, sd in ((early_d, p.dwell_mu_early[1], p.dwell_sigma_early[1]), (late_d, p.dwell_mu[1], p.dwell_sigma[1])):
        v = np.array(v)
        assert within(v.mean(), mu, sd / math.sqrt(len(v))) and abs(v.std() / sd - 1) < 0.12


# ------------------------------------------------------------------ the filters' step against the simulator


def zone_share_ok(layout: Any, p: ParticleParams, sched: np.ndarray, checks: tuple[int, ...],
                  model: ParticleModel) -> bool:
    """The share of moving buses in the acceleration zone (and how far into it), step against simulator."""
    rng = np.random.default_rng(3)
    n_sim, n = 3000, 4000
    t_max = max(checks)
    sims = [simulate_path(layout, p, sched, rng, max_steps=t_max, linger=10**6) for _ in range(n_sim)]
    states, _ = propagate(model, start_lanes(n, None, layout), jnp.zeros(1, jnp.int32),
                          model.sched_elements(jnp.asarray(sched[None])), key(4), t_max)
    for t in checks:
        mode, entry = np.asarray(states.mode[t - 1, 0]), np.asarray(states.entry[t - 1, 0])
        smode = np.array([path.mode[t] for path in sims])
        sentry = np.array([path.entry[t] for path in sims])
        for a in range(-1, p.n_accel):
            got = ((mode == MOVE) & (np.where(entry >= 0, t + 1 - entry, -1) == (a if a >= 0 else -1))).mean()
            exp = ((smode == MOVE) & (np.where(sentry >= 0, t + 1 - sentry, -1) == (a if a >= 0 else -1))).mean()
            if not within(got, exp, math.sqrt(max(exp * (1 - exp), 1e-4) * (1 / n + 1 / n_sim))):
                return False
    return True


def test_step_matches_simulator_variants() -> None:
    """Both parts on: positions, modes, kinds and red served (`compare_with_simulator`) and the acceleration
    zone in the state, after 8–70 steps. Power: a step that ignores the acceleration (the factors at 0) or the
    early dwell (late parameters for everyone) must be caught."""
    layout, p = tiny_playout(), variant_params()
    sched = np.array([10, 30, 75])
    compare_with_simulator(layout, p, sched, None, (8, 25, 45, 70), TINY_EDGES)
    compare_with_simulator(layout, p, sched, 330.0, (8, 25, 45), TINY_EDGES)
    model = ParticleModel.build(layout, p)
    assert zone_share_ok(layout, p, sched, (12, 30, 50), model)
    no_accel = ParticleModel.build(layout, replace(p, accel_log_factor=np.zeros(p.n_accel)))
    with pytest.raises(AssertionError):
        compare_with_simulator(layout, p, sched, None, (8, 25, 45, 70), TINY_EDGES, model=no_accel)
    late_only = ParticleModel.build(layout, replace(p, p_stop_early=p.p_stop, dwell_mu_early=p.dwell_mu,
                                                    dwell_sigma_early=p.dwell_sigma))
    with pytest.raises(AssertionError):
        compare_with_simulator(layout, p, sched, None, (8, 25, 45, 70), TINY_EDGES, model=late_only)


def test_departure_probabilities_early() -> None:
    """`_log_departure` with early-aware stops: an episode that began before the scheduled departure follows
    the early dwell's hazard (plain and with a hold), a late one the late dwell's (Monte Carlo from the spec)."""
    p = variant_params(accel=False)
    model = ParticleModel.build(tiny_playout(), p)
    rng = np.random.default_rng(8)
    n = 400_000
    early_n = np.floor(np.exp(p.dwell_mu_early[1] + p.dwell_sigma_early[1] * rng.standard_normal(n)))
    late_n = np.floor(np.exp(p.dwell_mu[1] + p.dwell_sigma[1] * rng.standard_normal(n)))
    rows = []
    for kind, entry, sched, dep in ((DWELL, 3, 20, 3 + early_n), (DWELL_HOLD, 3, 20, np.maximum(3 + early_n, 20)),
                                    (DWELL, 25, 20, 25 + late_n), (DWELL_HOLD, 25, 20, 25 + late_n)):
        for t_cur in (entry, entry + 9, entry + 25):
            alive = dep >= t_cur
            if alive.mean() < 0.02:
                continue
            for d in sorted({t_cur, t_cur + 1, 20, t_cur + 7, 45}):
                if d < t_cur:
                    continue
                for cens in (False, True):
                    hit = (dep[alive] >= d) if cens else (dep[alive] == d)
                    rows.append((kind, entry, sched, t_cur, d, cens, hit.mean(), alive.sum()))
    a = np.array(rows, dtype=float)
    i32 = lambda c: jnp.asarray(a[:, c], dtype=jnp.int32)  # noqa: E731
    got = np.exp(np.asarray(model._log_departure(i32(0), i32(1), jnp.ones(len(a), jnp.int32), i32(2), i32(3), i32(4),
                                                 jnp.asarray(a[:, 5] > 0))))
    for g, row in zip(got, rows):
        expected, m = row[6], row[7]
        assert within(g, expected, math.sqrt(max(expected * (1 - expected), 1e-4) / m)), (row, g)


# ------------------------------------------------------------------ ancestor weights


def ancestor_failures(model: ParticleModel, particles: list[tuple], refs: list[tuple], t: int,
                      sched: list[int]) -> list[str]:
    """`log_ancestor` ratios between particles against Monte Carlo one-step transitions of `step` (as
    `test_particle.ancestor_weight_failures`, for given particle states and references `((x, k, mode, kind,
    entry), half-width of the position bin)`). Returns the failed checks."""
    trip = model.sched_elements(jnp.asarray([sched]))
    n = 400_000
    nxt = [propagate(model, lanes(n, *pt), jnp.full(1, t, jnp.int32), trip, key(13 + i), 1)[0]
           for i, pt in enumerate(particles)]
    nxt = [tuple(np.asarray(getattr(s, f)[0, 0]) for f in ("x", "k", "mode", "kind", "entry")) for s in nxt]
    m = len(particles)
    ps = State(*(jnp.asarray([[v[i] for v in particles]], dtype=jnp.float64 if i == 0 else jnp.int32)
                 for i in range(5)))
    log_ancestor = jax.jit(lambda mdl, *a: mdl.log_ancestor(*a))
    fails = []
    for (rx, rk, rmode, rkind, rentry), half in refs:
        counts = []
        for x, k, mode, kind, entry in nxt:
            hit = (k == rk) & (mode == rmode) & (kind == rkind) & (entry == rentry) & (np.abs(x - rx) <= half)
            counts.append(int(hit.sum()))
        grid = np.linspace(rx - half, rx + half, 21) if half else np.array([rx])
        g = len(grid)
        ref = State(jnp.asarray(grid), *(jnp.full(g, v, jnp.int32) for v in (rk, rmode, rkind, rentry)))
        dep = jnp.full(g, t + 10 if (rmode == AT and rentry < t + 1) else -1, jnp.int32)
        la_grid = np.asarray(log_ancestor(model, State(*(jnp.broadcast_to(f, (g, m)) for f in
                                                         (ps.x, ps.k, ps.mode, ps.kind, ps.entry))),
                                          ref, jnp.int32(t), jnp.broadcast_to(trip, (g, trip.shape[1])),
                                          RefAux(dep, jnp.zeros(g, bool))))
        la = np.logaddexp.reduce(la_grid, 0) - math.log(g)
        ok = [i for i, c in enumerate(counts) if c >= 400]
        if len(ok) < 2:
            fails.append(f"ref {rx}/{rentry}: too few particles reach it ({counts})")
            continue
        for i, c in enumerate(counts):
            if c == 0 and np.isfinite(la[i]) and la[i] - la[ok[0]] >= math.log(30 / counts[ok[0]]):
                fails.append(f"ref {rx}/{rentry}: particle {i} unseen but weighted")
            if not np.isfinite(la[i]) and c:
                fails.append(f"ref {rx}/{rentry}: particle {i} seen but weight 0")
        base = ok[0]
        for i in ok[1:]:
            mc = math.log(counts[i] / counts[base])
            se = math.sqrt(1 / counts[i] + 1 / counts[base])
            if abs((la[i] - la[base]) - mc) >= 4.5 * se + 0.01:
                fails.append(f"ref {rx}/{rentry}: particle {i} vs {base}: {la[i] - la[base]:.3f} vs {mc:.3f}")
    return fails


T_ANC = 20
#: Particles around the stop at 250 ft (scheduled at 30: early at T_ANC + 1) and on the light's approach.
ANC_PARTICLES = [  # (x, k, mode, kind, entry); "a" is the next step's index after a standstill (K = 5)
    (240.0, 1, MOVE, NONE, -1),  # 0 before the stop, cruising
    (243.0, 1, MOVE, NONE, T_ANC - 1),  # 1 before the stop, a = 2
    (250.0, 2, AT, DWELL, T_ANC - 6),  # 2 dwelling at the stop: departs with its hazard, then a = 0
    (250.0, 2, AT, DWELL, T_ANC - 2),  # 3 the same, another hazard
    (251.0, 2, QUEUE, NONE, -1),  # 4 queued: resumes, then a = 0
    (255.0, 2, MOVE, NONE, T_ANC - 1),  # 5 a = 2
    (262.0, 2, MOVE, NONE, T_ANC - 1),  # 6 a = 2
    (258.0, 2, MOVE, NONE, T_ANC - 3),  # 7 a = 4, the zone's last step (its entry ends after it)
    (259.0, 2, MOVE, NONE, -1),  # 8 cruising
    (250.0, 2, AT, HOLD, T_ANC - 2),  # 9 holding (departs at 30: not now)
]
ANC_REFS = [  # the reference at T_ANC + 1, with the half-width of its position bin
    ((253.0, 2, MOVE, NONE, T_ANC + 1), 2.0),  # just started moving (from a dwell or the queue)
    ((272.0, 2, MOVE, NONE, T_ANC - 1), 6.0),  # in the zone
    ((282.0, 2, MOVE, NONE, -1), 6.0),  # cruising, or just left the zone
    ((295.0, 2, MOVE, NONE, -1), 6.0),  # further on (incl. having passed the stop early)
    ((250.0, 2, AT, DWELL, T_ANC + 1), 0.0),  # dwells at the stop, reached early
    ((250.0, 2, AT, DWELL_HOLD, T_ANC + 1), 0.0),
    ((300.0, 3, AT, LIGHT, T_ANC + 1), 4.0),  # stopped for the red short of the light
]


@pytree(*STATIC_FIELDS)
@dataclass(frozen=True)
class AccelBlindAncestors(ParticleModel):
    """Deliberately broken (power): ancestor weights as if there were no acceleration zone."""

    def log_ancestor(self, s: State, ref_next: State, t: Any, trip: Any, aux_next: Any) -> Any:
        return ParticleModel.log_ancestor(replace(self, n_acc=0), s, ref_next, t, trip, aux_next)


@pytree(*STATIC_FIELDS)
@dataclass(frozen=True)
class LateStopAncestors(ParticleModel):
    """Deliberately broken (power): ancestor weights with the late P(dwell) for early passes."""

    def log_ancestor(self, s: State, ref_next: State, t: Any, trip: Any, aux_next: Any) -> Any:
        return ParticleModel.log_ancestor(replace(self, log1m_stop_early_e=self.log1m_stop_e), s, ref_next, t, trip,
                                          aux_next)


def test_ancestor_weights_match_step_variants() -> None:
    layout = tiny_playout()
    p = replace(variant_params(), seg_mu=np.log([20.0, 30.0, 30.0, 18.0, 22.0]),
                seg_sigma=np.array([0.3, 0.5, 0.5, 0.25, 0.35]), seg_queue=np.full(5, 0.1),
                p_stop=np.array([0.5, 0.2, 0.4]), p_stop_early=np.array([0.5, 0.7, 0.85]),
                dwell_mu_early=np.log([10.0, 7.0, 25.0]), dwell_sigma_early=np.array([0.5, 0.4, 0.3]))
    model = ParticleModel.build(layout, p)
    sched = [10, 30, 75]
    assert ancestor_failures(model, ANC_PARTICLES, ANC_REFS, T_ANC, sched) == []
    # Power: ignoring the acceleration zone, or the early P(dwell) of a passed stop, must be caught.
    assert ancestor_failures(broken(model, AccelBlindAncestors), ANC_PARTICLES, ANC_REFS, T_ANC, sched) != []
    assert ancestor_failures(broken(model, LateStopAncestors), ANC_PARTICLES, ANC_REFS, T_ANC, sched) != []


# ------------------------------------------------------------------ PGAS


GEWEKE_SCHED = np.array([12, 35, 80])
GEWEKE_STEPS = np.arange(0, 151, 25)


def geweke_summary_v(x: np.ndarray, k: np.ndarray, mode: np.ndarray, kind: np.ndarray, entry: np.ndarray) -> np.ndarray:
    """Path summaries that see both parts: distance covered in the first 3 s after each standstill, the number
    of zone steps, dwells and their lengths at early arrivals, plus the plain model's dynamics."""
    dep = episode_departures(mode, k, entry)
    t = np.arange(len(x))
    starts = (mode == AT) & (entry == t)
    early_dw = [(dep[s] - s) for s in np.flatnonzero(starts & ((kind == DWELL) | (kind == DWELL_HOLD)))
                if int(k[s]) - 1 in (1, 3) and s < GEWEKE_SCHED[{1: 1, 3: 2}[int(k[s]) - 1]]]
    zone = (mode == MOVE) & (entry >= 0)
    first = np.flatnonzero(zone & (entry == t))  # the first step after a standstill
    after = [float(x[min(s + 2, len(x) - 1)] - x[s - 1]) for s in first if s >= 1]
    return np.array([
        float(zone.sum()), float(np.mean(after)) if after else 0.0, float(len(early_dw)),
        float(np.sum(early_dw)) if early_dw else 0.0, float(np.diff(x).max()), float((mode == QUEUE).sum()),
        float(((mode == AT) & (kind == LIGHT)).sum()), float(((mode == AT) & (kind == HOLD)).sum()),
        float(x[len(x) // 2]),
    ])


def test_pgas_geweke_variants() -> None:
    """Geweke's joint test with both parts on (`test_particle.test_pgas_geweke`'s setup; its power check, equal
    ancestor weights, is shown there): the prior joint of path and pings is invariant under redrawing the pings
    and one PGAS sweep, so the paths' summaries stay at their prior distribution."""
    layout, p = tiny_playout(), variant_params()
    rng = np.random.default_rng(31)
    n_steps = int(GEWEKE_STEPS[-1])

    def prior_path() -> np.ndarray:
        path = simulate_path(layout, p, GEWEKE_SCHED, rng, max_steps=n_steps, linger=10**6,
                             start=sample_initial(layout, GEWEKE_SCHED, rng))
        return np.stack([path.x, path.k, path.mode, path.kind, path.entry])

    reference = np.array([geweke_summary_v(*prior_path()) for _ in range(4000)])
    start = np.stack([prior_path() for _ in range(800)], -1)
    chains = start.shape[-1]
    model = ParticleModel.build(layout, p)
    path = State(*(jnp.asarray(start[i], dtype=jnp.float64 if i == 0 else jnp.int32) for i in range(5)))
    for sweep in range(12):
        x = np.asarray(path.x)
        ys = [observe_x(x[GEWEKE_STEPS, b], p, layout.length_ft, rng) for b in range(chains)]
        fb = make_filter_batch(batch_of([ParticleTrip(GEWEKE_STEPS, y, GEWEKE_SCHED, np.zeros(3, dtype=bool))
                                         for y in ys]))
        path = run_filter(model, fb, 4, key(40 + sweep), reference=path, keep_path=True).path
    arr = [np.asarray(getattr(path, f.name)) for f in fields(State)[:5]]
    got = np.array([geweke_summary_v(*(a[:, b] for a in arr)) for b in range(chains)])
    for q in range(reference.shape[1]):
        se = math.sqrt(reference[:, q].var() / len(reference) + got[:, q].var() / chains)
        assert within(got[:, q].mean(), reference[:, q].mean(), se), q


# ------------------------------------------------------------------ statistics and SAEM


def true_paths(layout: Any, p: ParticleParams, n: int, n_steps: int, seed: int
               ) -> tuple[State, Any, np.ndarray, np.ndarray]:
    """`n` simulated paths of `n_steps` steps as a `[T + 1, B]` state, a batch observing every step, and the
    episode departures / censoring `path_statistics` takes."""
    rng = np.random.default_rng(seed)
    cols, trips = [], []
    for _ in range(n):
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, max_steps=n_steps, linger=10**6)
        cols.append(np.stack([path.x, path.k, path.mode, path.kind, path.entry]))
        steps = np.arange(n_steps + 1)
        trips.append(ParticleTrip(steps, observe_x(path.x, p, layout.length_ft, rng), sched, np.zeros(3, dtype=bool)))
    a = np.stack(cols, -1)
    state = State(a[0], *(a[i].astype(np.int64) for i in range(1, 5)))
    batch = batch_of(trips)
    dep = np.stack([episode_departures(a[2, :, b], a[1, :, b], a[4, :, b]) for b in range(n)], -1)
    cens = (a[2] == AT) & (dep >= batch.last[None])
    return state, batch, dep, cens


def test_m_step_on_true_paths() -> None:
    """The complete-data M-step from the statistics of many true paths recovers the acceleration factors (with
    the segment laws, by the alternating fit) and the early / late dwell parameters."""
    layout, p = tiny_playout(), variant_params()
    state, batch, dep, cens = true_paths(layout, p, 1500, 90, seed=6)
    st = path_statistics(ModelTables.build(layout, p), state, batch, dep, cens, np.random.default_rng(7))
    assert st.acc_n.shape == (layout.n_segments, p.n_accel) and st.acc_n.sum() > 2000
    fit = m_step(st, early_dwell=True)
    assert np.abs(fit.accel_log_factor - p.accel_log_factor).max() < 0.06, fit.accel_log_factor
    assert np.abs(fit.seg_mu[1:4] - p.seg_mu[1:4]).max() < 0.05
    assert np.abs(fit.seg_sigma[1:4] - p.seg_sigma[1:4]).max() < 0.05
    for j in (1, 2):
        assert abs(fit.p_stop_early[j] - p.p_stop_early[j]) < 0.06 and abs(fit.p_stop[j] - p.p_stop[j]) < 0.08
        assert abs(fit.dwell_mu_early[j] - p.dwell_mu_early[j]) < 0.08
        assert abs(fit.dwell_mu[j] - p.dwell_mu[j]) < 0.12
    plain = m_step(st)  # parts off: the plain model's M-step (no factors, pooled dwells)
    assert plain.n_accel == p.n_accel  # (the factors come with the statistics' shape)
    assert not plain.early_dwell


def test_saem_on_variants() -> None:
    """SAEM with both parts (40 tiny trips, pings every 5–10 s, as `test_saem_recovers_parameters`).

    - From the plain model's values (factors 1, early = late), the early dwells are recovered and every
      acceleration factor falls below 1 (the first steps after a standstill are slow).
    - From the truth, SAEM stays there (a fixed point: no bias in the statistics or the M-step).

    The factors are only weakly identified by such pings: from the plain values they stop well short of the
    truth, the missing delay going into longer dwells (and from a constant-acceleration start they barely
    move); so real fits start them at `accel_start_factors`' physical profile (E029)."""
    layout, p = tiny_playout(), variant_params()
    batch = batch_of(tiny_trips(40, seed=23, p=p))
    family = ParticleFamily(layout, early_dwell=True)
    plain = saem(family, replace(tiny_params(), sigma_ft=20.0).with_accel(p.n_accel).with_early_dwell(), batch,
                 SaemConfig(30, 40, 20), 24).params
    assert abs(plain.sigma_ft - p.sigma_ft) < 3
    assert (plain.accel_factor() < 0.97).all(), plain.accel_factor()
    # Early arrivals dwell longer and more often at stops 1 and 2.
    assert (plain.mean_dwell_s(True)[1:] > plain.mean_dwell_s()[1:]).all(), (plain.mean_dwell_s(True),
                                                                          plain.mean_dwell_s())
    assert np.abs(np.log(plain.mean_dwell_s(True)[1:] / p.mean_dwell_s(True)[1:])).max() < 0.4
    assert (plain.p_stop_early[1:] > plain.p_stop[1:]).all()
    at_truth = saem(family, p, batch, SaemConfig(30, 40, 20), 25).params
    assert np.abs(at_truth.accel_log_factor - p.accel_log_factor).max() < 0.45, at_truth.accel_factor()
    assert np.abs(at_truth.accel_log_factor - p.accel_log_factor).mean() < 0.2  # (a flat ridge: it wanders)
