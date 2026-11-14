"""The particle model's optional observation parts (E028): held fixes and Student-t errors.

1. The simulator's `observe` against the spec (and draw for draw the plain
   model when both parts are off).
2. `log_obs` and the initial draw against independent numpy / scipy densities.
3. The bootstrap filter's likelihood (held fixes need each particle's "not
   moved since the last ping", carried through resampling) against a direct
   estimate: lanes simulated with no resampling, weighed by a numpy
   implementation of the observation model. Power: a filter that never
   resets the flag fails.
4. PGAS with held fixes (the only observation part in the ancestor weights):
   Geweke's joint test with summaries of the path *and* the pings; the
   held-fix factor of the ancestor weights where it isn't common to the
   compatible particles (the trip's end). Power: the weights without it fail.
5. SAEM recovers σ and the held-fix probabilities, and σ under t errors.
6. The σ prior's M-step.
"""

import math
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from scipy import stats as sps  # noqa: E402

from aaata_gtfs.model.particle.data import ParticleTrip, batch_of, repeat_flags  # noqa: E402
from aaata_gtfs.model.particle.forecast import propagate  # noqa: E402
from aaata_gtfs.model.particle.model import (  # noqa: E402
    FRESH, MODEL_META, NO_PING, REPEAT, ParticleModel, RefAux, State,
)
from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params  # noqa: E402
from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig, saem  # noqa: E402
from aaata_gtfs.model.particle.simulate import DONE, MOVE, NONE, observe, sample_initial, simulate_path  # noqa: E402
from aaata_gtfs.model.particle.smc import make_filter_batch, pytree, run_filter  # noqa: E402
from aaata_gtfs.model.particle.stats import Prior, SuffStats, m_step  # noqa: E402
from tests.test_particle import (  # noqa: E402
    GEWEKE_SCHED, GEWEKE_STEPS, broken, geweke_summary, key, observe_x, tiny_params, tiny_playout, tiny_sched,
    within,
)


def held_params(nu: float = 0.0) -> ParticleParams:
    """`tiny_params` with held fixes (and t errors if `nu`); some moved repeats so both rates are tested."""
    return replace(tiny_params(), held_still=0.7, held_moved=0.05, obs_nu=nu)


def held_trips(n: int, seed: int, p: ParticleParams, cadence: tuple[int, int] = (5, 11)) -> list[ParticleTrip]:
    layout = tiny_playout()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, linger=20)
        steps = np.array([0] + list(np.cumsum(rng.integers(*cadence, 80))))
        steps = steps[steps <= path.n_steps]
        out.append(ParticleTrip(steps, observe(path, steps, p, layout.length_ft, rng), sched, np.zeros(3, dtype=bool),
                                true_dist_ft=path.x.copy()))
    return out


def numpy_log_obs(p: ParticleParams, length: float, x: np.ndarray, y: float, still: np.ndarray,
                  repeat: bool) -> np.ndarray:
    """The observation model's log weight, from the spec (scipy densities)."""
    if p.obs_nu > 0:
        dens = sps.t.pdf((y - x) / p.sigma_ft, p.obs_nu) / p.sigma_ft
    else:
        dens = sps.norm.pdf(y, x, p.sigma_ft)
    fresh = np.log((1 - p.outlier) * dens + p.outlier / length)
    if not p.held:
        return fresh
    pr = np.where(still, p.held_still, p.held_moved)
    return np.log(pr) if repeat else np.log1p(-pr) + fresh


# ------------------------------------------------------------------ 1. the simulator


def test_observe_matches_spec() -> None:
    layout = tiny_playout()
    rng = np.random.default_rng(1)
    path = simulate_path(layout, tiny_params(), np.array([10, 40, 90]), rng, linger=30)
    steps = np.arange(0, path.n_steps + 1, 4)
    # Off: the plain model, draw for draw.
    a = observe(path, steps, tiny_params(), layout.length_ft, np.random.default_rng(5))
    b = observe_x(path.x[steps], tiny_params(), layout.length_ft, np.random.default_rng(5))
    assert np.array_equal(a, b)

    # Held fixes: repeats at the spec's rates, given whether the bus moved since the previous ping.
    p = held_params()
    still = path.x[steps[1:]] == path.x[steps[:-1]]
    assert still.sum() >= 5 and (~still).sum() >= 5
    reps = np.array([np.diff(observe(path, steps, p, layout.length_ft, rng)) == 0 for _ in range(4000)])
    for mask, rate in ((still, p.held_still), (~still, p.held_moved)):
        got = reps[:, mask].mean()
        assert within(got, rate, math.sqrt(rate * (1 - rate) / reps[:, mask].size)), (got, rate)

    # Student-t errors: the standardised errors' quantiles (no outliers).
    pt = replace(tiny_params(), obs_nu=3.0, outlier=0.0)
    z = np.concatenate([(observe(path, steps, pt, layout.length_ft, rng) - path.x[steps]) / pt.sigma_ft
                        for _ in range(500)])
    for q in (0.01, 0.1, 0.5, 0.9, 0.99):
        got = float((z <= sps.t.ppf(q, 3.0)).mean())
        assert within(got, q, math.sqrt(q * (1 - q) / len(z))), (q, got)


# ------------------------------------------------------------------ 2. densities and the initial draw


def test_log_obs_and_initial_draw() -> None:
    layout = tiny_playout()
    xs = np.array([100.0, 300.0, 300.0, 610.0, 899.0])
    still = np.array([True, False, True, False, True])
    for p in (tiny_params(), held_params(), replace(tiny_params(), obs_nu=4.0), held_params(4.0)):
        model = ParticleModel.build(layout, p)
        s = State(jnp.asarray(xs[None]), *(jnp.zeros((1, 5), jnp.int32) for _ in range(4)), still=jnp.asarray(still[None]))
        for y, rep in ((305.0, False), (305.0, True), (40.0, False)):
            got = np.asarray(model.log_obs(s, jnp.asarray([y]), jnp.asarray([rep])))[0]
            want = numpy_log_obs(p, layout.length_ft, xs, y, still, rep)
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
        after = model.after_ping(s)
        assert bool(np.asarray(after.still).all())

    # The initial draw with t errors: p(x_0 | y_0) ∝ (1 - ε) t + ε / L on [0, L] (no early stop, so no held mass).
    p = replace(tiny_params(), obs_nu=3.0)
    model = ParticleModel.build(layout, p)
    y0, n = 880.0, 200_000
    trip = ParticleTrip(np.array([0, 10]), np.array([y0, y0]), np.full(3, -1), np.zeros(3, dtype=bool))
    fb = make_filter_batch(batch_of([trip]))
    x0 = np.asarray(model.initial(key(3), fb, model.trip_data(fb), n).x)[0]
    grid = np.linspace(0, layout.length_ft, 90_001)
    dens = (1 - p.outlier) * sps.t.pdf((y0 - grid) / p.sigma_ft, 3.0) / p.sigma_ft + p.outlier / layout.length_ft
    cdf = np.concatenate([[0.0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(grid))])
    cdf /= cdf[-1]
    for q in (100.0, 700.0, 850.0, 870.0, 880.0, 890.0, 899.0):
        want = float(np.interp(q, grid, cdf))
        assert within(float((x0 <= q).mean()), want, math.sqrt(max(want * (1 - want), 1e-4) / n)), q


# ------------------------------------------------------------------ 3. the bootstrap likelihood


@pytree(*MODEL_META)
@dataclass(frozen=True)
class NoResetParticle(ParticleModel):
    """Deliberately broken (power check): never resets "not moved since the last ping"."""

    def after_ping(self, s: State) -> State:
        return s


def direct_log_lik(model: ParticleModel, p: ParticleParams, trip: ParticleTrip, n: int, seed: int) -> np.ndarray:
    """`[n]` log importance weights of `p(y_1 … y_m | y_0)`: lanes drawn from
    `p(x_0 | y_0)` (the filter's initial draw) and moved by the step with no
    resampling, weighed by `numpy_log_obs` with "still" from the path."""
    layout = tiny_playout()
    fb = make_filter_batch(batch_of([trip]))
    tr = model.trip_data(fb)
    s0 = model.initial(key(seed), fb, tr, n)
    states, cut = propagate(model, s0, jnp.zeros(1, jnp.int32), tr, key(seed + 1), int(trip.steps[-1]))
    assert int(cut) == 0
    x = np.concatenate([np.asarray(s0.x), np.asarray(states.x)[:, 0]], 0)  # [T + 1, n]
    rep = repeat_flags(np.asarray(fb.y), np.asarray(fb.mask))[0]
    out = np.zeros(n)
    for j in range(1, len(trip.steps)):
        t, t_prev = int(trip.steps[j]), int(trip.steps[j - 1])
        out += numpy_log_obs(p, layout.length_ft, x[t], float(trip.dist_ft[j]), x[t] == x[t_prev], bool(rep[t]))
    return out


def likelihood_failures(model: ParticleModel, p: ParticleParams, trips: list[ParticleTrip]) -> list[int]:
    repeats = 200
    fb = make_filter_batch(batch_of([t for t in trips for _ in range(repeats)]))
    filt = run_filter(model, fb, 64, key(70)).log_lik.reshape(len(trips), repeats)
    fails = []
    for i, trip in enumerate(trips):
        direct = direct_log_lik(model, p, trip, 150_000, 80 + 2 * i)
        c = filt[i].max()
        a, b = np.exp(filt[i] - c), np.exp(direct - c)
        se = math.sqrt(a.var() / len(a) + b.var() / len(b))
        if not within(a.mean(), b.mean(), se):
            fails.append(i)
    return fails


def test_bootstrap_likelihood_matches_direct_estimate() -> None:
    """Both unbiased for the same likelihood (with repeats, a mass in place of a density)."""
    layout, p = tiny_playout(), held_params(4.0)
    rng = np.random.default_rng(60)
    trips = []
    while len(trips) < 3:
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, linger=5, max_steps=60, start=sample_initial(layout, sched, rng))
        steps = np.arange(0, min(path.n_steps, 48) + 1, 8)
        y = observe(path, steps, p, layout.length_ft, rng)
        if (np.diff(y) == 0).any():  # trips with a held fix
            trips.append(ParticleTrip(steps, y, sched, np.zeros(3, dtype=bool)))
    model = ParticleModel.build(layout, p)
    assert likelihood_failures(model, p, trips) == []
    # Power: without the reset, "still" means "since the first ping", and the likelihood is wrong.
    assert likelihood_failures(broken(model, NoResetParticle), p, trips) != []


# ------------------------------------------------------------------ 4. PGAS: Geweke's joint test


@pytree(*MODEL_META)
@dataclass(frozen=True)
class NoHeldAncestorParticle(ParticleModel):
    """Deliberately broken (power check): ancestor weights without the held-fix factor."""

    def log_ancestor(self, s: State, ref_next: State, t: Any, trip: Any, aux_next: Any) -> Any:
        return ParticleModel.log_ancestor(replace(self, held=False), s, ref_next, t, trip, aux_next)


def joint_summary(path: np.ndarray, y: np.ndarray) -> np.ndarray:
    """`geweke_summary` of the path, and how its pings' repeats sit on it:
    repeats where the path stood still / moved since the previous ping."""
    x = path[0][GEWEKE_STEPS]
    still = x[1:] == x[:-1]
    rep = np.diff(y) == 0
    return np.concatenate([geweke_summary(*path), [float((rep & still).sum()), float((rep & ~still).sum()),
                                                   float(still.sum())]])


@pytest.fixture(scope="module")
def held_geweke_case() -> dict[str, Any]:
    layout, p = tiny_playout(), held_params(4.0)
    rng = np.random.default_rng(91)
    n_steps = int(GEWEKE_STEPS[-1])

    def prior_path() -> np.ndarray:
        path = simulate_path(layout, p, GEWEKE_SCHED, rng, max_steps=n_steps, linger=10**6,
                             start=sample_initial(layout, GEWEKE_SCHED, rng))
        return np.stack([path.x, path.k, path.mode, path.kind, path.entry])

    def observe_path(a: np.ndarray) -> np.ndarray:
        # `observe` reads only `x` from the path.
        return observe(type("P", (), {"x": a[0]})(), GEWEKE_STEPS, p, layout.length_ft, rng)  # type: ignore[arg-type]

    reference = []
    for _ in range(4000):
        a = prior_path()
        reference.append(joint_summary(a, observe_path(a)))
    start = np.stack([prior_path() for _ in range(800)], -1)
    return {"layout": layout, "p": p, "reference": np.array(reference), "start": start, "observe": observe_path}


def held_geweke_failures(case: dict[str, Any], broken_weights: bool) -> list[int]:
    layout, p, reference, start = case["layout"], case["p"], case["reference"], case["start"]
    chains = start.shape[-1]
    model = ParticleModel.build(layout, p)
    if broken_weights:
        model = broken(model, NoHeldAncestorParticle)
    path = State(*(jnp.asarray(start[i], dtype=jnp.float64 if i == 0 else jnp.int32) for i in range(5)),
                 still=jnp.ones(start.shape[1:], dtype=bool))
    ys: list[np.ndarray] = []
    for sweep in range(12):
        x = np.asarray(path.x)
        arr = np.stack([np.asarray(getattr(path, f.name)) for f in fields(State)[:5]])
        ys = [case["observe"](arr[:, :, b]) for b in range(chains)]
        fb = make_filter_batch(batch_of([ParticleTrip(GEWEKE_STEPS, y, GEWEKE_SCHED, np.zeros(3, dtype=bool))
                                         for y in ys]))
        path = run_filter(model, fb, 4, key(140 + sweep), reference=path, keep_path=True).path
        assert x.shape == np.asarray(path.x).shape
    arr = np.stack([np.asarray(getattr(path, f.name)) for f in fields(State)[:5]])
    got = np.array([joint_summary(arr[:, :, b], ys[b]) for b in range(chains)])
    fails = []
    for q in range(reference.shape[1]):
        se = math.sqrt(reference[:, q].var() / len(reference) + got[:, q].var() / chains)
        if not within(got[:, q].mean(), reference[:, q].mean(), se):
            fails.append(q)
    return fails


def test_pgas_geweke_with_held_fixes(held_geweke_case: dict[str, Any]) -> None:
    assert held_geweke_failures(held_geweke_case, False) == []


def test_held_fix_ancestor_factor() -> None:
    """The held-fix factor of the ancestor weights. It is common to every
    particle compatible with the reference's next state (they all moved in
    the step, or none did) except at the end of the trip: a reference at the
    end at t + 1 descends from particles already there (still, if the next
    ping is at the end too) or arriving in this step (moved). So Geweke's test
    can't see it (it doesn't fail without the factor); this checks it where
    it matters, against the definition. Power: the weights without it fail."""
    layout = tiny_playout()
    p = held_params()
    L = layout.length_ft
    model = ParticleModel.build(layout, p)
    n_el = layout.n_elements
    xs, modes = np.array([L, L - 10.0, L - 60.0]), np.array([DONE, MOVE, MOVE])
    s = State(jnp.asarray(xs[None]), jnp.full((1, 3), n_el, jnp.int32), jnp.asarray(modes[None], dtype=jnp.int32),
              jnp.full((1, 3), NONE, jnp.int32), jnp.full((1, 3), -1, jnp.int32), still=jnp.ones((1, 3), dtype=bool))
    ref = State(jnp.asarray([L]), jnp.asarray([n_el], jnp.int32), jnp.asarray([DONE], jnp.int32),
                jnp.asarray([NONE], jnp.int32), jnp.asarray([-1], jnp.int32), still=jnp.ones(1, dtype=bool))
    trip = model.sched_elements(jnp.asarray([[-1, -1, -1]]))

    def weights(m: ParticleModel, obs: int) -> np.ndarray:
        aux = RefAux(jnp.asarray([-1], jnp.int32), jnp.zeros(1, bool), jnp.asarray([L]), jnp.asarray([obs], jnp.int32))
        return np.asarray(m.log_ancestor(s, ref, jnp.int32(50), trip, aux))[0]

    def failures(m: ParticleModel) -> list[int]:
        plain = weights(replace(model, held=False), NO_PING)
        assert np.isfinite(plain).all()
        out = []
        for obs, want in ((NO_PING, [0.0, 0.0, 0.0]),
                          (REPEAT, np.log([p.held_still, p.held_moved, p.held_moved])),
                          (FRESH, np.log1p(-np.array([p.held_still, p.held_moved, p.held_moved])))):
            if not np.allclose(weights(m, obs) - plain, want, atol=1e-12):
                out.append(obs)
        return out

    assert failures(model) == []
    assert failures(broken(model, NoHeldAncestorParticle)) != []


# ------------------------------------------------------------------ 5. SAEM


def test_saem_recovers_observation_parts() -> None:
    layout = tiny_playout()
    p = replace(held_params(), held_moved=0.02)
    trips = held_trips(40, 23, p)
    batch = batch_of(trips)
    assert batch.repeats().sum() > 100
    start = replace(uninformed_params(layout), held_still=0.5, held_moved=0.01)
    held = saem(ParticleFamily(layout), start, batch, SaemConfig(30, 40, 20), 24).params
    assert abs(held.sigma_ft - p.sigma_ft) < 3, held.sigma_ft
    assert abs(held.held_still - p.held_still) < 0.1, held.held_still
    assert held.held_moved < 0.06, held.held_moved

    # Student-t errors (ν 3 fixed): σ is the t's scale.
    pt = replace(tiny_params(), obs_nu=3.0, outlier=0.0)
    tb = batch_of(held_trips(40, 25, pt))
    fit_t = saem(ParticleFamily(layout, obs_nu=3.0), replace(uninformed_params(layout), obs_nu=3.0), tb,
                 SaemConfig(30, 40, 20), 26).params
    assert fit_t.obs_nu == 3.0 and abs(fit_t.sigma_ft - pt.sigma_ft) < 3, fit_t.sigma_ft


# ------------------------------------------------------------------ 6. the σ prior


def test_sigma_prior_m_step() -> None:
    zero = {f.name: np.zeros(1) if f.name.startswith(("seg_",)) else np.zeros((1, 1, 1, 1))
            if f.name.startswith("step_cell") else np.zeros(0) for f in fields(SuffStats)}
    for name in ("queue_steps", "queue_exits", "obs_n", "obs_outliers", "obs_sumsq", "held_still_n",
                 "held_still_rep", "held_moved_n", "held_moved_rep"):
        zero[name] = np.asarray(0.0)
    st = SuffStats(**{**zero, "obs_n": np.asarray(110.0), "obs_outliers": np.asarray(10.0),
                      "obs_sumsq": np.asarray(100 * 4.0**2)})
    assert math.isclose(m_step(st).sigma_ft, math.sqrt((1600 + 20.0**2) / 101))
    prior = Prior(sigma_ft=30.0, sigma_weight=300.0)
    assert math.isclose(m_step(st, prior).sigma_ft, math.sqrt((1600 + 300 * 30.0**2) / 400))
    assert m_step(st).held_still == 0.0  # held fixes stay off without their statistics
    on = m_step(replace(st, held_still_n=np.asarray(20.0), held_still_rep=np.asarray(15.0),
                        held_moved_n=np.asarray(79.0), held_moved_rep=np.asarray(0.0)))
    assert math.isclose(on.held_still, (15 + 0.5) / 21) and math.isclose(on.held_moved, 0.01 / 80)
    assert m_step(st, obs_nu=4.0).obs_nu == 4.0
