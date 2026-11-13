"""The JAX backend of the particle filters (`aaata_gtfs.model.particle.jx`)
against the torch implementation and against exact answers.

1. Propagation: the JAX step against torch's in distribution; the departure
   hazards, ancestor weights and reference episode departures numerically.
2. The bootstrap likelihood against torch's, and unbiased on the discrete chain.
3. The conditional filter with ancestor sampling: exact invariance and
   forward–backward marginals on the discrete chain, Geweke's joint test on
   the particle model; each with a power check (equal ancestor weights must fail).
4. The crossing cap: closely packed elements, and overflow is loud.
5. SAEM with the JAX backend against torch.
"""

import math
from dataclasses import dataclass, fields, replace
from functools import partial
from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")

import jax.numpy as jnp  # noqa: E402

from aaata_gtfs.model.chain import ReferenceChain, default_params  # noqa: E402
from aaata_gtfs.model.particle.data import ParticleTrip, TripBatch, batch_of, discrete_batch  # noqa: E402
from aaata_gtfs.model.particle.discrete import DiscreteFamily  # noqa: E402
from aaata_gtfs.model.particle.jx.convert import to_jax, to_torch  # noqa: E402
from aaata_gtfs.model.particle.jx.discrete import JaxDiscreteModel, JDState, discrete_model  # noqa: E402
from aaata_gtfs.model.particle.jx.particle import JaxParticleModel, JRefAux, JState, crossing_cap  # noqa: E402
from aaata_gtfs.model.particle.jx.saem import saem as saem_backend  # noqa: E402
from aaata_gtfs.model.particle.jx.smc import (  # noqa: E402
    CrossingCapExceeded, make_jax_batch, make_sharded_batch, pytree, run_filter,
)
from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout  # noqa: E402
from aaata_gtfs.model.particle.model import ParticleSmc, PState, RefAux  # noqa: E402
from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params  # noqa: E402
from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig  # noqa: E402
from aaata_gtfs.model.particle.simulate import (  # noqa: E402
    AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, QUEUE, START, episode_departures, observe, sample_initial,
    simulate_path,
)
from aaata_gtfs.model.particle.smc import run_filter as torch_filter  # noqa: E402
from aaata_gtfs.model.particle.study import recovery_errors  # noqa: E402
from tests.test_model import simulated_trips, tiny_layout  # noqa: E402
from tests.test_particle import (  # noqa: E402
    backward_sample, forward_backward, observe_x, summaries, tiny_params, tiny_playout,
    tiny_sched, within,
)


def key(seed: int) -> Any:
    return jax.random.key(seed, impl="rbg")


@partial(jax.jit, static_argnames=("steps",))
def propagate(model: Any, s: Any, trip: Any, k: Any, steps: int) -> tuple[Any, Any]:
    """States after each of steps 1 … `steps` (`[steps, B, N]`) and the crossing-cap flags per step."""
    def body(s: Any, t: Any) -> tuple[Any, tuple[Any, Any]]:
        s, cut = model.step(jax.random.fold_in(k, t), s, jnp.full(s.x.shape[0], t, jnp.int32), trip)
        return s, (s, cut.sum())

    return jax.lax.scan(body, s, jnp.arange(1, steps + 1, dtype=jnp.int32))[1]


def start_states(n: int, start_x: float | None, layout: ParticleLayout | None = None) -> PState:
    """`n` lanes held at the first stop, or moving at `start_x`."""
    if start_x is None:
        return PState(torch.zeros(1, n, dtype=torch.float64), torch.ones(1, n, dtype=torch.long),
                      torch.full((1, n), AT), torch.full((1, n), START), torch.zeros(1, n, dtype=torch.long))
    k = (layout or tiny_playout()).segment_of(start_x)
    return PState(torch.full((1, n), start_x, dtype=torch.float64), torch.full((1, n), k),
                  torch.zeros(1, n, dtype=torch.long), torch.full((1, n), -1), torch.full((1, n), -1))


def two_sample_ok(a: np.ndarray, b: np.ndarray, edges: np.ndarray, z: float = 4.5) -> bool:
    ha, hb = np.histogram(a, edges)[0] / len(a), np.histogram(b, edges)[0] / len(b)
    pooled = (ha * len(a) + hb * len(b)) / (len(a) + len(b))
    se = np.sqrt(pooled * (1 - pooled) * (1 / len(a) + 1 / len(b))) + 1e-3
    return bool((np.abs(ha - hb) < z * se).all())


def compare_propagation(layout: ParticleLayout, p: ParticleParams, sched: np.ndarray, start_x: float | None,
                        checks: tuple[int, ...], edges: np.ndarray, jm: JaxParticleModel | None = None) -> None:
    """The JAX and torch steps give the same distribution of the state at the `checks` steps."""
    tm = ParticleSmc(layout, p)
    jm = JaxParticleModel.from_torch(tm) if jm is None else jm
    n = 4000
    s_t = start_states(n, start_x, layout)
    states, cuts = propagate(jm, to_jax(s_t), jm.sched_elements(jnp.asarray(sched[None])), key(1), max(checks))
    assert int(cuts.sum()) == 0
    gen = torch.Generator().manual_seed(2)
    sched_t = torch.as_tensor(sched[None])
    for t in range(1, max(checks) + 1):
        s_t = tm.step(s_t, torch.tensor([t]), sched_t, gen)
        if t not in checks:
            continue
        x_j, x_t = np.asarray(states.x[t - 1, 0]), s_t.x[0].numpy()
        mode_j, mode_t = np.asarray(states.mode[t - 1, 0]), s_t.mode[0].numpy()
        kind_j, kind_t = np.asarray(states.kind[t - 1, 0]), s_t.kind[0].numpy()
        red_j, red_t = (mode_j == AT) & (kind_j == LIGHT), (mode_t == AT) & (kind_t == LIGHT)
        assert two_sample_ok(x_j, x_t, edges), t
        if red_t.sum() > 50:
            assert two_sample_ok(x_j[red_j], x_t[red_t], edges), t
        for code in (AT, QUEUE, DONE):
            a, b = (mode_j == code).mean(), (mode_t == code).mean()
            assert within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * 2 / n)), (t, code, a, b)
        for kind in (LIGHT, DWELL, DWELL_HOLD, HOLD):
            a, b = ((mode_j == AT) & (kind_j == kind)).mean(), ((mode_t == AT) & (kind_t == kind)).mean()
            assert within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * 2 / n)), (t, kind, a, b)


# ------------------------------------------------------------------ 1. propagation


TINY_EDGES = np.array([0, 1, 200, 250, 251, 300, 330, 360, 400, 440, 480, 519, 520, 521, 650, 700, 701, 899, 900, 901])


@pytest.mark.parametrize("start_x", [None, 330.0])
def test_step_matches_torch(start_x: float | None) -> None:
    compare_propagation(tiny_playout(), tiny_params(), np.array([10, 30, 75]), start_x, (8, 25, 45, 70), TINY_EDGES)


def test_hazards_and_ancestor_weights_match_torch() -> None:
    """Deterministic parts, to float precision: departure hazards for every
    episode kind (plain and censored), and `log_ancestor` for a pool of
    particle states against many reference states (all compatibility cases
    occur), and the reference's episode departures."""
    layout, p = tiny_playout(), tiny_params()
    tm = ParticleSmc(layout, p)
    jm = JaxParticleModel.from_torch(tm)
    sched = np.array([10, 30, 75])
    trip = jm.sched_elements(jnp.asarray(sched[None]))
    for kind in (LIGHT, DWELL, DWELL_HOLD, HOLD, START):
        el = 2 if kind == LIGHT else 1
        for t_cur in (3, 8, 19, 20, 26):
            for d in (t_cur, t_cur + 1, 20, t_cur + 7, 40):
                for cens in (False, True):
                    want = float(tm.log_departure(torch.tensor(kind), torch.tensor(3), torch.tensor(el),
                                                  torch.tensor(20), t_cur, d, cens))
                    got = float(jm._log_departure(jnp.int32(kind), jnp.int32(3), jnp.int32(el), jnp.int32(20),
                                                  jnp.int32(t_cur), jnp.int32(d), cens))
                    assert got == pytest.approx(want, rel=1e-10, abs=1e-12) or (got == want == -math.inf)

    # A pool of states at t = 30 and t = 31 from several starts.
    t = 30
    pools = []
    for start_x in (None, 260.0, 330.0, 500.0):
        states, _ = propagate(jm, to_jax(start_states(500, start_x)), trip, key(5), t + 1)
        pools.append(states)
    s_t = JState(*(jnp.concatenate([getattr(st, f.name)[t - 1, 0] for st in pools]) for f in fields(JState)))
    s_next = JState(*(jnp.concatenate([getattr(st, f.name)[t, 0] for st in pools]) for f in fields(JState)))
    rng = np.random.default_rng(6)
    refs = rng.choice(s_next.x.shape[0], 80, replace=False)
    m = s_t.x.shape[0]
    ref = JState(*(getattr(s_next, f.name)[refs] for f in fields(JState)))
    parts = JState(*(jnp.broadcast_to(getattr(s_t, f.name)[None], (80, m)) for f in fields(JState)))
    dep = np.where(np.asarray(ref.mode) == AT, t + 1 + rng.integers(0, 15, 80), -1)
    cens = (np.asarray(ref.mode) == AT) & (rng.random(80) < 0.3)
    got = np.asarray(jm.log_ancestor(parts, ref, jnp.int32(t), jnp.broadcast_to(trip, (80, trip.shape[1])),
                                     JRefAux(jnp.asarray(dep, dtype=jnp.int32), jnp.asarray(cens))))
    dep_t = torch.full((t + 2, 80), -1, dtype=torch.long)
    dep_t[t + 1] = torch.as_tensor(dep)
    cens_t = torch.zeros((t + 2, 80), dtype=torch.bool)
    cens_t[t + 1] = torch.as_tensor(cens)
    batch = TripBatch(torch.zeros(80, t + 2, dtype=torch.float64), torch.zeros(80, t + 2, dtype=torch.bool),
                      torch.full((80,), t + 1), torch.as_tensor(np.repeat(sched[None], 80, 0)))
    want = tm.log_ancestor(to_torch(parts), to_torch(ref), t, torch.arange(80), RefAux(dep_t, cens_t), batch).numpy()
    assert np.array_equal(np.isfinite(got), np.isfinite(want))
    finite = np.isfinite(want)
    assert finite.sum() > 5000 and finite.mean() < 0.9  # both compatible and incompatible pairs occur
    assert np.allclose(got[finite], want[finite], rtol=1e-9, atol=1e-9)
    modes = {int(md) for md in np.asarray(ref.mode)}
    assert {AT, DONE} <= modes or {AT, QUEUE} <= modes  # waiting and other references both occur


# ------------------------------------------------------------------ 2. bootstrap likelihood


def tiny_trips(n: int, seed: int, cadence: tuple[int, int] = (5, 11), linger: int = 20) -> list[ParticleTrip]:
    layout, p = tiny_playout(), tiny_params()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, linger=linger)
        steps = np.array([0] + list(np.cumsum(rng.integers(*cadence, 80))))
        steps = steps[steps <= path.n_steps]
        out.append(ParticleTrip(steps, observe(path, steps, p, layout.length_ft, rng), sched, np.zeros(3, dtype=bool)))
    return out


def test_bootstrap_likelihood_matches_torch() -> None:
    """Likelihood-scale means of the two estimators agree per trip (both
    unbiased for the same quantity), here also through the sharded path."""
    layout, p = tiny_playout(), tiny_params()
    trips = tiny_trips(5, seed=40)
    repeats = 40
    batch = batch_of([t for t in trips for _ in range(repeats)])
    tm = ParticleSmc(layout, p)
    jm = JaxParticleModel.from_torch(tm)
    n_dev = len(jax.devices())
    jb = make_jax_batch(batch) if n_dev == 1 else make_sharded_batch(batch, n_dev)
    ll_j = run_filter(jm, jb, 64, key(7)).log_lik.reshape(len(trips), repeats)
    ll_t = torch_filter(tm, batch, 64, torch.Generator().manual_seed(8)).log_lik.numpy().reshape(len(trips), repeats)
    c = ll_t.mean(1, keepdims=True)
    lj, lt = np.exp(ll_j - c), np.exp(ll_t - c)
    se = np.sqrt(lj.var(1) / repeats + lt.var(1) / repeats)
    assert (np.abs(lj.mean(1) - lt.mean(1)) < 4.5 * se + 1e-3).all(), (lj.mean(1), lt.mean(1), se)


def test_bootstrap_likelihood_unbiased_on_discrete_chain() -> None:
    layout = tiny_layout()
    chain = ReferenceChain(layout, default_params(layout, n_phases=3, seed=7))
    trips = simulated_trips(layout, 7, 3, seed=3)
    exact = np.array([chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips])
    repeats = 40
    batch = discrete_batch([t for t in trips for _ in range(repeats)])
    ll = run_filter(discrete_model(chain, batch), make_jax_batch(batch), 100, key(0)).log_lik
    ratio = np.exp(ll.reshape(len(trips), repeats) - exact[:, None])  # unbiased for 1
    se = ratio.std(1) / math.sqrt(repeats)
    assert (np.abs(ratio.mean(1) - 1) < 4.5 * se + 1e-3).all(), (ratio.mean(1), se)


# ------------------------------------------------------------------ 3. conditional filter with ancestor sampling


@pytree("n_stops")
@dataclass(frozen=True)
class EqualWeightsDiscrete(JaxDiscreteModel):
    """A deliberately broken model: every ancestor weight equal (for the power checks)."""

    def log_ancestor(self, s: JDState, ref_next: JDState, t: Any, trip: Any, aux_next: Any) -> Any:
        return jnp.zeros(s.idx.shape)


@pytree("n_el", "nmax", "n_cross", "compact", "compact_frac")
@dataclass(frozen=True)
class EqualWeightsParticle(JaxParticleModel):
    def log_ancestor(self, s: JState, ref_next: JState, t: Any, trip: Any, aux_next: Any) -> Any:
        return jnp.zeros(s.x.shape)


def broken(model: Any) -> Any:
    cls = EqualWeightsDiscrete if isinstance(model, JaxDiscreteModel) else EqualWeightsParticle
    return cls(**{f.name: getattr(model, f.name) for f in fields(model)})


@pytest.fixture(scope="module")
def discrete_case() -> dict[str, Any]:
    layout = tiny_layout()
    chain = ReferenceChain(layout, default_params(layout, n_phases=3, seed=7))
    trip = simulated_trips(layout, 7, 1, seed=21)[0]
    alpha, beta, mats = forward_backward(chain, trip.steps, trip.dist_ft, trip.sched_steps)
    return {"layout": layout, "chain": chain, "trip": trip, "alpha": alpha, "beta": beta, "mats": mats}


def invariance_failures(case: dict[str, Any], equal_weights: bool) -> list[str]:
    """Started from exact posterior draws, PGAS sweeps with N = 3 must keep
    them exact: P(waited at the light), the mean and distribution of the cell
    at three seconds. Returns the checks that fail."""
    chain, trip, alpha, beta, mats = case["chain"], case["trip"], case["alpha"], case["beta"], case["mats"]
    layout = case["layout"]
    n_steps = int(trip.steps[-1])
    rng = np.random.default_rng(4)
    chains = 2000
    batch = discrete_batch([trip] * chains)
    model = discrete_model(chain, batch)
    if equal_weights:
        model = broken(model)
    jb = make_jax_batch(batch)
    path = JDState(jnp.asarray(backward_sample(chain, alpha, mats, chains, rng), dtype=jnp.int32))
    for sweep in range(3):
        path = run_filter(model, jb, 3, key(10 + sweep), reference=path, keep_path=True).path
    idx = np.asarray(path.idx)
    light_states = np.array([s.kind == "light" for s in chain.states])
    exact_paths = backward_sample(chain, alpha, mats, 20_000, rng)
    p_light = light_states[exact_paths].any(0).mean()
    fails = []
    got = light_states[idx].any(0).mean()
    if not within(got, p_light, math.sqrt(p_light * (1 - p_light) / chains) + 2e-3):
        fails.append(f"P(light) {got:.3f} vs {p_light:.3f}")
    cells = np.array([chain.cell(s) for s in chain.states])
    for t in (n_steps // 4, n_steps // 2, 3 * n_steps // 4):
        post = alpha[t] * beta[t]
        cell_post = np.bincount(cells, weights=post / post.sum(), minlength=layout.n_cells)
        mean_cell = cell_post @ np.arange(layout.n_cells)
        sd_cell = math.sqrt(cell_post @ (np.arange(layout.n_cells) - mean_cell) ** 2)
        if not within(cells[idx[t]].mean(), mean_cell, sd_cell / math.sqrt(chains) + 1e-3):
            fails.append(f"mean cell at {t}")
        for c in np.flatnonzero(cell_post > 0.1):
            f = (cells[idx[t]] == c).mean()
            if not within(f, cell_post[c], math.sqrt(cell_post[c] * (1 - cell_post[c]) / chains) + 1e-3):
                fails.append(f"P(cell {c}) at {t}")
    return fails


def test_conditional_filter_keeps_the_exact_posterior(discrete_case: dict[str, Any]) -> None:
    assert invariance_failures(discrete_case, False) == []
    # Power: equal ancestor weights must be caught.
    assert invariance_failures(discrete_case, True) != []


def test_conditional_filter_matches_forward_backward(discrete_case: dict[str, Any]) -> None:
    """Many independent PGAS chains: P(waited at the light) and the cell at a
    mid-trip second against the forward–backward marginals."""
    chain, trip, alpha, beta, mats = (discrete_case[k] for k in ("chain", "trip", "alpha", "beta", "mats"))
    layout = discrete_case["layout"]
    n_steps = int(trip.steps[-1])
    obs = {int(s): chain.obs_likelihood(float(y)) for s, y in zip(trip.steps, trip.dist_ft)}
    light_states = np.array([s.kind == "light" for s in chain.states])
    move_states = np.array([s.kind == "move" for s in chain.states])
    p_light = 0.0
    for n in range(1, n_steps + 1):
        xi = alpha[n - 1][:, None] * mats[n] * (obs.get(n, 1.0) * beta[n])[None]
        p_light += (xi / xi.sum())[np.ix_(move_states, light_states)].sum()
    mid = n_steps // 2
    post_mid = alpha[mid] * beta[mid]
    cells = np.array([chain.cell(s) for s in chain.states])
    cell_mid = np.bincount(cells, weights=post_mid / post_mid.sum(), minlength=layout.n_cells)

    chains, n_iter, burn = 48, 70, 15
    batch = discrete_batch([trip] * chains)
    model, jb = discrete_model(chain, batch), make_jax_batch(batch)
    path = run_filter(model, jb, 10, key(20), keep_path=True).path
    waited = np.zeros((n_iter - burn, chains))
    at_cell = np.zeros((n_iter - burn, chains), dtype=int)
    for it in range(n_iter):
        path = run_filter(model, jb, 10, key(21 + it), reference=path, keep_path=True).path
        if it >= burn:
            idx = np.asarray(path.idx)
            waited[it - burn] = light_states[idx].any(0)
            at_cell[it - burn] = cells[idx[mid]]
    per_chain = waited.mean(0)
    assert within(per_chain.mean(), p_light, per_chain.std() / math.sqrt(chains) + 1e-3), (per_chain.mean(), p_light)
    for c in np.flatnonzero(cell_mid > 0.05):
        f = (at_cell == c).mean(0)
        assert within(f.mean(), cell_mid[c], f.std() / math.sqrt(chains) + 1e-3), (c, f.mean(), cell_mid[c])


GEWEKE_SCHED = np.array([12, 35, 80])
GEWEKE_STEPS = np.arange(0, 151, 25)


def geweke_summary(x: np.ndarray, k: np.ndarray, mode: np.ndarray, kind: np.ndarray, entry: np.ndarray) -> np.ndarray:
    """As `test_particle.test_pgas_getting_it_right`: marginals and how a path's pieces join up."""
    n_steps = int(GEWEKE_STEPS[-1])
    dep = episode_departures(mode, k, entry)
    waits = (dep - entry)[(mode == AT) & (kind != START)]
    dynamics = [float(np.diff(x).max()), float(waits.max()) if len(waits) else 0.0, float((mode == QUEUE).sum())]
    dynamics += [float(((mode == AT) & (kind == c)).sum()) for c in (DWELL, DWELL_HOLD, HOLD)]
    red = (mode == AT) & (kind == LIGHT)
    reached = np.flatnonzero(x >= 520.0)
    approach = np.flatnonzero(x > 250.0)
    dynamics += [float((520.0 - x[red]).max()) if red.any() else 0.0,
                 float(reached[0]) if len(reached) else float(n_steps + 1),
                 float(reached[0] - approach[0]) if len(reached) and len(approach) else float(n_steps + 1)]
    return np.concatenate([summaries(x, k, mode, kind, entry, GEWEKE_SCHED, n_steps), dynamics])


@pytest.fixture(scope="module")
def geweke_case() -> dict[str, Any]:
    layout, p = tiny_playout(), tiny_params()
    rng = np.random.default_rng(31)
    n_steps = int(GEWEKE_STEPS[-1])

    def prior_path() -> np.ndarray:
        path = simulate_path(layout, p, GEWEKE_SCHED, rng, max_steps=n_steps, linger=10**6,
                             start=sample_initial(layout, GEWEKE_SCHED, rng))
        return np.stack([path.x, path.k, path.mode, path.kind, path.entry])

    reference = np.array([geweke_summary(*prior_path()) for _ in range(4000)])
    start = np.stack([prior_path() for _ in range(800)], -1)  # [5, T + 1, chains]
    return {"layout": layout, "p": p, "reference": reference, "start": start}


def geweke_failures(case: dict[str, Any], equal_weights: bool) -> list[int]:
    """Geweke's joint test: alternately redraw the pings given the path and
    one PGAS sweep (N = 4) given the pings; the paths' summaries must stay at
    their prior distribution. Returns the summaries that drift."""
    layout, p, reference, start = case["layout"], case["p"], case["reference"], case["start"]
    chains = start.shape[-1]
    rng = np.random.default_rng(33)
    model = JaxParticleModel.from_torch(ParticleSmc(layout, p))
    if equal_weights:
        model = broken(model)
    path = JState(*(jnp.asarray(start[i], dtype=jnp.float64 if i == 0 else jnp.int32) for i in range(5)))
    for sweep in range(12):
        x = np.asarray(path.x)
        ys = [observe_x(x[GEWEKE_STEPS, b], p, layout.length_ft, rng) for b in range(chains)]
        batch = make_jax_batch(batch_of([ParticleTrip(GEWEKE_STEPS, y, GEWEKE_SCHED, np.zeros(3, dtype=bool))
                                         for y in ys]))
        path = run_filter(model, batch, 4, key(40 + sweep), reference=path, keep_path=True).path
    arr = [np.asarray(getattr(path, f.name)) for f in fields(JState)]
    got = np.array([geweke_summary(*(a[:, b] for a in arr)) for b in range(chains)])
    fails = []
    for q in range(reference.shape[1]):
        se = math.sqrt(reference[:, q].var() / len(reference) + got[:, q].var() / chains)
        if not within(got[:, q].mean(), reference[:, q].mean(), se):
            fails.append(q)
    return fails


def test_conditional_filter_geweke(geweke_case: dict[str, Any]) -> None:
    assert geweke_failures(geweke_case, False) == []
    # Power: equal ancestor weights must be caught.
    assert geweke_failures(geweke_case, True) != []


def test_forecast_matches_torch() -> None:
    """Forecasts from every ping: the same origins as torch's, and per
    horizon the same mean of the samples and CRPS against the truth
    (within Monte Carlo error over origins)."""
    from aaata_gtfs.model.particle.forecast import forecast as torch_forecast
    from aaata_gtfs.model.particle.forecast import score_samples
    from aaata_gtfs.model.particle.jx.forecast import forecast as jax_forecast
    from aaata_gtfs.model.particle.data import ParticleTrip as Trip

    layout, p = tiny_playout(), tiny_params()
    rng = np.random.default_rng(60)
    trips = []
    for _ in range(12):
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, linger=20)
        steps = np.array([0] + list(np.cumsum(rng.integers(8, 16, 40))))
        steps = steps[steps <= path.n_steps]
        trips.append(Trip(steps, observe(path, steps, p, layout.length_ft, rng), sched, np.zeros(3, dtype=bool),
                          true_dist_ft=path.x.copy()))
    batch = batch_of(trips)
    horizons = [0, 10, 30, 60]
    tm = ParticleSmc(layout, p)
    fj = jax_forecast(JaxParticleModel.from_torch(tm), make_jax_batch(batch), horizons, 200, 100, key(61), chunk=64)
    ft = torch_forecast(tm, batch, horizons, 200, 100, torch.Generator().manual_seed(62))
    assert np.array_equal(fj.trip, ft.trip) and np.array_equal(fj.origin_step, ft.origin_step)
    assert fj.samples.shape == ft.samples.shape
    truth = np.full((len(fj.trip), len(horizons)), np.nan)
    for r, (b, n) in enumerate(zip(fj.trip, fj.origin_step)):
        steps = n + np.array(horizons)
        ok = steps < len(trips[b].true_dist_ft)
        truth[r, ok] = trips[b].true_dist_ft[steps[ok]]
    scored = np.isfinite(truth)
    for k in range(len(horizons)):
        m = scored[:, k]
        mj, mt = fj.samples[m, k].mean(1), ft.samples[m, k].mean(1)
        se = math.sqrt((mj.var() + mt.var()) / m.sum() / 100 * 4 + 1e-6)  # samples per origin, correlated within
        assert abs(mj.mean() - mt.mean()) < 4.5 * max(se, 1.0) + 2.0, (horizons[k], mj.mean(), mt.mean())
    sj = score_samples(fj.samples, np.nan_to_num(truth), scored, np.array(horizons))
    st = score_samples(ft.samples, np.nan_to_num(truth), scored, np.array(horizons))
    for a, b in zip(sj, st):
        assert abs(a.crps_ft - b.crps_ft) < 0.15 * b.crps_ft + 3.0, (a, b)


def test_forecast_pings_matches_torch() -> None:
    """Forecasts of later pings (real data's evaluation): the same
    origin–ping pairs as torch's, and per horizon bin the same mean of the
    samples and CRPS against the observed pings, within Monte Carlo error.
    Sharded over two devices when there are two (the forward simulation)."""
    from aaata_gtfs.model.particle.data import ParticleTrip as Trip
    from aaata_gtfs.model.particle.forecast import forecast_pings as torch_pings
    from aaata_gtfs.model.particle.forecast import score_ping_forecasts
    from aaata_gtfs.model.particle.jx.forecast import forecast_pings as jax_pings

    layout, p = tiny_playout(), replace(tiny_params(), outlier=0.05)
    rng = np.random.default_rng(63)
    trips = []
    for _ in range(10):
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, linger=20)
        steps = np.array([0] + list(np.cumsum(rng.integers(8, 16, 40))))
        steps = steps[steps <= path.n_steps]
        trips.append(Trip(steps, observe(path, steps, p, layout.length_ft, rng), sched, np.zeros(3, dtype=bool)))
    batch = batch_of(trips)
    tm = ParticleSmc(layout, p)
    pj = jax_pings(JaxParticleModel.from_torch(tm), make_jax_batch(batch), 40, 200, 100, p.sigma_ft, p.outlier,
                   layout.length_ft, key(64), chunk=32, devices=jax.devices()[:2])
    pt = torch_pings(tm, batch, 40, 200, 100, p.sigma_ft, p.outlier, layout.length_ft,
                     torch.Generator().manual_seed(65))

    def order(f: Any) -> np.ndarray:
        return np.lexsort((f.horizon, f.origin_step, f.trip))

    oj, ot = order(pj), order(pt)
    for field in ("trip", "origin_step", "horizon", "observed_ft"):
        assert np.array_equal(getattr(pj, field)[oj], getattr(pt, field)[ot]), field
    bins = [1, 15, 30, 41]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pj.horizon[oj] >= lo) & (pj.horizon[oj] < hi)
        mj, mt = pj.samples[oj][m].mean(1), pt.samples[ot][m].mean(1)
        se = math.sqrt((mj.var() + mt.var()) / m.sum() / 100 * 4 + 1e-6)
        assert abs(mj.mean() - mt.mean()) < 4.5 * max(se, 1.0) + 2.0, (lo, mj.mean(), mt.mean())
    sj = score_ping_forecasts(pj.samples, pj.observed_ft, pj.horizon, bins)
    st = score_ping_forecasts(pt.samples, pt.observed_ft, pt.horizon, bins)
    for a, b in zip(sj, st):
        assert a.n == b.n and abs(a.crps_ft - b.crps_ft) < 0.15 * b.crps_ft + 3.0, (a, b)
        assert abs(a.coverage - b.coverage) < 0.08, (a, b)


def test_particle_study_runs_with_jax(tmp_path: Any) -> None:
    """`scripts/particle_study.py recovery --backend jax` end to end at tiny
    sizes, with the trips split over two host devices (its own process: the
    XLA flags must be set before jax is imported)."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).parent.parent / "scripts" / "particle_study.py"
    out = tmp_path / "rec"
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1"}
    env.pop("XLA_FLAGS", None)
    cmd = [sys.executable, str(script), "recovery", "--backend", "jax", "--shards", "2", "--length-mi", "0.5",
           "--trips", "4", "--test-trips", "2", "--particles", "10", "--iters", "2", "--burn-in", "1",
           "--eval-trips", "2", "--ll-particles", "20", "--ll-repeats", "2", "--forecast-particles", "20",
           "--forecast-samples", "10", "--max-horizon", "60", "--threads", "1", "--out", str(out)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "2 shard(s)" in res.stdout
    summary = json.loads((out / "summary.json").read_text())
    assert summary["args"]["backend"] == "jax"
    assert {"fitted", "truth", "fitted_train", "truth_train"} <= set(summary["log_lik"])
    assert all(np.isfinite(v["mean"]) for v in summary["log_lik"].values())
    assert {"truth", "fit", "constant speed"} <= set(summary["forecasts"])


# ------------------------------------------------------------------ 4. crossing cap


def packed_layout() -> tuple[ParticleLayout, ParticleParams]:
    """Stops 10 ft apart and a light right after them: a ~60 ft step crosses
    several elements; the queue can reach back past all of them."""
    elements = (ParticleElement("stop", 0.0, "s0", 1),
                *(ParticleElement("stop", 300.0 + 10 * i, f"s{i + 1}", i + 2) for i in range(5)),
                ParticleElement("light", 352.0, "1"), ParticleElement("stop", 700.0, "s6", 7))
    layout = ParticleLayout("packed", 900.0, elements)
    n_seg, n_stops = layout.n_segments, len(layout.stops)
    p = ParticleParams(
        seg_mu=np.full(n_seg, np.log(60.0)), seg_sigma=np.full(n_seg, 0.3), seg_queue=np.full(n_seg, 0.03),
        queue_exit=0.3, p_red=np.array([0.5]), red_log_mean=np.log([20.0]), red_tau=0.3,
        red_q_log_mean=np.log([30.0]), red_q_sigma=0.6,
        p_stop=np.full(n_stops, 0.2), dwell_mu=np.full(n_stops, np.log(6.0)), dwell_sigma=np.full(n_stops, 0.5),
        p_hold=np.full(n_stops, 0.3), sigma_ft=10.0, outlier=0.01)
    return layout, p


def test_crossing_cap() -> None:
    layout, p = packed_layout()
    cap = crossing_cap(layout.positions(), 300.0)
    assert cap == 7  # from the stop at 300 ft, six elements within 300 ft, plus the trailing approach
    sched = np.array([0, 20, 20, 25, 25, 30, 60])
    edges = np.array([0, 150, 299, 300, 305, 310, 315, 320, 325, 330, 335, 340, 345, 352, 353, 400, 700, 701, 899, 901])
    compare_propagation(layout, p, sched, 280.0, (3, 6, 12, 25), edges)
    # Too few passes: a step that crosses more elements is reported, never silently cut.
    jm = JaxParticleModel.from_torch(ParticleSmc(layout, p), n_cross=2)
    _, cuts = propagate(jm, to_jax(start_states(2000, 280.0, layout)), jm.sched_elements(jnp.asarray(sched[None])), key(3), 6)
    assert int(cuts.sum()) > 0
    trip = ParticleTrip(np.array([0, 5, 10, 20]), np.array([280.0, 340.0, 400.0, 700.0]), sched,
                        np.zeros(len(sched), dtype=bool))
    jb = make_jax_batch(batch_of([trip] * 20))
    with pytest.raises(CrossingCapExceeded):
        run_filter(jm, jb, 200, key(4))
    assert run_filter(jm, jb, 200, key(4), check_overflow=False).overflow > 0


# ------------------------------------------------------------------ 5. SAEM


def test_saem_jax_matches_torch() -> None:
    """The same small fit as `test_particle.test_saem_recovers_parameters`
    with each backend: both recover the truth, and agree with each other."""
    layout, p = tiny_playout(), tiny_params()
    trips = tiny_trips(40, seed=21)
    batch = batch_of(trips)
    config = SaemConfig(30, 40, 20)
    fits = {b: saem_backend(ParticleFamily(layout), uninformed_params(layout), batch, config, 22, backend=b)
            for b in ("jax", "torch")}
    for res in fits.values():
        err = recovery_errors(res.params, p, layout)
        assert abs(res.params.sigma_ft - p.sigma_ft) < 3
        assert err["effective_speed_mph"].rmse < 1.5
        assert err["dwell_s"].rmse < 5.0
        assert err["red_wait_s"].rmse < 8.0
        assert err["p_hold"].rmse < 0.25
        assert len(res.trace) == 40 and all(0 <= i.changed <= 1 for i in res.info)
        assert isinstance(res.path, PState) and res.path.x.shape == (batch.n_steps + 1, batch.size)
    a, b = fits["jax"].params, fits["torch"].params
    between = recovery_errors(a, b, layout)
    assert abs(a.sigma_ft - b.sigma_ft) < 2.0
    assert between["effective_speed_mph"].rmse < 1.5
    assert between["p_hold"].rmse < 0.25


def test_saem_jax_on_discrete_chain_reaches_mle() -> None:
    from aaata_gtfs.model.fit import fit_lbfgs, mean_log_likelihood
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    trips = simulated_trips(layout, 11, 25, seed=12)
    model = ForwardModel(layout)
    start = replace(Parameters(layout, n_phases=3).to_params(), sigma_ft=50.0)
    mle = Parameters(layout, n_phases=3).set_from(start)
    fit_lbfgs(model, mle, trips, max_iter=80)
    ll_mle = mean_log_likelihood(model, mle, trips)
    res = saem_backend(DiscreteFamily(layout, weight=1.0), start, discrete_batch(trips), SaemConfig(20, 60, 30), 1)
    ll_saem = mean_log_likelihood(model, Parameters(layout, n_phases=3).set_from(res.params), trips)
    assert ll_saem > ll_mle - 0.015, (ll_saem, ll_mle)


def test_paths_and_reference_aux() -> None:
    """Traced-back paths are paths (a bus never goes back; this caught step
    0's ancestors applied twice), and the reference's episode departures
    match torch's."""
    layout, p = tiny_playout(), tiny_params()
    batch = batch_of(tiny_trips(40, seed=21))  # the SAEM test's (it reuses the compiled filters)
    tm = ParticleSmc(layout, p)
    jm = JaxParticleModel.from_torch(tm)
    jb = make_jax_batch(batch)
    path = run_filter(jm, jb, 30, key(51), keep_path=True).path
    for ref in (None, path):
        new = run_filter(jm, jb, 30, key(52), reference=ref, keep_path=True).path
        assert (np.diff(np.asarray(new.x), axis=0) >= 0).all() and (np.diff(np.asarray(new.k), axis=0) >= 0).all()
    aux = jm.reference_aux(path, jb.last)
    want = tm.reference_aux(to_torch(path), batch)
    assert np.array_equal(np.asarray(aux.departure), want.departure.numpy())
    assert np.array_equal(np.asarray(aux.censored), want.censored.numpy())
    assert (np.asarray(path.mode) == AT).any()
