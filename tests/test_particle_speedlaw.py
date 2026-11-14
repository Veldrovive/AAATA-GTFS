"""The particle model's optional speed-law parts (E030): time-of-day offsets,
regimes per segment visit, and the hierarchical shrinkage of step laws.

As `test_particle.py` does for the plain model:

1. the simulator against the spec (step laws per segment, regime and
   time-of-day bin; regime draws per visit; the regime lasting the visit);
2. the filters' step against the simulator in distribution (positions,
   modes, regimes), and `log_ancestor` against Monte Carlo one-step
   transitions of `step`, with **power checks**: dropping the fresh regime
   draw's probability, or letting a reference on the particle's segment take
   any regime, must fail;
3. PGAS by Geweke's joint test with regimes and offsets;
4. the M-step: the joint step-law update maximises the complete-data
   likelihood; the shrinkage recovers its hyperparameters;
5. SAEM: recovery with regimes and offsets on, and the regression the
   variant is for: on trips with overdispersed segment speeds (a regime
   mixture), the plain model widens the step spread and the regime model
   keeps it near the truth.

Run with `JAX_PLATFORMS=cpu`.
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
from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout  # noqa: E402
from aaata_gtfs.model.particle.model import MODEL_META, ParticleModel, RefAux, State  # noqa: E402
from aaata_gtfs.model.particle.params import (  # noqa: E402
    DAY_S, N_TOD, ParticleParams, tod_bin, uninformed_params, with_speed_parts,
)
from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig, saem  # noqa: E402
from aaata_gtfs.model.particle.simulate import (  # noqa: E402
    AT, DONE, DWELL, LIGHT, MOVE, NONE, QUEUE, START, law_of, observe, sample_initial, simulate_path,
)
from aaata_gtfs.model.particle.smc import make_filter_batch, pytree, run_filter  # noqa: E402
from aaata_gtfs.model.particle.stats import (  # noqa: E402
    Prior, SpeedPrior, SuffStats, _shrunk_step_law, m_step, step_law_mstep,
)
from tests.test_particle import (  # noqa: E402
    GEWEKE_SCHED, GEWEKE_STEPS, TINY_EDGES, broken, geweke_summary, key, observe_x, tiny_params, tiny_playout,
    two_sample_ok, within,
)

#: Step 20 of a trip with this code is 07:00 on a weekday: a time-of-day bin edge.
EDGE_CODE = 7 * 3600 - 20


def speed_params(tod: bool = True, regimes: bool = True) -> ParticleParams:
    p = tiny_params()
    if tod:
        p = replace(p, tod_offset=np.linspace(-0.3, 0.3, N_TOD))
    if regimes:
        p = replace(p, regime_p=np.array([0.3, 0.5, 0.25, 0.4, 0.6]), regime_shift=math.log(0.5))
    return p


def rlanes(n: int, x: float, k: int, mode: int, kind: int = NONE, entry: int = -1, regime: int = 0) -> State:
    """`n` lanes of one trip in the same state, with a regime."""
    return State(jnp.full((1, n), x, dtype=jnp.float64),
                 *(jnp.full((1, n), v, dtype=jnp.int32) for v in (k, mode, kind, entry, regime)))


def trip_data(model: ParticleModel, sched: np.ndarray, code: int) -> Any:
    return model.sched_elements(jnp.asarray(sched[None]), jnp.asarray([code]))


# ------------------------------------------------------------------ 1. simulator


def test_simulator_speed_parts_match_spec() -> None:
    layout, p = tiny_playout(), speed_params()
    rng = np.random.default_rng(3)
    log_d, segs, regs, tods = [], [], [], []
    visits = np.zeros(layout.n_segments)
    slow = np.zeros(layout.n_segments)
    for i in range(1500):
        sched = np.array([rng.integers(0, 21), rng.integers(10, 50), rng.integers(40, 110)])
        code = EDGE_CODE + (DAY_S if i % 3 == 0 else 0)
        path = simulate_path(layout, p, sched, rng, linger=5, start_tod=code)
        assert path.regime is not None and path.step_regimes is not None and path.step_tods is not None
        log_d.append(path.log_steps)
        segs.append(path.step_segments)
        regs.append(path.step_regimes)
        tods.append(path.step_tods)
        laws = np.array([law_of(layout, float(x), int(k)) for x, k in zip(path.x, path.k)])
        done = path.mode == DONE
        assert (path.regime[done] == 0).all()
        # A regime is drawn at the start and whenever a step ends on another segment; otherwise it lasts.
        new = np.concatenate([[True], laws[1:] != laws[:-1]]) & ~done
        keep = ~new & ~done
        assert (path.regime[1:][keep[1:]] == path.regime[:-1][keep[1:]]).all()
        np.add.at(visits, laws[new], 1.0)
        np.add.at(slow, laws[new], path.regime[new].astype(float))
    # The time-of-day bins of a trip starting at EDGE_CODE: bin 0 (or 6) before step 20, 1 (7) after.
    assert tod_bin(EDGE_CODE, 19) == 0 and tod_bin(EDGE_CODE, 20) == 1 and tod_bin(EDGE_CODE + DAY_S, 20) == 7
    ld, sg, rg, td = (np.concatenate(v) for v in (log_d, segs, regs, tods))
    assert p.tod_offset is not None and p.regime_p is not None
    checked = 0
    for s in range(1, 5):
        assert within(slow[s] / visits[s], p.regime_p[s], math.sqrt(p.regime_p[s] * (1 - p.regime_p[s]) / visits[s]))
        for c in (0, 1):
            for h in (0, 1, 6, 7):
                v = ld[(sg == s) & (rg == c) & (td == h)]
                if len(v) < 200:
                    continue
                mean = p.seg_mu[s] + c * p.regime_shift + p.tod_offset[h]
                assert within(v.mean(), mean, p.seg_sigma[s] / math.sqrt(len(v))), (s, c, h)
                assert abs(v.std() / p.seg_sigma[s] - 1) < 0.1, (s, c, h)
                checked += 1
    assert checked >= 16


def test_speed_parts_off_leave_the_simulator_unchanged() -> None:
    """With both parts off, the simulator draws exactly what it drew before (no extra random numbers)."""
    layout, p = tiny_playout(), tiny_params()
    a = simulate_path(layout, p, np.array([10, 30, 75]), np.random.default_rng(5))
    b = simulate_path(layout, replace(p, regime_shift=0.0), np.array([10, 30, 75]), np.random.default_rng(5),
                      start_tod=12345)
    assert np.array_equal(a.x, b.x) and a.regime is None and a.step_tods is None


# ------------------------------------------------------------------ 2. the filters' model against the simulator


@pytest.mark.parametrize("start_x", [None, 330.0])
def test_step_with_speed_parts_matches_simulator(start_x: float | None) -> None:
    layout, p = tiny_playout(), speed_params()
    assert p.regime_p is not None
    sched, code = np.array([10, 30, 75]), EDGE_CODE
    checks = (8, 25, 45, 70)
    n_sim, n = 3000, 4000
    rng = np.random.default_rng(4)
    start = None if start_x is None else (start_x, None)
    sims = [simulate_path(layout, p, sched, rng, max_steps=max(checks), linger=10**6, start=start, start_tod=code)
            for _ in range(n_sim)]
    model = ParticleModel.build(layout, p)
    if start_x is None:
        x0, k0, mode0, kind0, entry0 = 0.0, 1, AT, START, 0
    else:
        x0, k0, mode0, kind0, entry0 = start_x, layout.element_segment_of(start_x), MOVE, NONE, -1
    c0 = (rng.random(n) < p.regime_p[law_of(layout, x0, k0)]).astype(np.int32)
    s0 = replace(rlanes(n, x0, k0, mode0, kind0, entry0), regime=jnp.asarray(c0[None]))
    states, cut = propagate(model, s0, jnp.zeros(1, jnp.int32), trip_data(model, sched, code), key(1), max(checks))
    assert int(cut) == 0
    for t in checks:
        x, mode, reg = (np.asarray(getattr(states, f)[t - 1, 0]) for f in ("x", "mode", "regime"))
        sx = np.array([path.x[t] for path in sims])
        smode = np.array([path.mode[t] for path in sims])
        sreg = np.array([path.regime[t] for path in sims])  # pyrefly: ignore[unsupported-operation]
        assert two_sample_ok(x, sx, TINY_EDGES), t
        for c in (0, 1):
            assert two_sample_ok(x[reg == c], sx[sreg == c], TINY_EDGES), (t, c)
        pairs = [((mode == c).mean(), (smode == c).mean()) for c in (AT, QUEUE, DONE)]
        pairs += [((reg == 1).mean(), (sreg == 1).mean()), (((reg == 1) & (mode == AT)).mean(),
                                                            ((sreg == 1) & (smode == AT)).mean())]
        for a, b in pairs:
            assert within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * (1 / n + 1 / n_sim))), (t, a, b)


@pytree(*MODEL_META)
@dataclass(frozen=True)
class NoFreshDrawParticle(ParticleModel):
    """Deliberately broken (power check): a reference that moved to another segment gets its regime for free."""

    def _regime_terms(self, regime: Any, seg: Any, ref: State) -> tuple[Any, Any]:
        ok, _ = super()._regime_terms(regime, seg, ref)
        return ok, jnp.zeros(())


@pytree(*MODEL_META)
@dataclass(frozen=True)
class AnyRegimeParticle(ParticleModel):
    """Deliberately broken (power check): a reference on the particle's segment may have any regime."""

    def _regime_terms(self, regime: Any, seg: Any, ref: State) -> tuple[Any, Any]:
        _, fresh = super()._regime_terms(regime, seg, ref)
        return jnp.ones((), bool), fresh


def regime_ancestor_failures(model: ParticleModel, code: int) -> list[str]:
    """As `test_particle.ancestor_weight_failures`, with regimes (and the time
    of day, `code` putting step `t + 1` in another bin than `t`): ratios of
    `log_ancestor` between particles in both regimes, on the reference's
    segment and on the one before it, against Monte Carlo one-step transitions
    of `step`. Returns the failed checks."""
    t = 50
    trip = trip_data(model, np.array([10, 30, 75]), code)
    #            x      k  mode   kind  entry regime
    particles = [(250.0, 2, MOVE, -1, -1, 0),  # 0 at the approach's start, free
                 (250.0, 2, MOVE, -1, -1, 1),  # 1 ... slow
                 (270.0, 2, MOVE, -1, -1, 0),  # 2 part-way along
                 (270.0, 2, MOVE, -1, -1, 1),  # 3
                 (280.0, 2, QUEUE, -1, -1, 1),  # 4 queued, slow
                 (250.0, 2, AT, DWELL, t - 6, 0),  # 5 dwelling at the stop (its regime is the next segment's)
                 (235.0, 1, MOVE, -1, -1, 0),  # 6 before the stop (another segment)
                 (235.0, 1, MOVE, -1, -1, 1),  # 7
                 (480.0, 3, MOVE, -1, -1, 1),  # 8 red served
                 (500.0, 2, MOVE, -1, -1, 0),  # 9 close to the light
                 (500.0, 2, MOVE, -1, -1, 1),  # 10
                 (530.0, 3, MOVE, -1, -1, 1),  # 11 past it, slow
                 (530.0, 3, MOVE, -1, -1, 0),  # 12 past it, free
                 (470.0, 3, MOVE, -1, -1, 1),  # 13 red served, further back
                 (480.0, 3, MOVE, -1, -1, 0)]  # 14 red served, free
    refs = [((285.0, 2, MOVE, -1, -1, 0), 2.0),  # on the approach, free: same segment for 0-5, fresh for 6-7
            ((285.0, 2, MOVE, -1, -1, 1), 2.0),  # ... slow
            ((290.0, 3, AT, LIGHT, t + 1, 0), 8.0),  # stopped for the red (still the approach's segment)
            ((545.0, 3, MOVE, -1, -1, 1), 3.0),  # past the light: fresh for 9-10, same segment for 11-12
            ((545.0, 3, MOVE, -1, -1, 0), 3.0),
            ((495.0, 3, MOVE, -1, -1, 1), 3.0)]  # red served, still short of it
    n = 400_000
    names = ("x", "k", "mode", "kind", "entry", "regime")
    nxt = [propagate(model, rlanes(n, *pt), jnp.full(1, t, jnp.int32), trip, key(13 + i), 1)[0]
           for i, pt in enumerate(particles)]
    nxt = [tuple(np.asarray(getattr(s, f)[0, 0]) for f in names) for s in nxt]
    m = len(particles)
    ps = State(*(jnp.asarray([[v[i] for v in particles]], dtype=jnp.float64 if i == 0 else jnp.int32)
                 for i in range(6)))
    log_ancestor = jax.jit(lambda mdl, *a: mdl.log_ancestor(*a))
    fails = []
    for (rx, rk, rmode, rkind, rentry, rreg), half in refs:
        counts = []
        for x, k, mode, kind, entry, reg in nxt:
            hit = ((k == rk) & (mode == rmode) & (kind == rkind) & (entry == rentry) & (reg == rreg)
                   & (np.abs(x - rx) <= half))
            counts.append(int(hit.sum()))
        grid = np.linspace(rx - half, rx + half, 21) if half else np.array([rx])
        g = len(grid)
        ref = State(jnp.asarray(grid), *(jnp.full(g, v, jnp.int32) for v in (rk, rmode, rkind, rentry, rreg)))
        dep = jnp.full(g, -1, jnp.int32)
        la_grid = np.asarray(log_ancestor(model, State(*(jnp.broadcast_to(getattr(ps, f), (g, m)) for f in names)),
                                          ref, jnp.int32(t), jnp.broadcast_to(trip, (g, trip.shape[1])),
                                          RefAux(dep, jnp.zeros(g, bool))))
        la = np.logaddexp.reduce(la_grid, 0) - math.log(g)
        ok = [i for i, c in enumerate(counts) if c >= 400]
        if len(ok) < 2:
            return [f"ref {rx}/{rreg}: too few particles reach it ({counts})"]
        for i, c in enumerate(counts):
            if c == 0 and np.isfinite(la[i]) and la[i] - la[ok[0]] >= math.log(30 / counts[ok[0]]):
                fails.append(f"ref {rx}/{rreg}: particle {i} unseen but weighted")
            if not np.isfinite(la[i]) and c:
                fails.append(f"ref {rx}/{rreg}: particle {i} seen but weight 0")
        base = ok[0]
        for i in ok[1:]:
            mc = math.log(counts[i] / counts[base])
            se = math.sqrt(1 / counts[i] + 1 / counts[base])
            if abs((la[i] - la[base]) - mc) >= 4.5 * se + 0.01:
                fails.append(f"ref {rx}/{rreg}: particle {i} vs {base}: {la[i] - la[base]:.3f} vs {mc:.3f}")
    return fails


def test_ancestor_weights_with_regimes_match_step() -> None:
    p = replace(speed_params(), seg_mu=np.log([20.0, 30.0, 30.0, 25.0, 22.0]),
                seg_sigma=np.array([0.3, 0.5, 0.5, 0.4, 0.35]))
    model = ParticleModel.build(tiny_playout(), p)
    code = 7 * 3600 - 51  # step 50 → 51 crosses 07:00 (offsets −0.25 → −0.19)
    assert regime_ancestor_failures(model, code) == []
    # Power: dropping the fresh draw's probability, or the regime constraint, must be caught.
    assert regime_ancestor_failures(broken(model, NoFreshDrawParticle), code) != []
    assert regime_ancestor_failures(broken(model, AnyRegimeParticle), code) != []


# ------------------------------------------------------------------ 3. PGAS


def regime_summary(x: np.ndarray, k: np.ndarray, mode: np.ndarray, kind: np.ndarray, entry: np.ndarray,
                   regime: np.ndarray) -> np.ndarray:
    """`geweke_summary` plus how the regimes run: the share of slow seconds, the regime mid-trip and at
    the first ping after the start, and the number of regime changes."""
    extra = [float(regime.mean()), float(regime[75]), float(regime[25]), float((np.diff(regime) != 0).sum())]
    return np.concatenate([geweke_summary(x, k, mode, kind, entry), extra])


def test_pgas_geweke_with_speed_parts() -> None:
    """Geweke's joint test (as `test_particle.test_pgas_geweke`), with regimes
    and time-of-day offsets on: the prior joint of path and pings is
    invariant under (pings | path, one PGAS sweep | pings)."""
    layout, p = tiny_playout(), speed_params()
    rng = np.random.default_rng(41)
    n_steps = int(GEWEKE_STEPS[-1])
    code = EDGE_CODE + 40

    def prior_path() -> np.ndarray:
        path = simulate_path(layout, p, GEWEKE_SCHED, rng, max_steps=n_steps, linger=10**6,
                             start=sample_initial(layout, GEWEKE_SCHED, rng), start_tod=code)
        assert path.regime is not None
        return np.stack([path.x, path.k, path.mode, path.kind, path.entry, path.regime])

    reference = np.array([regime_summary(*prior_path()) for _ in range(3000)])
    chains = 600
    start = np.stack([prior_path() for _ in range(chains)], -1)
    model = ParticleModel.build(layout, p)
    path = State(*(jnp.asarray(start[i], dtype=jnp.float64 if i == 0 else jnp.int32) for i in range(6)))
    for sweep in range(10):
        x = np.asarray(path.x)
        ys = [observe_x(x[GEWEKE_STEPS, b], p, layout.length_ft, rng) for b in range(chains)]
        batch = batch_of([ParticleTrip(GEWEKE_STEPS, y, GEWEKE_SCHED, np.zeros(3, dtype=bool)) for y in ys])
        fb = make_filter_batch(replace(batch, tod=np.full(chains, code)))
        path = run_filter(model, fb, 4, key(60 + sweep), reference=path, keep_path=True).path
    arr = [np.asarray(getattr(path, f.name)) for f in fields(State)[:6]]
    got = np.array([regime_summary(*(a[:, b] for a in arr)) for b in range(chains)])
    for q in range(reference.shape[1]):
        se = math.sqrt(reference[:, q].var() / len(reference) + got[:, q].var() / chains)
        assert within(got[:, q].mean(), reference[:, q].mean(), se), q


# ------------------------------------------------------------------ 4. M-step


def test_step_law_mstep_maximises_the_complete_data_likelihood() -> None:
    """The joint update of (seg_mu, seg_sigma, tod_offset, regime_shift)
    reaches a stationary point of the penalised complete-data log-likelihood,
    and without the parts the M-step is the closed form."""
    rng = np.random.default_rng(7)
    s, h, c = 4, 3, 2
    mu, sig = rng.normal(3.3, 0.3, s), rng.uniform(0.2, 0.6, s)
    tod, shift = np.array([-0.2, 0.05, 0.15]), -0.6
    n = rng.integers(20, 400, (s, h, c)).astype(float)
    sm, ss = np.zeros((s, h, c)), np.zeros(s)
    for i in range(s):
        for j in range(h):
            for r in range(c):
                v = rng.normal(mu[i] + tod[j] + r * shift, sig[i], int(n[i, j, r]))
                sm[i, j, r], ss[i] = v.sum(), ss[i] + (v**2).sum()
    st = SuffStats(**{f.name: np.zeros(s) if f.name.startswith(("seg_", "regime_")) else np.zeros(())
                      for f in fields(SuffStats)})
    st = replace(st, seg_n=n.sum((1, 2)), seg_sum=sm.sum((1, 2)), seg_sumsq=ss, step_cell_n=n[:, None],
                 step_cell_sum=sm[:, None])  # (no acceleration cells)
    prior = Prior()
    f_mu, f_sig, _, f_tod, f_shift = step_law_mstep(st, prior, True, True)
    assert f_tod is not None
    assert np.allclose(f_tod - f_tod[0], tod - tod[0], atol=0.05)
    assert abs(f_shift - shift) < 0.05

    def objective(theta: np.ndarray) -> float:
        m, lv = theta[:s], theta[s:2 * s]
        d, sh = theta[2 * s:2 * s + h], theta[-1]
        mean = m[:, None, None] + d[None, :, None] + sh * np.arange(c)[None, None, :]
        var = np.exp(lv)
        rss = ss - 2 * (mean * sm).sum((1, 2)) + (n * mean**2).sum((1, 2))
        w = prior.weight
        ll = -0.5 * (n.sum((1, 2)) + w) * lv - 0.5 * (rss + w * (m - prior.seg_mu) ** 2 + w * prior.seg_sigma**2) / var
        pri = -0.5 * w * (d**2).sum() / prior.tod_sd**2 - 0.5 * w * (sh - prior.regime_shift) ** 2 / prior.regime_shift_sd**2
        return float(ll.sum() + pri)

    theta = np.concatenate([f_mu, 2 * np.log(f_sig), f_tod, [f_shift]])
    base = objective(theta)
    for i in range(len(theta)):
        for eps in (1e-4, -1e-4):
            th = theta.copy()
            th[i] += eps
            assert objective(th) <= base + 1e-7, (i, eps, objective(th) - base)
    # Without the parts the M-step is the closed form, and the parts stay off.
    plain = SuffStats(**{f.name: getattr(st, f.name) for f in fields(st)} | {
        "step_cell_n": n.sum((1, 2))[:, None, None, None], "step_cell_sum": sm.sum((1, 2))[:, None, None, None]})
    b = m_step(plain)
    assert np.allclose(b.seg_mu, (st.seg_sum + prior.weight * prior.seg_mu) / (st.seg_n + prior.weight))
    assert b.tod_offset is None and b.regime_p is None


def test_shrunk_step_law_recovers_hyperparameters() -> None:
    """Empirical Bayes: segment laws drawn from a normal-scaled-inverse-χ²
    with known hyperparameters; the estimates are near them, and a segment
    with few steps is pulled towards the shared values."""
    rng = np.random.default_rng(8)
    s, m0, k0, nu0, s0 = 300, 3.4, 40.0, 12.0, 0.4
    var = nu0 * s0**2 / rng.chisquare(nu0, s)
    mu = rng.normal(m0, np.sqrt(var / k0))
    n = rng.integers(30, 300, s).astype(float)
    n[0] = 3.0
    xs = [rng.normal(mu[i], math.sqrt(var[i]), int(n[i])) for i in range(s)]
    sm, ss = np.array([x.sum() for x in xs]), np.array([(x**2).sum() for x in xs])
    f_mu, f_sig, hyper = _shrunk_step_law(n, sm, ss, SpeedPrior())
    assert abs(hyper["m0"] - m0) < 0.05 and abs(hyper["s0"] - s0) < 0.05
    assert 6 < hyper["nu0"] < 25 and 15 < hyper["kappa0"] < 100
    raw = math.sqrt(max(ss[0] / 3 - (sm[0] / 3) ** 2, 0.0))
    assert abs(f_sig[0] - hyper["s0"]) < abs(raw - hyper["s0"]) + 1e-9
    fixed = _shrunk_step_law(n, sm, ss, SpeedPrior(nu0=1e5))[1]
    assert np.allclose(fixed, fixed[0], rtol=0.05)  # a very strong prior: every segment at the shared spread


# ------------------------------------------------------------------ 5. SAEM


def long_layout() -> ParticleLayout:
    """6,000 ft with long segments: stops at 0, 2,000 and 4,500 ft, a light at 3,200 ft."""
    return ParticleLayout("long", 6000.0, (
        ParticleElement("stop", 0.0, "s0", 1), ParticleElement("stop", 2000.0, "s1", 2),
        ParticleElement("light", 3200.0, "1"), ParticleElement("stop", 4500.0, "s2", 3),
    ))


def long_params(regimes: bool) -> ParticleParams:
    """Free flow 30 mph-ish with a small per-second spread; with `regimes`, 40% of segment visits at 40% of it."""
    sig = 0.3
    p = ParticleParams(
        seg_mu=np.full(5, math.log(40.0)) - sig**2 / 2, seg_sigma=np.full(5, sig), seg_queue=np.full(5, 0.01),
        queue_exit=0.2, p_red=np.array([0.5]), red_log_mean=np.log([40.0]), red_tau=0.3,
        red_q_log_mean=np.log([100.0]), red_q_sigma=0.5, p_stop=np.array([0.5, 0.5, 0.5]),
        dwell_mu=np.log([10.0, 12.0, 8.0]), dwell_sigma=np.full(3, 0.5), p_hold=np.array([0.9, 0.1, 0.1]),
        sigma_ft=30.0, outlier=0.01,
    )
    return replace(p, regime_p=np.full(5, 0.4), regime_shift=math.log(0.4)) if regimes else p


def long_trips(p: ParticleParams, n: int, seed: int) -> list[ParticleTrip]:
    layout = long_layout()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sched = np.array([rng.integers(0, 30), rng.integers(60, 120), rng.integers(150, 260)])
        path = simulate_path(layout, p, sched, rng, linger=10)
        steps = np.array([0] + list(np.cumsum(rng.integers(25, 36, 40))))
        steps = steps[steps <= path.n_steps]
        out.append(ParticleTrip(steps, observe(path, steps, p, layout.length_ft, rng), sched, np.zeros(3, bool),
                                true_dist_ft=path.x.copy()))
    return out


def test_regimes_keep_the_truth_where_the_plain_model_drifts() -> None:
    """The regression E030 is about: segment speeds overdispersed by a regime
    mixture (40% of visits at 40% of the speed), observation noise held at
    the truth's. Started at the truth, the plain model (no regimes) drifts
    away from it to explain the slow visits: in these simulations it does so
    through the queue (queue entry several times the truth's, exit halved;
    the step spread barely moves), on real data through the step spread
    (E030); the regime model stays at the truth (step spread 0.3, rare
    queueing). From uninformed values, the regime model finds the mixture
    (shift and P(slow)); its step spread moves only slowly from the start's
    0.5 (an EM ridge: frequent short queue stops trade off against it), so
    that isn't asserted."""
    layout, truth = long_layout(), long_params(True)
    assert truth.regime_p is not None
    batch = batch_of(long_trips(truth, 60, 3))
    config = SaemConfig(40, 40, 20)
    family = ParticleFamily(layout, fixed_sigma_ft=30.0)
    moved = np.array([1, 2, 3, 4])  # segment 0 is the first stop's hold, rarely driven
    w = layout.segment_lengths_ft()[moved]

    def lw(v: np.ndarray) -> float:
        return float(np.average(v[moved], weights=w))

    plain = saem(family, replace(truth, regime_p=None, regime_shift=0.0), batch, config, 5).params
    reg = saem(family, truth, batch, config, 5).params
    assert lw(plain.seg_queue) > 3 * lw(truth.seg_queue) and plain.queue_exit < 0.7 * truth.queue_exit, plain
    assert lw(reg.seg_queue) < 2 * lw(truth.seg_queue) and abs(reg.queue_exit - truth.queue_exit) < 0.08, reg
    assert abs(lw(reg.seg_sigma) - 0.3) < 0.05, reg.seg_sigma
    assert reg.regime_p is not None and abs(lw(reg.regime_p) - 0.4) < 0.1 and abs(reg.regime_shift - math.log(0.4)) < 0.1
    init = with_speed_parts(replace(uninformed_params(layout), sigma_ft=30.0), regimes=True)
    found = saem(family, init, batch, config, 5).params
    assert found.regime_p is not None
    assert abs(found.regime_shift - math.log(0.4)) < 0.2, found.regime_shift
    assert abs(lw(found.regime_p) - 0.4) < 0.15, found.regime_p


def test_saem_recovers_time_of_day_offsets() -> None:
    """Trips at three times of day with a slow rush hour: the offsets are
    recovered relative to each other (their level trades off against the
    segments' means, set by the weak priors), and bins with no steps stay at
    the prior's 0."""
    layout = long_layout()
    base = long_params(False)
    offsets = np.zeros(N_TOD)
    offsets[1], offsets[4] = -0.5, 0.2  # 07–09 slow, 15–18 fast (weekdays)
    truth = replace(base, tod_offset=offsets)
    rng = np.random.default_rng(11)
    codes = rng.choice([7 * 3600 + 600, 12 * 3600 + 600, 15 * 3600 + 600], 60)
    trips = []
    for code in codes:
        sched = np.array([rng.integers(0, 30), rng.integers(60, 120), rng.integers(150, 260)])
        path = simulate_path(layout, truth, sched, rng, linger=10, start_tod=int(code))
        steps = np.array([0] + list(np.cumsum(rng.integers(25, 36, 40))))
        steps = steps[steps <= path.n_steps]
        trips.append(ParticleTrip(steps, observe(path, steps, truth, layout.length_ft, rng), sched, np.zeros(3, bool)))
    batch = replace(batch_of(trips), tod=codes)
    init = with_speed_parts(replace(uninformed_params(layout), sigma_ft=30.0), tod=True)
    fit = saem(ParticleFamily(layout, fixed_sigma_ft=30.0), init, batch, SaemConfig(40, 40, 20), 6).params
    assert fit.tod_offset is not None
    assert abs((fit.tod_offset[1] - fit.tod_offset[3]) - (-0.5)) < 0.15, fit.tod_offset
    assert abs((fit.tod_offset[4] - fit.tod_offset[3]) - 0.2) < 0.15, fit.tod_offset
    assert np.allclose(fit.tod_offset[[0, 2, 5, 6, 7, 8, 9, 10, 11]], 0.0, atol=1e-9)  # no steps there: the prior
