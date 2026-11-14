"""The particle model (PGAS-SAEM, `aaata_gtfs.model.particle`), against independent references.

1. The simulator (numpy, the model's definition) against the spec.
2. The filters' model against the simulator: the step in distribution
   (also with tightly packed elements and the crossing cap), departure
   hazards and the red stopping hazard against Monte Carlo draws from the
   spec, and `log_ancestor` against Monte Carlo one-step transitions.
3. The generic filters on the grid model's chain against exact answers: the
   bootstrap likelihood (unbiased), PGAS keeping exact posterior draws exact,
   PGAS chains against forward–backward marginals.
4. PGAS on the particle model: Geweke's joint test, simulation-based
   calibration, traced-back paths and their episode departures.
5. SAEM: parameter recovery on the particle model; the grid chain's SAEM
   reaches the L-BFGS MLE.
6. Forecasts (calibrated at the truth), real-data preparation and the study
   script end to end.

Power checks (re-run 2026-11-12 after the cleanup; see each test): equal
ancestor weights fail the exact-invariance and Geweke tests, and dropping the
`1 / S(x)` hazard factor fails the direct ancestor-weight test (Geweke's test
and SBC don't notice that one: it only matters when several particles are
within one step of the reference).

Run with `JAX_PLATFORMS=cpu`; about half of the time is compiling (~3–5 s per
filter program and batch shape), so tests share shapes where they can.
"""

import math
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from aaata_gtfs.model.chain import NO_HOLD, ReferenceChain, default_params  # noqa: E402
from aaata_gtfs.model.data import TripObservations, make_batch, trim_terminal_waits  # noqa: E402
from aaata_gtfs.model.particle.data import ParticleTrip, batch_of, split_trips, trimmed_like  # noqa: E402
from aaata_gtfs.model.particle.discrete import (  # noqa: E402
    DiscreteFamily, DiscreteModel, DState, discrete_batch, discrete_model,
)
from aaata_gtfs.model.particle.forecast import forecast, forecast_horizons, propagate  # noqa: E402
from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout  # noqa: E402
from aaata_gtfs.model.particle.model import (  # noqa: E402
    MODEL_META, STATIC_FIELDS, ParticleModel, RefAux, State, Walk, crossing_cap,
)
from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params  # noqa: E402
from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig, saem  # noqa: E402
from aaata_gtfs.model.particle.simulate import (  # noqa: E402
    AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, MOVE, NONE, QUEUE, START, episode_departures, observe, sample_initial,
    simulate_path,
)
from aaata_gtfs.model.particle.smc import (  # noqa: E402
    CrossingCapExceeded, make_filter_batch, make_sharded_batch, pytree, run_filter,
)
from aaata_gtfs.model.particle.study import recovery_errors  # noqa: E402
from aaata_gtfs.model.particle.tables import light_pmf  # noqa: E402
from tests.test_model import simulated_trips, tiny_layout  # noqa: E402


def tiny_playout() -> ParticleLayout:
    """900 ft: stops at 0, 250 and 700 ft (the last stop, at 900, isn't an element), a light at 520 ft."""
    return ParticleLayout("tiny", 900.0, (
        ParticleElement("stop", 0.0, "s0", 1), ParticleElement("stop", 250.0, "s1", 2),
        ParticleElement("light", 520.0, "1"), ParticleElement("stop", 700.0, "s2", 3),
    ))


def tiny_params() -> ParticleParams:
    return ParticleParams(
        seg_mu=np.log([20.0, 15.0, 25.0, 18.0, 22.0]), seg_sigma=np.array([0.3, 0.3, 0.4, 0.25, 0.35]),
        seg_queue=np.full(5, 0.04), queue_exit=0.25,
        p_red=np.array([0.5]), red_log_mean=np.log([30.0]), red_tau=0.3,
        # A red's queue reaches back past the stop at 250 ft (270 ft short of the light) 16% of the time.
        red_q_log_mean=np.log([150.0]), red_q_sigma=0.6,
        p_stop=np.array([0.5, 0.6, 0.4]), dwell_mu=np.log([10.0, 12.0, 8.0]), dwell_sigma=np.array([0.5, 0.4, 0.6]),
        p_hold=np.array([0.5, 0.7, 0.3]), sigma_ft=10.0, outlier=0.02,
    )


def tiny_sched(rng: np.random.Generator) -> np.ndarray:
    """First-stop hold 0–20 s; the next two stops scheduled so a bus is early about half the time."""
    return np.array([rng.integers(0, 21), rng.integers(10, 50), rng.integers(40, 110)])


def tiny_trips(n: int, seed: int, cadence: tuple[int, int] = (5, 11), linger: int = 20,
               p: ParticleParams | None = None) -> list[ParticleTrip]:
    layout, p = tiny_playout(), tiny_params() if p is None else p
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, linger=linger)
        steps = np.array([0] + list(np.cumsum(rng.integers(*cadence, 80))))
        steps = steps[steps <= path.n_steps]
        out.append(ParticleTrip(steps, observe(path, steps, p, layout.length_ft, rng), sched, np.zeros(3, dtype=bool),
                                true_dist_ft=path.x.copy()))
    return out


def within(observed: float, expected: float, se: float, z: float = 4.5) -> bool:
    return abs(observed - expected) <= z * se


def key(seed: int) -> Any:
    return jax.random.key(seed, impl="rbg")


def lanes(n: int, x: float, k: int, mode: int, kind: int = NONE, entry: int = -1) -> State:
    """`n` lanes of one trip, all in the same state (`[1, n]`)."""
    return State(jnp.full((1, n), x, dtype=jnp.float64), *(jnp.full((1, n), v, dtype=jnp.int32)
                                                           for v in (k, mode, kind, entry)),
                 still=jnp.ones((1, n), dtype=bool))


def start_lanes(n: int, start_x: float | None, layout: ParticleLayout) -> State:
    """Held at the first stop (as the simulator starts with an early first stop), or moving at `start_x`."""
    if start_x is None:
        return lanes(n, 0.0, 1, AT, START, 0)
    return lanes(n, start_x, layout.element_segment_of(start_x), MOVE)


def two_sample_ok(a: np.ndarray, b: np.ndarray, edges: np.ndarray, z: float = 4.5) -> bool:
    ha, hb = np.histogram(a, edges)[0] / len(a), np.histogram(b, edges)[0] / len(b)
    pooled = (ha * len(a) + hb * len(b)) / (len(a) + len(b))
    se = np.sqrt(pooled * (1 - pooled) * (1 / len(a) + 1 / len(b))) + 1e-3
    return bool((np.abs(ha - hb) < z * se).all())


# ------------------------------------------------------------------ 1. simulator


def test_simulator_matches_spec() -> None:
    layout, p = tiny_playout(), tiny_params()
    rng = np.random.default_rng(1)
    pairs = []
    for _ in range(1500):
        sched = tiny_sched(rng)
        pairs.append((sched, simulate_path(layout, p, sched, rng, linger=0)))

    arrivals = [a for _, path in pairs for a in path.arrivals]
    reds = [a.red for a in arrivals if a.red is not None]
    assert within(np.mean(reds), 0.5, math.sqrt(0.25 / len(reds)))
    for j, e in ((1, 1), (2, 3)):
        at = [a for a in arrivals if a.element == e]
        dw = np.mean([bool(a.dwell) for a in at])
        hd = np.mean([bool(a.hold) for a in at])
        assert within(dw, p.p_stop[j], math.sqrt(p.p_stop[j] * (1 - p.p_stop[j]) / len(at)))
        assert within(hd, p.p_hold[j], math.sqrt(p.p_hold[j] * (1 - p.p_hold[j]) / len(at)))

    # Light waits: log R ~ N(m, τ), W | R ~ U(0, R), N = floor(W), and N's pmf as `light_pmf` says.
    lights = [ep for _, path in pairs for ep in path.episodes if ep.kind == LIGHT]
    log_r = np.log([ep.red_s for ep in lights])
    assert within(log_r.mean(), math.log(30.0), 0.3 / math.sqrt(len(log_r)))
    assert abs(log_r.std() - 0.3) < 0.05
    u = np.array([ep.wait_s / ep.red_s for ep in lights])
    assert (u >= 0).all() and (u <= 1).all() and within(u.mean(), 0.5, math.sqrt(1 / 12 / len(u)))
    whole = np.array([ep.whole_s for ep in lights])
    assert np.array_equal(whole, np.floor([ep.wait_s for ep in lights]))
    assert all(ep.departure == ep.entry + ep.whole_s for ep in lights)
    pmf = light_pmf(np.array([math.log(30.0)]), 0.3, 200)[0]
    mean_n = float((np.arange(201) * pmf).sum())
    assert within(whole.mean(), mean_n, whole.std() / math.sqrt(len(whole)))
    for n in (5, 12, 20):
        assert within((whole <= n).mean(), pmf[:n + 1].sum(), math.sqrt(0.25 / len(whole)))

    # Where it waits for a red: x_i - Q, log Q ~ N(μ_Q, s_Q), clipped at the stop at 250 ft.
    q = np.array([ep.queue_ft for ep in lights])
    assert within(np.log(q).mean(), math.log(150.0), 0.6 / math.sqrt(len(q)))
    assert abs(np.log(q).std() - 0.6) < 0.05
    assert np.allclose([ep.position_ft for ep in lights], np.maximum(520.0 - q, 250.0))
    p_clip = 0.5 * math.erfc((math.log(270.0) - math.log(150.0)) / 0.6 / math.sqrt(2))
    assert within((q >= 270.0).mean(), p_clip, math.sqrt(p_clip * (1 - p_clip) / len(q)))
    red_arrivals = [a for a in arrivals if a.red]
    assert [a.queue_ft for a in red_arrivals] == list(q)
    assert all(a.clipped == (a.queue_ft is not None and a.queue_ft >= 270.0) for a in red_arrivals)
    # No second check: one decision per light per trip; after a red the bus passes the light.
    for _, path in pairs:
        assert sum(a.element == 2 for a in path.arrivals) <= 1
        for ep in path.episodes:
            if ep.kind == LIGHT:
                assert path.x[ep.entry] == ep.position_ft and path.k[ep.entry] == 3
                after = np.flatnonzero(np.arange(len(path.x)) > ep.departure)
                assert path.x[-1] >= 900.0 and (path.x[after] >= 520.0).any()
                assert not any(e.kind == LIGHT and e.entry > ep.entry for e in path.episodes)

    # Dwells, and the hold rule: departure = max(arrival + dwell, scheduled) when holding.
    by_arrival = {(id(path), a.element, a.step): a for _, path in pairs for a in path.arrivals}
    log_dwell: dict[int, list[float]] = {1: [], 2: []}
    n_hold_only = 0
    for sched, path in pairs:
        for ep in path.episodes:
            if ep.kind in (DWELL, DWELL_HOLD, HOLD):
                j = {1: 1, 3: 2}[ep.element]
                a = by_arrival[(id(path), ep.element, ep.entry)]
                assert a.early == (ep.entry < sched[j])
                if ep.kind == DWELL:
                    assert a.dwell and not a.hold and ep.departure == ep.entry + ep.whole_s
                elif ep.kind == DWELL_HOLD:
                    assert a.dwell and a.hold and ep.departure == max(ep.entry + ep.whole_s, sched[j])
                else:
                    assert not a.dwell and a.hold and a.early and ep.departure == sched[j]
                    n_hold_only += 1
                if ep.kind != HOLD:
                    assert ep.whole_s == math.floor(ep.wait_s)
                    log_dwell[j].append(math.log(ep.wait_s))
        # Late passes without a dwell don't wait.
        waited = {(ep.element, ep.entry) for ep in path.episodes}
        for a in path.arrivals:
            if a.dwell is False and not (a.hold and a.early):
                assert (a.element, a.step) not in waited
    assert n_hold_only > 50
    for j, values in log_dwell.items():
        v = np.array(values)
        assert within(v.mean(), p.dwell_mu[j], p.dwell_sigma[j] / math.sqrt(len(v)))
        assert abs(v.std() - p.dwell_sigma[j]) < 0.06

    # Queue entry and exit rates, from the per-second modes.
    entries = decisions = exits = queued = 0
    for _, path in pairs:
        m = path.mode
        free = (m[:-1] == 0) | ((m[:-1] == AT) & ~((m[1:] == AT) & (path.entry[1:] == path.entry[:-1])))
        decisions += int(free.sum())
        entries += int((free & (m[1:] == QUEUE)).sum())
        q = m[:-1] == QUEUE
        queued += int(q.sum())
        exits += int((q & (m[1:] != QUEUE)).sum())
    assert within(entries / decisions, 0.04, math.sqrt(0.04 * 0.96 / decisions))
    assert within(exits / queued, 0.25, math.sqrt(0.25 * 0.75 / queued))

    # Log-normal steps per segment.
    log_steps = np.concatenate([path.log_steps for _, path in pairs])
    segs = np.concatenate([path.step_segments for _, path in pairs])
    for s in (1, 2, 3, 4):
        v = log_steps[segs == s]
        assert within(v.mean(), p.seg_mu[s], p.seg_sigma[s] / math.sqrt(len(v)))
        assert abs(v.std() / p.seg_sigma[s] - 1) < 0.1


# ------------------------------------------------------------------ 2. the filters' model against the simulator


def compare_with_simulator(layout: ParticleLayout, p: ParticleParams, sched: np.ndarray, start_x: float | None,
                           checks: tuple[int, ...], edges: np.ndarray, model: ParticleModel | None = None) -> None:
    """The filters' step (waits integrated out, departure hazards, the lazy
    stopping hazard for a red's queue position) gives the exact simulator's
    distribution of the state at the `checks` steps: positions overall and of
    red waits, modes, episode kinds and red served."""
    n_sim, n = 3000, 4000
    rng = np.random.default_rng(2)
    start = None if start_x is None else (start_x, None)
    t_max = max(checks)
    sims = [simulate_path(layout, p, sched, rng, max_steps=t_max, linger=10**6, start=start) for _ in range(n_sim)]
    model = ParticleModel.build(layout, p) if model is None else model
    states, cut = propagate(model, start_lanes(n, start_x, layout), jnp.zeros(1, jnp.int32),
                            model.sched_elements(jnp.asarray(sched[None])), key(1), t_max)
    assert int(cut) == 0
    lights = layout.positions()[layout.is_light()]
    for t in checks:
        x, k, mode, kind = (np.asarray(getattr(states, f)[t - 1, 0]) for f in ("x", "k", "mode", "kind"))
        sx = np.array([path.x[t] for path in sims])
        sk = np.array([path.k[t] for path in sims])
        smode = np.array([path.mode[t] for path in sims])
        skind = np.array([path.kind[t] for path in sims])
        red, sred = (mode == AT) & (kind == LIGHT), (smode == AT) & (skind == LIGHT)
        assert two_sample_ok(x, sx, edges), t
        if sred.sum() > 50:
            assert two_sample_ok(x[red], sx[sred], edges), t

        def served(xx: np.ndarray, kk: np.ndarray) -> np.ndarray:
            prev = np.concatenate([[False], layout.is_light()])[kk]
            return prev & (xx < np.concatenate([[0.0], layout.positions()])[kk])

        pairs = [(served(x, k).mean(), served(sx, sk).mean())] if len(lights) else []
        pairs += [((mode == c).mean(), (smode == c).mean()) for c in (AT, QUEUE, DONE)]
        pairs += [(((mode == AT) & (kind == c)).mean(), ((smode == AT) & (skind == c)).mean())
                  for c in (LIGHT, DWELL, DWELL_HOLD, HOLD)]
        for a, b in pairs:
            assert within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * (1 / n + 1 / n_sim))), (t, a, b)


TINY_EDGES = np.array([0, 1, 200, 250, 251, 300, 330, 360, 400, 440, 480, 519, 520, 521, 650, 700, 701, 899, 900, 901])


@pytest.mark.parametrize("start_x", [None, 330.0])
def test_step_matches_simulator(start_x: float | None) -> None:
    """From a hold at the first stop, and from part-way along the light's
    approach (the hazard conditions on not having stopped yet, as the
    simulator does)."""
    compare_with_simulator(tiny_playout(), tiny_params(), np.array([10, 30, 75]), start_x, (8, 25, 45, 70), TINY_EDGES)


def test_departure_probabilities() -> None:
    """`_log_departure` (the propagation hazard, and the ancestor weight of a
    particle still waiting with the reference) against Monte Carlo episodes
    drawn from the spec: P(d = D | d >= t) and P(d >= D | d >= t), for every
    episode kind."""
    p = tiny_params()
    model = ParticleModel.build(tiny_playout(), p)
    rng = np.random.default_rng(8)
    n = 400_000
    r = np.exp(math.log(30.0) + 0.3 * rng.standard_normal(n))
    light_n = np.floor(rng.uniform(0, r))
    dwell_n = np.floor(np.exp(p.dwell_mu[1] + p.dwell_sigma[1] * rng.standard_normal(n)))
    entry, sched = 3, 20
    cases = [  # kind, element, departure steps, scheduled departure
        (LIGHT, 2, entry + light_n, -1),
        (DWELL, 1, entry + dwell_n, sched),
        (DWELL_HOLD, 1, np.maximum(entry + dwell_n, sched), sched),
        (HOLD, 1, np.full(n, sched), sched),
    ]
    rows = []
    for kind, el, dep, sch in cases:
        for t_cur in (3, 8, 19, 20, 26):
            alive = dep >= t_cur
            if alive.mean() < 0.01:
                continue
            for d in sorted({t_cur, t_cur + 1, sched, t_cur + 7, 40}):
                if d < t_cur:
                    continue
                for censored in (False, True):
                    hit = (dep[alive] >= d) if censored else (dep[alive] == d)
                    rows.append((kind, el, sch, t_cur, d, censored, hit.mean(), alive.sum()))
    a = np.array(rows, dtype=float)
    i32 = lambda c: jnp.asarray(a[:, c], dtype=jnp.int32)  # noqa: E731
    got = np.exp(np.asarray(model._log_departure(i32(0), jnp.full(len(a), entry, jnp.int32), i32(1), i32(2), i32(3),
                                                 i32(4), jnp.asarray(a[:, 5] > 0))))
    for g, row in zip(got, rows):
        expected, m = row[6], row[7]
        assert within(g, expected, math.sqrt(max(expected * (1 - expected), 1e-4) / m)), (row, g)


def test_light_stopping_hazard() -> None:
    """The lazy stopping hazard, as a crossing pass applies it (`_cross`,
    `_light_point`) and as ancestor weights divide it out
    (`_log_approach_survival`), against explicit draws of red and Q: from the
    start of the approach (the clipped queue's atom included) and from
    part-way along it, the probability of stopping within a step's reach and
    where."""
    layout, p = tiny_playout(), tiny_params()
    model = ParticleModel.build(layout, p)
    rng = np.random.default_rng(9)
    n = 400_000
    red = rng.random(n) < 0.5
    s_ft = np.maximum(520.0 - np.exp(math.log(150.0) + 0.6 * rng.standard_normal(n)), 250.0)
    trip = model.sched_elements(jnp.asarray([[10, 30, 75]]))
    cross = jax.jit(jax.vmap(lambda w, tg, u1, u2: model._cross(w, tg, jnp.int32(5), jnp.int32(0), trip, u1, u2,
                                                                first=True, place=True)[0]))
    for x0, pre in ((250.0, True), (330.0, False), (470.0, False)):
        alive = np.ones(n, dtype=bool) if pre else ~(red & (s_ft <= x0))
        if not pre:
            got = math.exp(float(model._log_approach_survival(jnp.float64(x0), jnp.int32(2))))
            assert within(got, alive.mean(), math.sqrt(0.25 / n)), (x0, got, alive.mean())
        for hi in (x0, x0 + 40.0, 500.0, 520.0):
            if hi < x0:
                continue
            hit = red & (s_ft <= hi) & (pre | (s_ft > x0))
            expected = hit[alive].mean()
            w = Walk(jnp.full(n, 2, jnp.int32), jnp.full(n, x0), jnp.ones(n, bool), jnp.zeros(n, bool),
                     jnp.full(n, x0), jnp.full(n, 2, jnp.int32), jnp.full(n, NONE, jnp.int32))
            u = rng.random((2, n))
            out = cross(w, jnp.full(n, hi), jnp.asarray(u[0]), jnp.asarray(u[1]))
            stop = np.asarray(out.stopped & (out.kind_stop == LIGHT))
            where = np.asarray(out.x_stop)[stop]
            frac = stop.mean()
            assert within(frac, expected, math.sqrt(max(expected * (1 - expected), 1e-4) / alive.sum())), \
                (x0, hi, frac, expected)
            if expected > 0.02:
                w_mc = s_ft[alive & hit]
                assert (where >= x0).all() and (where <= hi).all()
                for q in (250.0, 251.0, 300.0, 360.0, 420.0, 480.0, 510.0):
                    a, b = (where <= q).mean(), (w_mc <= q).mean()
                    assert within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * (1 / len(where) + 1 / len(w_mc)))), \
                        (x0, hi, q, a, b)


@pytree(*MODEL_META)
@dataclass(frozen=True)
class EqualWeightsParticle(ParticleModel):
    """Deliberately broken (power checks): every ancestor weight equal."""

    def log_ancestor(self, s: State, ref_next: State, t: Any, trip: Any, aux_next: Any) -> Any:
        return jnp.zeros(s.x.shape)


@pytree(*MODEL_META)
@dataclass(frozen=True)
class NoSurvivalParticle(ParticleModel):
    """Deliberately broken (power check): ancestor weights without the `1 / S(x)` factor of a
    particle part-way along a light's approach (`_log_approach_survival` is used nowhere else)."""

    def _log_approach_survival(self, x: Any, k: Any) -> Any:
        return jnp.zeros_like(x)


@pytree("n_stops")
@dataclass(frozen=True)
class EqualWeightsDiscrete(DiscreteModel):
    def log_ancestor(self, s: DState, ref_next: DState, t: Any, trip: Any, aux_next: Any) -> Any:
        return jnp.zeros(s.idx.shape)


def broken(model: Any, cls: type) -> Any:
    return cls(**{f.name: getattr(model, f.name) for f in fields(model)})


def ancestor_weight_failures(model: ParticleModel) -> list[str]:
    """`log_ancestor` is `log p(x_ref_{t+1} | x^i_t)` up to a factor common to
    the compatible particles: check its ratios between particles against
    Monte Carlo one-step transitions of `step` (itself checked against the
    simulator), for references moving on a light's approach, stopping for a
    red at a point short of it or at the clipped queue's atom, still waiting
    for a red, red served, and past the light. Particles start at the
    approach's start, part-way along it (where the hazard has to be divided
    out: `1 / S(x)`), queued, departing a dwell, before the stop, and red
    served. Returns the failed checks."""
    t = 50
    trip = model.sched_elements(jnp.asarray([[10, 30, 75]]))
    #            x      k  mode   kind  entry
    particles = [(250.0, 2, MOVE, -1, -1),  # 0 at the approach's start (just left the stop)
                 (270.0, 2, MOVE, -1, -1),  # 1 part-way along
                 (290.0, 2, MOVE, -1, -1),  # 2
                 (280.0, 2, QUEUE, -1, -1),  # 3 queued on it
                 (250.0, 2, AT, DWELL, t - 6),  # 4 dwelling at the stop (departs with its hazard)
                 (235.0, 1, MOVE, -1, -1),  # 5 before the stop
                 (500.0, 2, MOVE, -1, -1),  # 6 close to the light, not stopped (S(x) small)
                 (480.0, 3, MOVE, -1, -1),  # 7 red served
                 (420.0, 3, AT, LIGHT, t - 3),  # 8 waiting for the red at 420
                 (400.0, 3, AT, LIGHT, t - 3)]  # 9 ... at 400
    refs = [((285.0, 2, MOVE, -1, -1), 2.0),  # moved along the approach
            ((300.0, 3, AT, LIGHT, t + 1), 2.0),  # stopped for the red at 300
            ((250.0, 3, AT, LIGHT, t + 1), 0.0),  # at the atom: the queue reached back to the stop
            ((540.0, 3, MOVE, -1, -1), 3.0),  # past the light
            ((510.0, 3, MOVE, -1, -1), 3.0),  # red served, still short of it
            ((420.0, 3, AT, LIGHT, t - 3), 0.0)]  # still waiting at 420
    n = 400_000
    nxt = [propagate(model, lanes(n, *pt), jnp.full(1, t, jnp.int32), trip, key(13 + i), 1)[0]
           for i, pt in enumerate(particles)]
    nxt = [tuple(np.asarray(getattr(s, f)[0, 0]) for f in ("x", "k", "mode", "kind", "entry")) for s in nxt]
    m = len(particles)
    ps = State(*(jnp.asarray([[v[i] for v in particles]], dtype=jnp.float64 if i == 0 else jnp.int32)
                 for i in range(5)), still=jnp.ones((1, len(particles)), dtype=bool))
    log_ancestor = jax.jit(lambda mdl, *a: mdl.log_ancestor(*a))
    fails = []
    for (rx, rk, rmode, rkind, rentry), half in refs:
        # Monte Carlo probability (or density, over the bin) of the reference's state.
        counts = []
        for x, k, mode, kind, entry in nxt:
            hit = (k == rk) & (mode == rmode) & (kind == rkind) & (entry == rentry) & (np.abs(x - rx) <= half)
            counts.append(int(hit.sum()))
        grid = np.linspace(rx - half, rx + half, 21) if half else np.array([rx])
        g = len(grid)
        ref = State(jnp.asarray(grid), *(jnp.full(g, v, jnp.int32) for v in (rk, rmode, rkind, rentry)),
                    still=jnp.ones(g, dtype=bool))
        dep = jnp.full(g, t + 10 if rentry < t + 1 else -1, jnp.int32)
        la_grid = np.asarray(log_ancestor(model, State(*(jnp.broadcast_to(f, (g, m)) for f in
                                                         (ps.x, ps.k, ps.mode, ps.kind, ps.entry)),
                                                       still=None if ps.still is None else
                                                       jnp.broadcast_to(ps.still, (g, m))),
                                          ref, jnp.int32(t), jnp.broadcast_to(trip, (g, trip.shape[1])),
                                          RefAux(dep, jnp.zeros(g, bool), jnp.zeros(g), jnp.zeros(g, jnp.int32))))
        la = np.logaddexp.reduce(la_grid, 0) - math.log(g)
        ok = [i for i, c in enumerate(counts) if c >= 400]
        if len(ok) < (1 if rentry < t else 2):
            return [f"ref {rx}: too few particles reach it ({counts})"]
        for i, c in enumerate(counts):
            if c == 0 and np.isfinite(la[i]) and la[i] - la[ok[0]] >= math.log(30 / counts[ok[0]]):
                fails.append(f"ref {rx}: particle {i} unseen but weighted")  # possible but unseen: must be rare
            if not np.isfinite(la[i]) and c:
                fails.append(f"ref {rx}: particle {i} seen but weight 0")
        base = ok[0]
        for i in ok[1:]:
            mc = math.log(counts[i] / counts[base])
            se = math.sqrt(1 / counts[i] + 1 / counts[base])
            if abs((la[i] - la[base]) - mc) >= 4.5 * se + 0.01:
                fails.append(f"ref {rx}: particle {i} vs {base}: {la[i] - la[base]:.3f} vs {mc:.3f}")
    return fails


def test_ancestor_weights_match_step() -> None:
    layout = tiny_playout()
    p = replace(tiny_params(), seg_mu=np.log([20.0, 30.0, 30.0, 18.0, 22.0]),
                seg_sigma=np.array([0.3, 0.5, 0.5, 0.25, 0.35]))
    model = ParticleModel.build(layout, p)
    assert ancestor_weight_failures(model) == []
    # Power: dropping the hazard factor 1 / S(x), or making every weight equal, must be caught.
    assert ancestor_weight_failures(broken(model, NoSurvivalParticle)) != []
    assert ancestor_weight_failures(broken(model, EqualWeightsParticle)) != []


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
    """Closely packed elements: the step still matches the simulator with
    `crossing_cap` passes, and with too few passes an overflow is flagged and
    raised, never cut short silently."""
    layout, p = packed_layout()
    assert crossing_cap(layout.positions(), 300.0) == 7  # six elements within 300 ft of 300, plus the approach
    sched = np.array([0, 20, 20, 25, 25, 30, 60])
    edges = np.array([0, 150, 299, 300, 305, 310, 315, 320, 325, 330, 335, 340, 345, 352, 353, 400, 700, 701, 899, 901])
    compare_with_simulator(layout, p, sched, 280.0, (3, 6, 12, 25), edges)
    capped = ParticleModel.build(layout, p, n_cross=2)
    _, cut = propagate(capped, start_lanes(2000, 280.0, layout), jnp.zeros(1, jnp.int32),
                       capped.sched_elements(jnp.asarray(sched[None])), key(3), 6)
    assert int(cut) > 0
    trip = ParticleTrip(np.array([0, 5, 10, 20]), np.array([280.0, 340.0, 400.0, 700.0]), sched,
                        np.zeros(len(sched), dtype=bool))
    fb = make_filter_batch(batch_of([trip] * 20))
    with pytest.raises(CrossingCapExceeded):
        run_filter(capped, fb, 200, key(4))
    assert run_filter(capped, fb, 200, key(4), check_overflow=False).overflow > 0


# ------------------------------------------------------------------ 3. the filters on the grid chain, exactly


def forward_backward(chain: ReferenceChain, steps: np.ndarray, ys: np.ndarray, sched: np.ndarray
                     ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Dense forward variables, backward variables and transition matrices for steps 0 … last."""
    n_steps = int(steps[-1])
    obs = {int(s): chain.obs_likelihood(float(y)) for s, y in zip(steps, ys)}
    mats = [np.eye(len(chain.states))] + [chain.transition_matrix(n, sched) for n in range(1, n_steps + 1)]
    alpha = [chain.initial(sched) * obs[0]]
    alpha[0] /= alpha[0].sum()
    for n in range(1, n_steps + 1):
        a = alpha[-1] @ mats[n] * obs.get(n, 1.0)
        alpha.append(a / a.sum())
    beta = [np.ones(len(chain.states))]
    for n in range(n_steps, 0, -1):
        b = mats[n] @ (obs.get(n, 1.0) * beta[0])
        beta.insert(0, b / b.sum())
    return alpha, beta, mats


def backward_sample(chain: ReferenceChain, alpha: list[np.ndarray], mats: list[np.ndarray], n: int,
                    rng: np.random.Generator) -> np.ndarray:
    """`[T + 1, n]` exact posterior paths (forward filtering, backward sampling)."""
    out = np.zeros((len(alpha), n), dtype=int)
    out[-1] = rng.choice(len(alpha[-1]), n, p=alpha[-1])
    for t in range(len(alpha) - 1, 0, -1):
        w = alpha[t - 1][:, None] * mats[t][:, out[t]]  # [states, n]
        cum = np.cumsum(w / w.sum(0), 0)
        out[t - 1] = (cum < rng.random(n)[None]).sum(0)
    return out


def test_discrete_batch_matches_make_batch() -> None:
    """The filters' batch of grid-model trips carries the same observations as `make_batch`."""
    trips = simulated_trips(tiny_layout(), 7, 2, seed=1)
    a, b = make_batch(trips), discrete_batch(trips)
    assert np.array_equal(a.mask, b.mask) and np.allclose(a.y, b.y) and np.array_equal(a.sched_steps, b.sched)


def test_bootstrap_likelihood_unbiased_on_discrete_chain() -> None:
    """Against the exact forward algorithm."""
    layout = tiny_layout()
    chain = ReferenceChain(layout, default_params(layout, n_phases=3, seed=7))
    trips = simulated_trips(layout, 7, 3, seed=3)
    exact = np.array([chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips])
    repeats = 40
    batch = discrete_batch([t for t in trips for _ in range(repeats)])
    ll = run_filter(discrete_model(chain, batch), make_filter_batch(batch), 100, key(0)).log_lik
    ratio = np.exp(ll.reshape(len(trips), repeats) - exact[:, None])  # unbiased for 1
    se = ratio.std(1) / math.sqrt(repeats)
    assert (np.abs(ratio.mean(1) - 1) < 4.5 * se + 1e-3).all(), (ratio.mean(1), se)


@pytest.fixture(scope="module")
def discrete_case() -> dict[str, Any]:
    layout = tiny_layout()
    chain = ReferenceChain(layout, default_params(layout, n_phases=3, seed=7))
    trip = simulated_trips(layout, 7, 1, seed=21)[0]
    alpha, beta, mats = forward_backward(chain, trip.steps, trip.dist_ft, trip.sched_steps)
    return {"layout": layout, "chain": chain, "trip": trip, "alpha": alpha, "beta": beta, "mats": mats}


def invariance_failures(case: dict[str, Any], equal_weights: bool) -> list[str]:
    """Started from exact posterior draws (2,000 independent chains), PGAS
    sweeps with N = 3 (so ancestor sampling does most of the work) must keep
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
        model = broken(model, EqualWeightsDiscrete)
    fb = make_filter_batch(batch)
    path = DState(jnp.asarray(backward_sample(chain, alpha, mats, chains, rng), dtype=jnp.int32))
    for sweep in range(3):
        path = run_filter(model, fb, 3, key(10 + sweep), reference=path, keep_path=True).path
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


def test_pgas_keeps_the_exact_posterior(discrete_case: dict[str, Any]) -> None:
    assert invariance_failures(discrete_case, False) == []
    # Power: equal ancestor weights must be caught.
    assert invariance_failures(discrete_case, True) != []


def test_pgas_matches_forward_backward(discrete_case: dict[str, Any]) -> None:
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
    model, fb = discrete_model(chain, batch), make_filter_batch(batch)
    path = run_filter(model, fb, 10, key(20), keep_path=True).path
    waited = np.zeros((n_iter - burn, chains))
    at_cell = np.zeros((n_iter - burn, chains), dtype=int)
    for it in range(n_iter):
        path = run_filter(model, fb, 10, key(21 + it), reference=path, keep_path=True).path
        if it >= burn:
            idx = np.asarray(path.idx)
            waited[it - burn] = light_states[idx].any(0)
            at_cell[it - burn] = cells[idx[mid]]
    per_chain = waited.mean(0)
    assert within(per_chain.mean(), p_light, per_chain.std() / math.sqrt(chains) + 1e-3), (per_chain.mean(), p_light)
    for c in np.flatnonzero(cell_mid > 0.05):
        f = (at_cell == c).mean(0)
        assert within(f.mean(), cell_mid[c], f.std() / math.sqrt(chains) + 1e-3), (c, f.mean(), cell_mid[c])


# ------------------------------------------------------------------ 4. PGAS on the particle model


def summaries(x: np.ndarray, k: np.ndarray, mode: np.ndarray, kind: np.ndarray, entry: np.ndarray,
              sched: np.ndarray, last: int) -> np.ndarray:
    """Total red wait (s), number of dwells, the position at the middle step,
    and whether the bus held for the schedule, over steps 0 … last."""
    x, k, mode, kind, entry = (a[: last + 1] for a in (x, k, mode, kind, entry))
    dep = episode_departures(mode, k, entry)
    starts = (mode == AT) & (entry == np.arange(last + 1))
    stop_j = {1: 1, 3: 2}
    held = any(kind[t] == HOLD or (kind[t] == DWELL_HOLD and dep[t] == sched[stop_j[int(k[t]) - 1]])
               for t in np.flatnonzero(starts))
    return np.array([
        float(((mode == AT) & (kind == LIGHT)).sum()),
        float((starts & ((kind == DWELL) | (kind == DWELL_HOLD))).sum()),
        float(x[last // 2]),
        float(held),
    ])


GEWEKE_SCHED = np.array([12, 35, 80])
GEWEKE_STEPS = np.arange(0, 151, 25)  # the feed's cadence, where ancestor sampling matters most


def geweke_summary(x: np.ndarray, k: np.ndarray, mode: np.ndarray, kind: np.ndarray, entry: np.ndarray) -> np.ndarray:
    """Marginals, and how a path's pieces join up: per-second marginals barely
    notice a wrong ancestor weight; a path's dynamics do."""
    n_steps = int(GEWEKE_STEPS[-1])
    dep = episode_departures(mode, k, entry)
    waits = (dep - entry)[(mode == AT) & (kind != START)]
    dynamics = [float(np.diff(x).max()), float(waits.max()) if len(waits) else 0.0, float((mode == QUEUE).sum())]
    dynamics += [float(((mode == AT) & (kind == c)).sum()) for c in (DWELL, DWELL_HOLD, HOLD)]
    # Where it waited for the red, and how it got through the light's approach.
    red = (mode == AT) & (kind == LIGHT)
    reached = np.flatnonzero(x >= 520.0)
    approach = np.flatnonzero(x > 250.0)
    dynamics += [float((520.0 - x[red]).max()) if red.any() else 0.0,
                 float(reached[0]) if len(reached) else float(n_steps + 1),
                 float(reached[0] - approach[0]) if len(reached) and len(approach) else float(n_steps + 1)]
    return np.concatenate([summaries(x, k, mode, kind, entry, GEWEKE_SCHED, n_steps), dynamics])


def observe_x(x: np.ndarray, p: ParticleParams, length_ft: float, rng: np.random.Generator) -> np.ndarray:
    outlier = rng.random(len(x)) < p.outlier
    return np.where(outlier, rng.uniform(0, length_ft, len(x)), x + p.sigma_ft * rng.standard_normal(len(x)))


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
    """Geweke's (2004) joint test: alternately redraw the pings given the path
    and one PGAS sweep (N = 4) given the pings, from prior draws; the prior
    joint is invariant, so the paths' summaries must stay at their prior
    distribution. Returns the summaries that drift."""
    layout, p, reference, start = case["layout"], case["p"], case["reference"], case["start"]
    chains = start.shape[-1]
    rng = np.random.default_rng(33)
    model = ParticleModel.build(layout, p)
    if equal_weights:
        model = broken(model, EqualWeightsParticle)
    path = State(*(jnp.asarray(start[i], dtype=jnp.float64 if i == 0 else jnp.int32) for i in range(5)))
    for sweep in range(12):
        x = np.asarray(path.x)
        ys = [observe_x(x[GEWEKE_STEPS, b], p, layout.length_ft, rng) for b in range(chains)]
        fb = make_filter_batch(batch_of([ParticleTrip(GEWEKE_STEPS, y, GEWEKE_SCHED, np.zeros(3, dtype=bool))
                                         for y in ys]))
        path = run_filter(model, fb, 4, key(40 + sweep), reference=path, keep_path=True).path
    arr = [np.asarray(getattr(path, f.name)) for f in fields(State)[:5]]
    got = np.array([geweke_summary(*(a[:, b] for a in arr)) for b in range(chains)])
    fails = []
    for q in range(reference.shape[1]):
        se = math.sqrt(reference[:, q].var() / len(reference) + got[:, q].var() / chains)
        if not within(got[:, q].mean(), reference[:, q].mean(), se):
            fails.append(q)
    return fails


def test_pgas_geweke(geweke_case: dict[str, Any]) -> None:
    assert geweke_failures(geweke_case, False) == []
    # Power: equal ancestor weights must be caught.
    assert geweke_failures(geweke_case, True) != []


def test_pgas_is_calibrated() -> None:
    """Simulation-based calibration: with θ fixed, the truth's rank among
    PGAS draws is uniform for path summaries (loose: a chi-square on 5 bins)."""
    layout, p = tiny_playout(), tiny_params()
    rng = np.random.default_rng(11)
    n_rep = 150
    trips, truths = [], []
    for _ in range(n_rep):
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, linger=15, start=sample_initial(layout, sched, rng))
        steps = np.array([0] + list(np.cumsum(rng.integers(8, 16, 40))))
        steps = steps[steps <= path.n_steps]
        trips.append(ParticleTrip(steps, observe(path, steps, p, layout.length_ft, rng), sched,
                                  np.zeros(3, dtype=bool)))
        truths.append(summaries(path.x, path.k, path.mode, path.kind, path.entry, sched, int(steps[-1])))
    fb = make_filter_batch(batch_of(trips))
    model = ParticleModel.build(layout, p)
    path = run_filter(model, fb, 30, key(12), keep_path=True).path
    draws = []
    for it in range(48):
        path = run_filter(model, fb, 30, key(100 + it), reference=path, keep_path=True).path
        if it >= 12 and it % 4 == 3:
            x, k, mode, kind, entry = (np.asarray(getattr(path, f.name)) for f in fields(State)[:5])
            draws.append([summaries(x[:, b], k[:, b], mode[:, b], kind[:, b], entry[:, b], trips[b].sched_steps,
                                    int(trips[b].steps[-1])) for b in range(n_rep)])
    d = np.array(draws)  # [L, n_rep, 4]
    truth = np.array(truths)
    n_draws = d.shape[0]
    for q in range(truth.shape[1]):
        below = (d[:, :, q] < truth[None, :, q]).sum(0)
        ties = (d[:, :, q] == truth[None, :, q]).sum(0)
        rank = below + np.array([rng.integers(0, t + 1) for t in ties])  # 0 … n_draws, ties broken at random
        counts = np.bincount(rank * 5 // (n_draws + 1), minlength=5)
        expected = n_rep / 5
        chi2 = ((counts - expected) ** 2 / expected).sum()
        assert chi2 < 18.5, (q, counts)  # p ≈ 0.001 with 4 degrees of freedom


def test_paths_and_reference_departures() -> None:
    """Traced-back paths are paths (a bus never goes back; this caught step
    0's ancestors applied twice), with and without a reference and split over
    devices or not; the reference's episode departures match
    `simulate.episode_departures`."""
    layout, p = tiny_playout(), tiny_params()
    batch = batch_of(tiny_trips(40, seed=21))  # the SAEM test's (it reuses the compiled filters)
    model = ParticleModel.build(layout, p)
    fb = make_filter_batch(batch)
    path = run_filter(model, fb, 30, key(51), keep_path=True).path
    for ref in (None, path):
        new = run_filter(model, fb, 30, key(52), reference=ref, keep_path=True).path
        assert (np.diff(np.asarray(new.x), axis=0) >= 0).all() and (np.diff(np.asarray(new.k), axis=0) >= 0).all()
    if len(jax.devices()) > 1:
        sharded = run_filter(model, make_sharded_batch(batch, 2), 30, key(53), reference=path, keep_path=True).path
        assert np.asarray(sharded.x).shape == np.asarray(path.x).shape
        assert (np.diff(np.asarray(sharded.x), axis=0) >= 0).all()
    aux = model.reference_aux(path, fb.last)
    mode, k, entry = (np.asarray(getattr(path, f)) for f in ("mode", "k", "entry"))
    for b in range(batch.size):
        dep = episode_departures(mode[:, b], k[:, b], entry[:, b])
        assert np.array_equal(np.asarray(aux.departure)[:, b], dep)
        assert np.array_equal(np.asarray(aux.censored)[:, b], (mode[:, b] == AT) & (dep >= batch.last[b]))
    assert (mode == AT).any()


def test_bootstrap_likelihood_does_not_depend_on_particles() -> None:
    """The bootstrap estimate is unbiased on the likelihood scale whatever N:
    per trip, the mean over repeats with 32 particles agrees with 1,024."""
    layout, p = tiny_playout(), tiny_params()
    trips = tiny_trips(5, seed=40)
    model = ParticleModel.build(layout, p)
    repeats = 40
    fb = make_filter_batch(batch_of([t for t in trips for _ in range(repeats)]))
    small = run_filter(model, fb, 32, key(7)).log_lik.reshape(len(trips), repeats)
    large = run_filter(model, fb, 1024, key(8)).log_lik.reshape(len(trips), repeats)
    c = large.mean(1, keepdims=True)
    ls, ll = np.exp(small - c), np.exp(large - c)
    se = np.sqrt(ls.var(1) / repeats + ll.var(1) / repeats)
    assert (np.abs(ls.mean(1) - ll.mean(1)) < 4.5 * se + 1e-3).all(), (ls.mean(1), ll.mean(1), se)
    assert large.std(1).max() < 0.5  # and with many particles, a usable estimate


# ------------------------------------------------------------------ 5. SAEM


def test_saem_recovers_parameters() -> None:
    layout, p = tiny_playout(), tiny_params()
    trips = tiny_trips(40, seed=21)
    batch = batch_of(trips)
    res = saem(ParticleFamily(layout), uninformed_params(layout), batch, SaemConfig(30, 40, 20), 22)
    fitted = res.params
    err = recovery_errors(fitted, p, layout)
    # The speed while moving trades off against queueing (pings every 5–10 s
    # barely tell them apart); the effective speed is what's identified.
    assert abs(fitted.sigma_ft - p.sigma_ft) < 3
    assert err["effective_speed_mph"].rmse < 1.5
    assert err["dwell_s"].rmse < 5.0
    assert err["red_wait_s"].rmse < 8.0
    assert err["p_hold"].rmse < 0.25
    assert abs(fitted.red_q_log_mean[0] - p.red_q_log_mean[0]) < 0.35, fitted.median_red_q_ft()
    assert 0.3 < fitted.red_q_sigma < 1.0
    assert len(res.trace) == 40 and all(0 <= i.changed <= 1 and i.filter_seconds <= i.seconds for i in res.info)
    assert isinstance(res.path, State) and res.path.x.shape == (batch.n_steps + 1, batch.size)


def test_saem_on_discrete_chain_reaches_mle() -> None:
    """SAEM with the grid chain's complete-data M-step reaches the
    likelihood of the L-BFGS MLE on the tiny grid problem."""
    pytest.importorskip("torch")
    from aaata_gtfs.model.fit import fit_lbfgs, mean_log_likelihood
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    trips = simulated_trips(layout, 11, 25, seed=12)
    model = ForwardModel(layout)
    # Uninformed, as the grid study starts: uniform advances and phases, probabilities 1/2, 50 ft noise.
    start = replace(Parameters(layout, n_phases=3).to_params(), sigma_ft=50.0)
    mle = Parameters(layout, n_phases=3).set_from(start)
    fit_lbfgs(model, mle, trips, max_iter=80)
    ll_mle = mean_log_likelihood(model, mle, trips)
    # One pseudo-count per probability: with almost none, a probability that
    # reaches 0 or 1 is absorbing for EM (no path then has the other outcome).
    res = saem(DiscreteFamily(layout, weight=1.0), start, discrete_batch(trips), SaemConfig(20, 60, 30), 1)
    ll_saem = mean_log_likelihood(model, Parameters(layout, n_phases=3).set_from(res.params), trips)
    ll_start = mean_log_likelihood(model, Parameters(layout, n_phases=3).set_from(start), trips)
    assert ll_start < ll_mle - 0.05
    assert ll_saem > ll_mle - 0.015, (ll_start, ll_saem, ll_mle)
    advance = np.arange(layout.max_advance + 1)
    fitted_mle = mle.to_params()
    for seg in (1, 3):
        assert abs(res.params.move_probs[seg] @ advance - fitted_mle.move_probs[seg] @ advance) < 0.1
    assert abs(res.params.sigma_ft - fitted_mle.sigma_ft) < 1.5


# ------------------------------------------------------------------ 6. forecasts, real data, the script


def test_forecasts_are_calibrated_at_the_truth() -> None:
    """At the true θ the forecast distribution of the true position is
    calibrated: its randomised PIT (ties split at random: a waiting bus ties
    with the particles there) is uniform at every horizon, including 0 (the
    filtering distribution). Forecasts at per-origin steps ahead (`ahead`,
    as real trips' ping targets need) agree with fixed horizons."""
    layout, p = tiny_playout(), tiny_params()
    trips = tiny_trips(30, seed=60, cadence=(8, 16))
    fb = make_filter_batch(batch_of(trips))
    model = ParticleModel.build(layout, p)
    horizons = [0, 10, 30, 60]
    fc = forecast_horizons(model, fb, horizons, 300, 200, key(61), chunk=128)
    rng = np.random.default_rng(62)
    for k, h in enumerate(horizons):
        steps = fc.origin_step + h
        ok = np.array([s < len(trips[b].true_dist_ft) for b, s in zip(fc.trip, steps)])
        truth = np.array([trips[b].true_dist_ft[s] for b, s in zip(fc.trip[ok], steps[ok])])
        smp = fc.samples[ok, k]
        pit = ((smp < truth[:, None]).sum(1) + rng.random(len(truth)) * ((smp == truth[:, None]).sum(1) + 1)) \
            / (smp.shape[1] + 1)
        counts = np.bincount(np.minimum((pit * 5).astype(int), 4), minlength=5)
        expected = len(pit) / 5
        # Origins of one trip are correlated, so loosely (p ≈ 1e-4 with 4 degrees of freedom if independent).
        assert ((counts - expected) ** 2 / expected).sum() < 25, (h, counts)
    # Ragged steps ahead: each origin's own (-1: not wanted), duplicates allowed.
    r = len(fc.trip)
    ahead = np.stack([np.full(r, 10), np.where(np.arange(r) % 2, 30, -1), np.full(r, 10)], 1)
    smp = forecast(model, fb, ahead, 300, 200, key(63), chunk=128)
    assert np.isnan(smp[::2, 1]).all() and np.isfinite(smp[1::2, 1]).all()
    assert np.array_equal(smp[:, 0], smp[:, 2])
    for col, k in ((0, 1), (1, 2)):
        rows = np.flatnonzero(np.isfinite(smp[:, col, 0]))
        a, b = smp[rows, col].mean(1), fc.samples[rows, k].mean(1)
        assert abs(a.mean() - b.mean()) < 4.5 * math.sqrt((a.var() + b.var()) / len(rows) / 50) + 2.0


def test_real_trip_preparation_follows_the_grid_model() -> None:
    """`trimmed_like` keeps the pings the main line's filtering stage keeps,
    shifted the same way, and `split_trips` is `fit_shape.py`'s split."""
    rng = np.random.default_rng(70)
    steps = np.concatenate([[0, 20, 40], np.cumsum(rng.integers(20, 40, 30)) + 60])
    dist = np.concatenate([[100.0, 105.0, 110.0], np.linspace(200.0, 5000.0, 30)])
    dist[-3:] = [4990.0, 4995.0, 4998.0]  # a layover at the end
    obs = TripObservations(steps, dist, np.array([30, NO_HOLD, 400]), start_ts=1000)
    trip = ParticleTrip(steps, dist, np.array([30, 200, 400]), np.array([True, False, True]), start_ts=1000)
    kept = trim_terminal_waits([obs], end_ft=5200.0)[0]
    out = trimmed_like(trip, kept, obs)
    assert np.array_equal(out.steps, kept.steps) and np.array_equal(out.dist_ft, kept.dist_ft)
    assert out.start_ts == kept.start_ts == 1040
    assert out.sched_steps.tolist() == [NO_HOLD, 160, 360] and kept.sched_steps.tolist() == [NO_HOLD, NO_HOLD, 360]

    items = list(range(40))
    dates = ["20261104" if i % 5 == 0 else "20261105" for i in items]
    train, val, test = split_trips(items, dates, 0.25, 3, {"20261104"}, max_train=20)
    order = np.random.default_rng(3).permutation(40)
    assert test == [int(i) for i in order[:10]]
    assert val == [int(i) for i in order[10:] if i % 5 == 0]
    assert train == [int(i) for i in order[10:] if i % 5][:20]


def test_particle_study_runs(tmp_path: Any) -> None:
    """`scripts/particle_study.py recovery` end to end at tiny sizes, with the
    trips split over two host devices (its own process: the XLA flags must be
    set before jax is imported); the run's provenance is recorded."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).parent.parent / "scripts" / "particle_study.py"
    out = tmp_path / "rec"
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1"}
    env.pop("XLA_FLAGS", None)
    cmd = [sys.executable, str(script), "recovery", "--shards", "2", "--length-mi", "0.5", "--trips", "4",
           "--test-trips", "2", "--particles", "10", "--iters", "2", "--burn-in", "1", "--eval-trips", "2",
           "--ll-particles", "20", "--ll-repeats", "2", "--forecast-particles", "20", "--forecast-samples", "10",
           "--max-horizon", "60", "--out", str(out)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "2 shard(s)" in res.stdout and "code:" in res.stdout
    summary = json.loads((out / "summary.json").read_text())
    assert summary["args"]["command"] == "recovery" and summary["code_version"] and summary["command"]
    assert {"fitted", "truth", "fitted_train", "truth_train"} <= set(summary["log_lik"])
    assert all(np.isfinite(v["mean"]) for v in summary["log_lik"].values())
    assert {"truth", "fit", "constant speed"} <= set(summary["forecasts"])
    saved = np.load(out / "params.npz")
    assert "fitted_seg_mu" in saved and "true_seg_mu" in saved and str(saved["code_version"])


def test_trip_scores_sum_to_score_samples() -> None:
    """Per-trip sums of the forecast scores add up to `score_samples`' means."""
    from aaata_gtfs.model.particle.forecast import score_samples, trip_scores

    rng = np.random.default_rng(0)
    rows, h, n = 40, 3, 50
    samples = rng.normal(0, 100, (rows, h, n))
    truth = rng.normal(0, 120, (rows, h))
    scored = rng.random((rows, h)) < 0.8
    trip = rng.integers(0, 5, rows)
    by_trip = trip_scores(samples, truth, scored, trip, 6)
    assert by_trip["n"][5].sum() == 0 and by_trip["n"].sum() == scored.sum()
    for k, s in enumerate(score_samples(samples, truth, scored, np.arange(h))):
        cnt = by_trip["n"][:, k].sum()
        assert cnt == s.n
        assert by_trip["crps"][:, k].sum() / cnt == pytest.approx(s.crps_ft)
        assert by_trip["abs_err"][:, k].sum() / cnt == pytest.approx(s.median_abs_ft)
        assert by_trip["err"][:, k].sum() / cnt == pytest.approx(s.median_bias_ft)
        assert by_trip["inside"][:, k].sum() / cnt == pytest.approx(s.coverage)


def test_observed_speed_start() -> None:
    """Trips at 20 mph on the first half and 40 mph on the second, with a
    stationary stretch (left out), give those speeds per segment."""
    from aaata_gtfs.model.particle.params import FTPS_PER_MPH
    from aaata_gtfs.model.particle.saem import observed_speed_start, observed_speeds_ftps

    layout = ParticleLayout("two", 2000.0, (ParticleElement("light", 1000.0, "1"),))
    v1, v2 = 20 * FTPS_PER_MPH, 40 * FTPS_PER_MPH
    t_mid = 1000.0 / v1  # 34.1 s: one 5 s interval straddles the light
    steps = np.arange(0, 200, 5)
    dist = np.where(steps <= t_mid, steps * v1, 1000.0 + (steps - t_mid) * v2)
    # 60 s standing at 500 ft (left out: slower than 8 mph).
    steps = np.concatenate([steps[steps < 25], [50], steps[steps >= 25] + 60])
    dist = np.concatenate([dist[:5], [dist[4] + 0.0], dist[5:]])
    keep = dist <= 2000.0
    trip = ParticleTrip(steps[keep], dist[keep], np.zeros(0, dtype=int), np.zeros(0, dtype=bool))
    v = observed_speeds_ftps(layout, [trip] * 20, prior_s=0.0)
    np.testing.assert_allclose(v[0], v1, rtol=0.05)  # (the straddling interval mixes the two)
    np.testing.assert_allclose(v[1], v2, rtol=0.05)
    p = observed_speed_start(uninformed_params(layout), layout, [trip] * 20)
    np.testing.assert_allclose(p.moving_speed_mph(), observed_speeds_ftps(layout, [trip] * 20) / FTPS_PER_MPH)
