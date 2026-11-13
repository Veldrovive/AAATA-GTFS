"""The particle model (PGAS-SAEM): the simulator against the spec, the generic
filters and ancestor sampling against exact answers on the discrete chain,
simulation-based calibration of PGAS on the particle model, and SAEM."""

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aaata_gtfs.model.chain import ReferenceChain, default_params  # noqa: E402
from aaata_gtfs.model.data import make_batch  # noqa: E402
from aaata_gtfs.model.particle.data import ParticleTrip, batch_of, discrete_batch  # noqa: E402
from aaata_gtfs.model.particle.discrete import DiscreteFamily, DiscreteSmc, DState  # noqa: E402
from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout  # noqa: E402
from aaata_gtfs.model.particle.model import ParticleSmc, PState, RefAux, light_pmf  # noqa: E402
from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params  # noqa: E402
from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig, saem  # noqa: E402
from aaata_gtfs.model.particle.simulate import (  # noqa: E402
    AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, QUEUE, START, episode_departures, observe, sample_initial,
    simulate_path,
)
from aaata_gtfs.model.particle.smc import run_filter  # noqa: E402
from aaata_gtfs.model.particle.study import recovery_errors  # noqa: E402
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


def within(observed: float, expected: float, se: float, z: float = 4.5) -> bool:
    return abs(observed - expected) <= z * se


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
    pmf = light_pmf(torch.tensor([math.log(30.0)], dtype=torch.float64), 0.3, 200)[0].numpy()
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
    log_dwell = {1: [], 2: []}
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


@pytest.mark.parametrize("start_x", [None, 330.0])
def test_filter_propagation_matches_simulator(start_x: float | None) -> None:
    """The filters' step (waits integrated out, departure hazards, the lazy
    stopping hazard for a red's queue position) gives the same distribution of
    the state as the exact simulator: from a hold at the first stop, and from
    part-way along the light's approach (the hazard conditions on not having
    stopped yet, as the simulator does)."""
    layout, p = tiny_playout(), tiny_params()
    sched = np.array([10, 30, 75])
    rng = np.random.default_rng(2)
    n_sim = 3000
    start = None if start_x is None else (start_x, None)
    sims = [simulate_path(layout, p, sched, rng, max_steps=70, linger=1000, start=start) for _ in range(n_sim)]
    model = ParticleSmc(layout, p)
    gen = torch.Generator().manual_seed(3)
    n = 4000
    if start_x is None:
        s = PState(torch.zeros(1, n, dtype=torch.float64), torch.ones(1, n, dtype=torch.long),
                   torch.full((1, n), AT), torch.full((1, n), START), torch.zeros(1, n, dtype=torch.long))
    else:
        s = PState(torch.full((1, n), start_x, dtype=torch.float64), torch.full((1, n), 2),
                   torch.zeros(1, n, dtype=torch.long), torch.full((1, n), -1), torch.full((1, n), -1))
    sched_t = torch.as_tensor(sched[None])
    edges = np.array([0, 1, 200, 250, 251, 300, 330, 360, 400, 440, 480, 519, 520, 521, 650, 700, 701, 899, 900, 901])
    for t in range(1, 71):
        s = model.step(s, torch.tensor([t]), sched_t, gen)
        if t in (8, 25, 45, 70):
            x_pf = s.x[0].numpy()
            x_sim = np.array([path.x[t] for path in sims])
            red_pf = ((s.mode[0] == AT) & (s.kind[0] == LIGHT)).numpy()
            red_sim = np.array([path.mode[t] == AT and path.kind[t] == LIGHT for path in sims])
            # Positions overall, and where buses wait for the red.
            for a_pf, a_sim in ((x_pf, x_sim), (x_pf[red_pf], x_sim[red_sim])):
                h_pf = np.histogram(a_pf, edges)[0] / n
                h_sim = np.histogram(a_sim, edges)[0] / n_sim
                pooled = (h_pf * n + h_sim * n_sim) / (n + n_sim)
                se = np.sqrt(pooled * (1 - pooled) * (1 / n + 1 / n_sim)) + 1e-3
                assert (np.abs(h_pf - h_sim) < 4.5 * se).all(), (t, h_pf, h_sim)
            served = (s.k[0] == 3) & (s.x[0] < 520)
            served_sim = np.array([path.k[t] == 3 and path.x[t] < 520 for path in sims])
            for a, b in ((float(served.float().mean()), float(served_sim.mean())),
                         *((float((s.mode[0] == code).float().mean()), float(np.mean([path.mode[t] == code for path in sims])))
                           for code in (AT, QUEUE, DONE))):
                assert within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * (1 / n + 1 / n_sim))), (t, a, b)


def test_departure_probabilities() -> None:
    """`log_departure` (the propagation hazard, and the ancestor weight of a
    particle still waiting with the reference) against Monte Carlo episodes
    drawn from the spec: P(d = D | d >= t) and P(d >= D | d >= t)."""
    layout, p = tiny_playout(), tiny_params()
    model = ParticleSmc(layout, p)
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
    for kind, el, dep, sch in cases:
        for t_cur in (3, 8, 19, 20, 26):
            alive = dep >= t_cur
            if alive.mean() < 0.01:
                continue
            for d in (t_cur, t_cur + 1, sched, t_cur + 7, 40):
                if d < t_cur:
                    continue
                for censored in (False, True):
                    hit = (dep[alive] >= d) if censored else (dep[alive] == d)
                    expected = hit.mean()
                    got = math.exp(float(model.log_departure(
                        torch.tensor(kind), torch.tensor(entry), torch.tensor(el), torch.tensor(sch), t_cur, d,
                        censored)))
                    se = math.sqrt(max(expected * (1 - expected), 1e-4) / alive.sum())
                    assert within(got, expected, se), (kind, t_cur, d, censored, got, expected)


def test_light_stopping_hazard() -> None:
    """The lazy stopping hazard (`light_stop`, `log_approach_survival`)
    against explicit draws of red and Q: from the start of the approach (the
    clipped queue's atom included) and from part-way along it, the
    probability of stopping within a step's reach and where."""
    layout, p = tiny_playout(), tiny_params()
    model = ParticleSmc(layout, p)
    rng = np.random.default_rng(9)
    n = 400_000
    red = rng.random(n) < 0.5
    s_ft = np.maximum(520.0 - np.exp(math.log(150.0) + 0.6 * rng.standard_normal(n)), 250.0)
    gen = torch.Generator().manual_seed(10)
    e = torch.full((n,), 2)
    for x0, pre in ((250.0, True), (330.0, False), (470.0, False)):
        alive = np.ones(n, dtype=bool) if pre else ~(red & (s_ft <= x0))
        if not pre:
            got = math.exp(float(model.log_approach_survival(torch.tensor([x0], dtype=torch.float64),
                                                             torch.tensor([2]))[0]))
            assert within(got, alive.mean(), math.sqrt(0.25 / n)), (x0, got, alive.mean())
        for hi in (x0, x0 + 40.0, 500.0, 520.0):
            if hi < x0:
                continue
            hit = red & (s_ft <= hi) & (pre | (s_ft > x0))
            expected = hit[alive].mean()
            x = torch.full((n,), x0, dtype=torch.float64)
            u = torch.rand((2, n), dtype=torch.float64, generator=gen)
            stop, where = model.light_stop(e, x, torch.full((n,), pre), torch.full((n,), hi, dtype=torch.float64),
                                           u[0], u[1])
            frac = float(stop.double().mean())
            assert within(frac, expected, math.sqrt(max(expected * (1 - expected), 1e-4) / alive.sum())), \
                (x0, hi, frac, expected)
            if expected > 0.02:
                w_pf, w_mc = where[stop].numpy(), s_ft[alive & hit]
                assert (w_pf >= x0).all() and (w_pf <= hi).all()
                for q in (250.0, 251.0, 300.0, 360.0, 420.0, 480.0, 510.0):
                    a, b = (w_pf <= q).mean(), (w_mc <= q).mean()
                    assert within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * (1 / len(w_pf) + 1 / len(w_mc)))), \
                        (x0, hi, q, a, b)


def test_ancestor_weights_match_step() -> None:
    """`log_ancestor` is `log p(x_ref_{t+1} | x^i_t)` up to a factor common to
    the compatible particles: check its ratios between particles against
    Monte Carlo one-step transitions of `step` (itself checked against the
    simulator), for references moving on a light's approach, stopping for a
    red at a point short of it or at the clipped queue's atom, still waiting
    for a red, red served, and past the light. Particles start at the
    approach's start, part-way along it (where the hazard has to be divided
    out: `1 / S(x)`), queued, departing a dwell, before the stop, and red
    served."""
    layout = tiny_playout()
    p = replace(tiny_params(), seg_mu=np.log([20.0, 30.0, 30.0, 18.0, 22.0]), seg_sigma=np.array([0.3, 0.5, 0.5, 0.25, 0.35]))
    model = ParticleSmc(layout, p)
    t = 50
    sched = np.array([10, 30, 75])
    batch = batch_of([ParticleTrip(np.array([0, t + 20]), np.array([0.0, 0.0]), sched, np.zeros(3, dtype=bool))])
    MOVE_ = 0
    #            x      k  mode   kind  entry
    particles = [(250.0, 2, MOVE_, -1, -1),  # 0 at the approach's start (just left the stop)
                 (270.0, 2, MOVE_, -1, -1),  # 1 part-way along
                 (290.0, 2, MOVE_, -1, -1),  # 2
                 (280.0, 2, QUEUE, -1, -1),  # 3 queued on it
                 (250.0, 2, AT, DWELL, t - 6),  # 4 dwelling at the stop (departs with its hazard)
                 (235.0, 1, MOVE_, -1, -1),  # 5 before the stop
                 (500.0, 2, MOVE_, -1, -1),  # 6 close to the light, not stopped (S(x) small)
                 (480.0, 3, MOVE_, -1, -1),  # 7 red served
                 (420.0, 3, AT, LIGHT, t - 3),  # 8 waiting for the red at 420
                 (400.0, 3, AT, LIGHT, t - 3)]  # 9 ... at 400
    refs = [((285.0, 2, MOVE_, -1, -1), 2.0),  # moved along the approach
            ((300.0, 3, AT, LIGHT, t + 1), 2.0),  # stopped for the red at 300
            ((250.0, 3, AT, LIGHT, t + 1), 0.0),  # at the atom: the queue reached back to the stop
            ((540.0, 3, MOVE_, -1, -1), 3.0),  # past the light
            ((510.0, 3, MOVE_, -1, -1), 3.0),  # red served, still short of it
            ((420.0, 3, AT, LIGHT, t - 3), 0.0)]  # still waiting at 420
    n = 400_000
    gen = torch.Generator().manual_seed(13)
    sched_t = torch.as_tensor(sched[None])
    nxt = []
    for x, k, mode, kind, entry in particles:
        s = PState(torch.full((1, n), x, dtype=torch.float64), torch.full((1, n), k), torch.full((1, n), mode),
                   torch.full((1, n), kind), torch.full((1, n), entry))
        nxt.append(model.step(s, torch.tensor([t + 1]), sched_t, gen))
    ps = PState(*(torch.tensor([[v[i] for v in particles]], dtype=torch.float64 if i == 0 else torch.long)
                  for i in range(5)))
    for (rx, rk, rmode, rkind, rentry), half in refs:
        # Monte Carlo probability (or density, over the bin) of the reference's state.
        counts = []
        for s in nxt:
            hit = (s.k[0] == rk) & (s.mode[0] == rmode) & (s.kind[0] == rkind) & (s.entry[0] == rentry)
            hit &= (s.x[0] - rx).abs() <= half
            counts.append(int(hit.sum()))
        grid = np.linspace(rx - half, rx + half, 21) if half else np.array([rx])
        dep = torch.full((t + 21, 1), -1)
        dep[t + 1] = t + 10 if rentry < t + 1 else -1
        aux = RefAux(dep, torch.zeros((t + 21, 1), dtype=torch.bool))
        la = np.array([torch.logsumexp(torch.stack([model.log_ancestor(
            ps, PState(torch.tensor([g], dtype=torch.float64), torch.tensor([rk]), torch.tensor([rmode]),
                       torch.tensor([rkind]), torch.tensor([rentry])), t, torch.tensor([0]), aux, batch)[0]
            for g in grid]), 0).numpy()])[0] - math.log(len(grid))
        ok = [i for i, c in enumerate(counts) if c >= 400]
        for i, c in enumerate(counts):
            if c == 0 and np.isfinite(la[i]):  # possible but unseen: must be rare under the weight
                assert la[i] - la[ok[0]] < math.log(30 / counts[ok[0]]), (rx, i, la[i], counts)
            if not np.isfinite(la[i]):
                assert c == 0, (rx, i, counts)
        assert len(ok) >= (1 if rentry < t else 2), (rx, counts)
        base = ok[0]
        for i in ok[1:]:
            mc = math.log(counts[i] / counts[base])
            se = math.sqrt(1 / counts[i] + 1 / counts[base])
            assert abs((la[i] - la[base]) - mc) < 4.5 * se + 0.01, (rx, rk, rmode, i, base, la[i] - la[base], mc, counts)


# ------------------------------------------------------------------ 2. machinery vs exact (discrete chain)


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


def test_bootstrap_likelihood_matches_exact() -> None:
    layout = tiny_layout()
    params = default_params(layout, n_phases=3, seed=7)
    chain = ReferenceChain(layout, params)
    trips = simulated_trips(layout, 7, 3, seed=3)
    exact = np.array([chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips])
    repeats = 40
    batch = discrete_batch([t for t in trips for _ in range(repeats)])
    ll = run_filter(DiscreteSmc(chain), batch, 100, torch.Generator().manual_seed(0)).log_lik.numpy()
    ratio = np.exp(ll.reshape(len(trips), repeats) - exact[:, None])  # unbiased for 1
    se = ratio.std(1) / math.sqrt(repeats)
    assert (np.abs(ratio.mean(1) - 1) < 4.5 * se + 1e-3).all(), (ratio.mean(1), se)


def test_pgas_posterior_matches_exact() -> None:
    """PGAS draws (many independent chains) give the exact posterior marginals:
    P(waited at the light), P(at the first stop's dwell) and the position
    distribution at a mid-trip second."""
    layout = tiny_layout()
    params = default_params(layout, n_phases=3, seed=7)
    chain = ReferenceChain(layout, params)
    trip = simulated_trips(layout, 7, 1, seed=21)[0]
    sched = trip.sched_steps
    alpha, beta, mats = forward_backward(chain, trip.steps, trip.dist_ft, sched)
    n_steps = int(trip.steps[-1])
    obs = {int(s): chain.obs_likelihood(float(y)) for s, y in zip(trip.steps, trip.dist_ft)}
    light_states = np.array([s.kind == "light" for s in chain.states])
    move_states = np.array([s.kind == "move" for s in chain.states])
    p_light = 0.0
    for n in range(1, n_steps + 1):
        xi = alpha[n - 1][:, None] * mats[n] * (obs.get(n, 1.0) * beta[n])[None]
        xi /= xi.sum()
        p_light += xi[np.ix_(move_states, light_states)].sum()
    mid = n_steps // 2
    post_mid = alpha[mid] * beta[mid]
    post_mid /= post_mid.sum()
    cells = np.array([chain.cell(s) for s in chain.states])
    cell_mid = np.bincount(cells, weights=post_mid, minlength=layout.n_cells)

    chains, n_iter, burn = 48, 70, 15
    batch = discrete_batch([trip] * chains)
    model = DiscreteSmc(chain)
    gen = torch.Generator().manual_seed(5)
    path = run_filter(model, batch, 10, gen, keep_path=True).path
    waited = np.zeros((n_iter - burn, chains))
    at_cell = np.zeros((n_iter - burn, chains), dtype=int)
    for it in range(n_iter):
        path = run_filter(model, batch, 10, gen, reference=path, keep_path=True).path
        assert path is not None
        if it >= burn:
            idx = path.idx.numpy()
            waited[it - burn] = light_states[idx[: n_steps + 1]].any(0)
            at_cell[it - burn] = cells[idx[mid]]
    per_chain = waited.mean(0)
    assert within(per_chain.mean(), p_light, per_chain.std() / math.sqrt(chains) + 1e-3), (per_chain.mean(), p_light)
    for c in np.flatnonzero(cell_mid > 0.05):
        f = (at_cell == c).mean(0)
        assert within(f.mean(), cell_mid[c], f.std() / math.sqrt(chains) + 1e-3), (c, f.mean(), cell_mid[c])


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


def test_pgas_keeps_the_exact_posterior() -> None:
    """Started from exact posterior draws (independent chains), PGAS sweeps
    with very few particles (so ancestor sampling does most of the work) must
    leave them exact: compare P(waited at the light) and the position at
    three seconds with the dense forward–backward answer."""
    layout = tiny_layout()
    params = default_params(layout, n_phases=3, seed=7)
    chain = ReferenceChain(layout, params)
    trip = simulated_trips(layout, 7, 1, seed=21)[0]
    alpha, beta, mats = forward_backward(chain, trip.steps, trip.dist_ft, trip.sched_steps)
    n_steps = int(trip.steps[-1])
    rng = np.random.default_rng(4)
    chains = 2000
    path = DState(torch.as_tensor(backward_sample(chain, alpha, mats, chains, rng)))
    model = DiscreteSmc(chain)
    gen = torch.Generator().manual_seed(6)
    batch = discrete_batch([trip] * chains)
    for _ in range(3):
        path = run_filter(model, batch, 3, gen, reference=path, keep_path=True).path
        assert path is not None
    idx = path.idx.numpy()
    light_states = np.array([s.kind == "light" for s in chain.states])
    exact_paths = backward_sample(chain, alpha, mats, 20_000, rng)
    p_light = light_states[exact_paths].any(0).mean()
    got = light_states[idx].any(0).mean()
    assert within(got, p_light, math.sqrt(p_light * (1 - p_light) / chains) + 2e-3), (got, p_light)
    cells = np.array([chain.cell(s) for s in chain.states])
    for t in (n_steps // 4, n_steps // 2, 3 * n_steps // 4):
        post = alpha[t] * beta[t]
        cell_post = np.bincount(cells, weights=post / post.sum(), minlength=layout.n_cells)
        mean_cell = cell_post @ np.arange(layout.n_cells)
        sd_cell = math.sqrt(cell_post @ (np.arange(layout.n_cells) - mean_cell) ** 2)
        assert within(cells[idx[t]].mean(), mean_cell, sd_cell / math.sqrt(chains) + 1e-3), t
        for c in np.flatnonzero(cell_post > 0.1):
            f = (cells[idx[t]] == c).mean()
            assert within(f, cell_post[c], math.sqrt(cell_post[c] * (1 - cell_post[c]) / chains) + 1e-3), (t, c)


def test_pgas_getting_it_right() -> None:
    """Geweke's (2004) joint check on the particle model: alternately redraw
    the pings given the path and the path given the pings (one PGAS sweep,
    few particles). The prior joint is invariant, so after several sweeps the
    paths' summaries must still match forward simulation."""
    layout, p = tiny_playout(), tiny_params()
    rng = np.random.default_rng(31)
    sched = np.array([12, 35, 80])
    steps = np.arange(0, 151, 25)  # the feed's cadence, where ancestor sampling matters most
    n_steps = int(steps[-1])

    def prior_path() -> np.ndarray:
        path = simulate_path(layout, p, sched, rng, max_steps=n_steps, linger=10**6,
                             start=sample_initial(layout, sched, rng))
        return np.stack([path.x, path.k, path.mode, path.kind, path.entry])

    def summary(x: np.ndarray, k: np.ndarray, mode: np.ndarray, kind: np.ndarray, entry: np.ndarray) -> np.ndarray:
        # Per-second marginals barely notice a wrong ancestor weight; how the
        # pieces of a path join up (its dynamics) does.
        dep = episode_departures(mode, k, entry)
        waits = (dep - entry)[(mode == AT) & (kind != START)]
        dynamics = [float(np.diff(x).max()), float(waits.max()) if len(waits) else 0.0,
                    float((mode == QUEUE).sum())]
        dynamics += [float(((mode == AT) & (kind == c)).sum()) for c in (DWELL, DWELL_HOLD, HOLD)]
        # Where it waited for the red, and how it got through the light's approach.
        red = (mode == AT) & (kind == LIGHT)
        reached = np.flatnonzero(x >= 520.0)
        approach = np.flatnonzero(x > 250.0)
        dynamics += [float((520.0 - x[red]).max()) if red.any() else 0.0,
                     float(reached[0]) if len(reached) else float(n_steps + 1),
                     float(reached[0] - approach[0]) if len(reached) and len(approach) else float(n_steps + 1)]
        return np.concatenate([summaries(x, k, mode, kind, entry, sched, n_steps), dynamics])

    reference = np.array([summary(*prior_path()) for _ in range(4000)])
    chains = 800
    start = np.stack([prior_path() for _ in range(chains)], -1)  # [5, T + 1, chains]
    path = PState(*(torch.as_tensor(start[i], dtype=torch.float64 if i == 0 else torch.long) for i in range(5)))
    model = ParticleSmc(layout, p)
    gen = torch.Generator().manual_seed(32)
    for _ in range(12):
        x = path.x.numpy()
        ys = [observe_x(x[steps, b], p, layout.length_ft, rng) for b in range(chains)]
        batch = batch_of([ParticleTrip(steps, y, sched, np.zeros(3, dtype=bool)) for y in ys])
        path = run_filter(model, batch, 4, gen, reference=path, keep_path=True).path
        assert path is not None
    arr = [f.numpy() for _, f in path.tensors()]
    x, k, mode, kind, entry = arr
    got = np.array([summary(x[:, b], k[:, b], mode[:, b], kind[:, b], entry[:, b]) for b in range(chains)])
    for q in range(reference.shape[1]):
        se = math.sqrt(reference[:, q].var() / len(reference) + got[:, q].var() / chains)
        assert within(got[:, q].mean(), reference[:, q].mean(), se), (q, got[:, q].mean(), reference[:, q].mean())


def observe_x(x: np.ndarray, p: ParticleParams, length_ft: float, rng: np.random.Generator) -> np.ndarray:
    outlier = rng.random(len(x)) < p.outlier
    return np.where(outlier, rng.uniform(0, length_ft, len(x)), x + p.sigma_ft * rng.standard_normal(len(x)))


# ------------------------------------------------------------------ 3. calibration (particle model)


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
    batch = batch_of(trips)
    model = ParticleSmc(layout, p)
    gen = torch.Generator().manual_seed(12)
    path = run_filter(model, batch, 30, gen, keep_path=True).path
    draws = []
    for it in range(48):
        path = run_filter(model, batch, 30, gen, reference=path, keep_path=True).path
        assert path is not None
        if it >= 12 and it % 4 == 3:
            arr = [f.numpy() for _, f in path.tensors()]
            x, k, mode, kind, entry = arr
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


# ------------------------------------------------------------------ 4–5. SAEM


def test_saem_recovers_parameters() -> None:
    layout, p = tiny_playout(), tiny_params()
    rng = np.random.default_rng(21)
    trips = []
    for _ in range(40):
        sched = tiny_sched(rng)
        path = simulate_path(layout, p, sched, rng, linger=20)
        steps = np.array([0] + list(np.cumsum(rng.integers(5, 11, 80))))
        steps = steps[steps <= path.n_steps]
        trips.append(ParticleTrip(steps, observe(path, steps, p, layout.length_ft, rng), sched,
                                  np.zeros(3, dtype=bool)))
    res = saem(ParticleFamily(layout), uninformed_params(layout), batch_of(trips), SaemConfig(30, 40, 20),
               torch.Generator().manual_seed(22))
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
    assert len(res.trace) == 40 and all(0 <= i.changed <= 1 for i in res.info)


def test_saem_on_discrete_chain_reaches_mle() -> None:
    """SAEM with the discrete chain's complete-data M-step reaches the
    likelihood of the L-BFGS MLE on the tiny discrete problem."""
    from aaata_gtfs.model.fit import fit_lbfgs, mean_log_likelihood
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    trips = simulated_trips(layout, 11, 25, seed=12)
    model = ForwardModel(layout)
    # Uninformed, as the discrete study starts: uniform advances and phases, probabilities 1/2, 50 ft noise.
    start = replace(Parameters(layout, n_phases=3).to_params(), sigma_ft=50.0)
    mle = Parameters(layout, n_phases=3).set_from(start)
    fit_lbfgs(model, mle, trips, max_iter=80)
    ll_mle = mean_log_likelihood(model, mle, trips)

    # One pseudo-count per probability: with almost none, a probability that
    # reaches 0 or 1 is absorbing for EM (no path then has the other outcome).
    res = saem(DiscreteFamily(layout, weight=1.0), start, discrete_batch(trips), SaemConfig(20, 60, 30),
               torch.Generator().manual_seed(1))
    ll_saem = mean_log_likelihood(model, Parameters(layout, n_phases=3).set_from(res.params), trips)
    ll_start = mean_log_likelihood(model, Parameters(layout, n_phases=3).set_from(start), trips)
    assert ll_start < ll_mle - 0.05
    assert ll_saem > ll_mle - 0.015, (ll_start, ll_saem, ll_mle)
    advance = np.arange(layout.max_advance + 1)
    fitted_mle = mle.to_params()
    for seg in (1, 3):
        assert abs(res.params.move_probs[seg] @ advance - fitted_mle.move_probs[seg] @ advance) < 0.1
    assert abs(res.params.sigma_ft - fitted_mle.sigma_ft) < 1.5


def test_discrete_batch_matches_make_batch() -> None:
    """The filters' batch of discrete trips carries the same observations as `make_batch`."""
    trips = simulated_trips(tiny_layout(), 7, 2, seed=1)
    a, b = make_batch(trips), discrete_batch(trips)
    assert np.array_equal(a.mask, b.mask.numpy()) and np.allclose(a.y, b.y.numpy())
    assert np.array_equal(a.sched_steps, b.sched.numpy())
