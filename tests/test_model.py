"""The model: layout, reference chain, and the torch forward pass against it."""

import numpy as np
import pytest

from aaata_gtfs.model.chain import NO_HOLD, ReferenceChain, State, default_params
from aaata_gtfs.model.data import TripObservations, keep_elements, make_batch, segments_only
from aaata_gtfs.model.layout import Layout, build_layout
from aaata_gtfs.model.simulate import (
    Error, random_params, recovery_errors, segment_speeds_mph, simulate_trips, straight_geometry,
)
from aaata_gtfs.osm import LightPosition

def tiny_layout() -> Layout:
    """20 cells of 25 ft: stops at cells 0, 6 and 19 (the last isn't an element), a light at cell 12."""
    geometry = straight_geometry(490.0, [0.0, 160.0, 489.0])
    return build_layout(geometry, [LightPosition(310.0, (1,), "intersection")], cell_ft=25.0, max_advance=2)


def test_layout_cells_and_moves() -> None:
    layout = tiny_layout()
    assert layout.n_cells == 20
    assert [(e.kind, e.cell) for e in layout.elements] == [("stop", 0), ("stop", 6), ("light", 12)]
    assert layout.n_segments == 4
    seg = layout.segment_of_cell()
    assert seg[0] == 1 and seg[5] == 1 and seg[6] == 2 and seg[12] == 3 and seg[19] == 3
    dest, arrival = layout.moves()
    # From cell 5, advancing 2 stops short at the stop in cell 6, as an arrival.
    assert dest[5, 2] == 6 and arrival[5, 2] == 1
    assert dest[4, 2] == 6 and arrival[4, 2] == 1 and arrival[4, 1] == -1
    # Leaving an element's cell is free; the end cell is absorbing.
    assert dest[6, 2] == 8 and arrival[6, 2] == -1
    assert (dest[19] == 19).all()


def test_layout_resolves_collisions() -> None:
    geometry = straight_geometry(490.0, [0.0, 160.0, 489.0])
    layout = build_layout(geometry, [LightPosition(165.0, (1,), "intersection")], cell_ft=25.0)
    assert [(e.kind, e.cell) for e in layout.elements] == [("stop", 0), ("stop", 6), ("light", 7)]


def test_reference_rows_sum_to_one() -> None:
    layout = tiny_layout()
    chain = ReferenceChain(layout, default_params(layout, n_phases=3, seed=1))
    for step in (1, 5, 40):
        m = chain.transition_matrix(step, [10, NO_HOLD])
        np.testing.assert_allclose(m.sum(1), 1.0)


def test_hold_until_scheduled_departure() -> None:
    layout = tiny_layout()
    chain = ReferenceChain(layout, default_params(layout, n_phases=3))
    rng = np.random.default_rng(0)
    for _ in range(20):
        path = chain.simulate(200, [30, NO_HOLD], rng, start=State("hold", 0))
        first_move = next(n for n, s in enumerate(path) if s.kind != "hold")
        assert first_move == 30


def simulated_trips(layout: Layout, params_seed: int, n_trips: int, seed: int) -> list[TripObservations]:
    """Short trips observed every 3–8 steps (dense, so the tiny route is informative)."""
    chain = ReferenceChain(layout, default_params(layout, n_phases=3, seed=params_seed))
    return simulate_trips(chain, n_trips, np.random.default_rng(seed), cadence=(3, 8), first_hold_s=(0, 19),
                          max_steps=400, linger=20)


def test_forward_matches_reference() -> None:
    torch = pytest.importorskip("torch")
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    params = default_params(layout, n_phases=3, seed=7)
    chain = ReferenceChain(layout, params)
    trips = simulated_trips(layout, 7, 4, seed=3)
    expected = [chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips]

    model = ForwardModel(layout)
    theta = Parameters(layout, n_phases=3).set_from(params)
    got = model.log_likelihood(theta, make_batch(trips))
    np.testing.assert_allclose(got.detach().numpy(), expected, rtol=1e-9)

    # And it's differentiable.
    got.sum().backward()
    assert theta.move_logits.grad is not None and torch.isfinite(theta.move_logits.grad).all()
    assert theta.dwell_q_logit.grad is not None and theta.dwell_q_logit.grad.abs().sum() > 0


def test_forward_marginals_match_simulation() -> None:
    """The chain propagated without observations matches the simulator's state frequencies."""
    layout = tiny_layout()
    chain = ReferenceChain(layout, default_params(layout, n_phases=3, seed=2))
    sched = [15, NO_HOLD]
    alpha = np.zeros(len(chain.states))
    alpha[chain.index[State("hold", 0)]] = 1.0
    for n in range(1, 61):
        alpha = alpha @ chain.transition_matrix(n, sched)
    rng = np.random.default_rng(5)
    n_sims = 3000
    counts = np.zeros(len(chain.states))
    for _ in range(n_sims):
        counts[chain.index[chain.simulate(60, sched, rng, start=State("hold", 0))[-1]]] += 1
    # Every state's frequency within 4.5 standard errors of its probability.
    se = np.sqrt(alpha * (1 - alpha) / n_sims) + 1e-3
    assert (np.abs(counts / n_sims - alpha) < 4.5 * se).all()


def test_fit_recovers_simulated_parameters() -> None:
    """MLE on simulated trips beats the true parameters' likelihood and lands near them."""
    pytest.importorskip("torch")
    from aaata_gtfs.model.fit import fit_lbfgs, mean_log_likelihood
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    true = default_params(layout, n_phases=3, seed=11)
    trips = simulated_trips(layout, 11, 40, seed=12)
    model = ForwardModel(layout)
    truth_ll = mean_log_likelihood(model, Parameters(layout, n_phases=3).set_from(true), trips)

    theta = Parameters(layout, n_phases=3).set_from(default_params(layout, n_phases=3))
    start_ll = mean_log_likelihood(model, theta, trips)
    fit_lbfgs(model, theta, trips, max_iter=60)
    fitted_ll = mean_log_likelihood(model, theta, trips)
    assert start_ll < truth_ll <= fitted_ll + 1e-6

    fitted = theta.to_params()
    # Mean advance (cells per step) on the long segments, and the noise scale.
    advance = np.arange(layout.max_advance + 1)
    for seg in (1, 3):
        assert abs(fitted.move_probs[seg] @ advance - true.move_probs[seg] @ advance) < 0.15
    assert abs(fitted.sigma_ft - true.sigma_ft) < 5


def test_lbfgs_chunks_give_the_same_fit() -> None:
    """Accumulating the gradient over chunks of trips is the same objective."""
    pytest.importorskip("torch")
    from aaata_gtfs.model.fit import fit_lbfgs
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    trips = simulated_trips(layout, 11, 10, seed=12)
    model = ForwardModel(layout)
    histories = []
    for chunk in (None, 3):
        theta = Parameters(layout, n_phases=3).set_from(default_params(layout, n_phases=3))
        histories.append(fit_lbfgs(model, theta, trips, max_iter=5, chunk=chunk))
    assert np.allclose(histories[0], histories[1], rtol=1e-9)


def test_observed_information_matches_autograd_hessian() -> None:
    torch = pytest.importorskip("torch")
    from aaata_gtfs.model.fit import observed_information
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    trips = simulated_trips(layout, 3, 4, seed=4)
    model = ForwardModel(layout)
    params = Parameters(layout, n_phases=3).set_from(default_params(layout, n_phases=3, seed=3))
    before = torch.nn.utils.parameters_to_vector(params.parameters()).detach().clone()
    info = observed_information(model, params, trips)
    assert torch.equal(torch.nn.utils.parameters_to_vector(params.parameters()).detach(), before)

    # The exact Hessian by double backward.
    leaves = list(params.parameters())
    grads = torch.autograd.grad(model.log_likelihood(params, make_batch(trips)).sum(), leaves, create_graph=True)
    flat = torch.cat([g.reshape(-1) for g in grads])
    rows = [torch.cat([h.reshape(-1) for h in torch.autograd.grad(g, leaves, retain_graph=True)]) for g in flat]
    exact = -torch.stack(rows).detach().numpy()
    assert np.allclose(info, exact, rtol=1e-4, atol=1e-5 * np.abs(exact).max())


def test_forecast_matches_reference() -> None:
    """Position forecasts from every ping equal the dense chain filtered to the
    ping and propagated without observations."""
    pytest.importorskip("torch")
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    params = default_params(layout, n_phases=3, seed=7)
    chain = ReferenceChain(layout, params)
    trips = simulated_trips(layout, 7, 3, seed=8)
    horizons = [0, 5, 17]
    fc = ForwardModel(layout).forecast(Parameters(layout, n_phases=3).set_from(params), make_batch(trips), horizons)
    assert fc.probs.shape == (sum(len(t.steps) for t in trips), 3, layout.n_cells)
    assert np.allclose(fc.probs.sum(-1), 1)

    cells = np.array([chain.cell(s) for s in chain.states])
    for r, (b, n0) in enumerate(zip(fc.trip, fc.origin_step)):
        t = trips[b]
        alpha = chain.initial(t.sched_steps) * chain.obs_likelihood(t.dist_ft[0])
        alpha /= alpha.sum()
        n = 0
        for step, y in zip(t.steps[1:], t.dist_ft[1:]):
            if step > n0:
                break
            while n < step:
                n += 1
                alpha = alpha @ chain.transition_matrix(n, t.sched_steps)
            alpha = alpha * chain.obs_likelihood(y)
            alpha /= alpha.sum()
        for k, h in enumerate(horizons):
            ahead = alpha.copy()
            for m in range(n0 + 1, n0 + h + 1):
                ahead = ahead @ chain.transition_matrix(m, t.sched_steps)
            expected = np.bincount(cells, weights=ahead, minlength=layout.n_cells)
            assert np.allclose(fc.probs[r, k], expected, atol=1e-9)


def test_score_forecasts() -> None:
    from aaata_gtfs.model.simulate import forecast_targets, score_forecasts

    centres = (np.arange(10) + 0.5) * 25.0
    trips = [TripObservations(np.array([0, 4]), np.array([0.0, 60.0]), np.array([NO_HOLD]),
                              true_dist_ft=centres[[0, 0, 1, 2, 3, 9, 9]])]
    horizons = np.array([0, 2, 10])
    truth, scored = forecast_targets(trips, np.array([0, 0]), np.array([0, 4]), horizons, centres[-1])
    # From step 4: on route at +0, at the end at +2 (not scored), past the simulation at +10.
    assert scored.tolist() == [[True, True, False], [True, False, False]]
    assert truth[0, 1] == centres[1]
    # Scoring arrived buses at the end instead: everything is scored.
    truth_all, scored_all = forecast_targets(trips, np.array([0, 0]), np.array([0, 4]), horizons, centres[-1],
                                             include_arrived=True)
    assert scored_all.all() and truth_all[1].tolist() == [centres[3], centres[9], centres[9]]

    # A point mass on the truth scores perfectly; one two cells ahead is 50 ft off.
    probs = np.zeros((2, 3, 10))
    probs[0, 0, 0] = probs[0, 1, 1] = 1.0
    probs[0, 2, 0] = 1.0  # not scored
    probs[1, :, 5] = 1.0
    scores = score_forecasts(probs, centres, truth, scored, horizons)
    assert scores[0].n == 2 and scores[1].n == 1 and scores[2].n == 0
    assert scores[1].median_abs_ft == 0 and scores[1].crps_ft == 0 and scores[1].coverage == 1
    assert scores[0].median_abs_ft == pytest.approx((0 + 50) / 2)
    assert scores[0].crps_ft == pytest.approx((0 + 50) / 2)  # a point forecast's CRPS is its error
    assert scores[0].coverage == 0.5


def test_recovery_errors() -> None:
    layout = tiny_layout()
    true = default_params(layout, n_phases=3, seed=1)
    errors = recovery_errors(true, true, layout)
    assert all(e.rmse == 0 for e in errors.values() if e.n)
    assert Error.of(np.array([1.0, 3.0]), np.array([0.0, 0.0])) == Error(float(np.sqrt(5)), 2.0, 2.0, 2)


def test_random_params_hit_slow_and_fast_speeds() -> None:
    # Slow segments (a few ft/s) are mostly halts, not 25 ft hops every second.
    layout = build_layout(straight_geometry(490.0, [0.0, 160.0, 489.0]), [], cell_ft=25.0, max_advance=3)
    rng = np.random.default_rng(0)
    for mph in (2.0, 3.4, 8.0, 20.0, 40.0):
        params = random_params(layout, rng, n_phases=3, speed_mph=(mph, mph))
        assert np.all(params.move_probs >= 0)
        assert np.allclose(params.move_probs.sum(1), 1)
        assert np.allclose(segment_speeds_mph(params, layout), mph)


def test_observed_segment_speeds_and_starting_params() -> None:
    from aaata_gtfs.model.data import observed_segment_speeds, starting_params

    layout = tiny_layout()  # segment 1: cells 0–5, 2: 6–11, 3: 12–19; segment 0 has no cells
    # 150 ft in 10 s (segment 1), stopped for 30 s (left out), then 300 ft in 10 s (segments 2 and 3).
    trip = TripObservations(np.array([0, 10, 40, 50]), np.array([0.0, 150.0, 150.0, 450.0]), np.array([NO_HOLD] * 2))
    route = 450.0 / 20.0
    speeds = observed_segment_speeds(layout, [trip], prior_s=30.0)
    expected = [route, (150 + 30 * route) / (10 + 30), (150 + 30 * route) / (5 + 30), (150 + 30 * route) / (5 + 30)]
    assert speeds == pytest.approx(expected)
    params = starting_params(layout, [trip], n_phases=3)
    assert segment_speeds_mph(params, layout) == pytest.approx(speeds / (5280 / 3600))


def test_ping_targets() -> None:
    from aaata_gtfs.model.simulate import ping_targets

    end_ft = 487.5
    arrived = TripObservations(np.array([0, 30, 58, 95]), np.array([0.0, 100.0, 200.0, 470.0]), np.array([NO_HOLD]))
    cut_short = TripObservations(np.array([0, 30]), np.array([0.0, 100.0]), np.array([NO_HOLD]))
    horizons = np.array([0, 30, 60, 120])
    lags, truth, scored = ping_targets([arrived, cut_short], np.array([0, 0, 1]), np.array([0, 58, 0]), horizons,
                                       end_ft)
    # The nearest later ping within ±15 s; after the last ping, an arrived trip is at the end.
    assert lags[0].tolist() == [0, 30, 58, 120] and truth[0].tolist() == [0.0, 100.0, 200.0, end_ft]
    assert lags[1].tolist() == [0, 37, 60, 120] and truth[1].tolist() == [200.0, 470.0, end_ft, end_ft]
    # A trip that didn't reach the end isn't scored after its last ping.
    assert scored[2].tolist() == [True, True, False, False]


def queued_params(layout: Layout, seed: int):
    from dataclasses import replace

    params = default_params(layout, n_phases=3, seed=seed)
    entry = np.random.default_rng(seed).uniform(0.05, 0.3, layout.n_segments)
    return replace(params, queue_entry=entry, queue_exit=0.2)


def test_forward_matches_reference_with_queue() -> None:
    torch = pytest.importorskip("torch")
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    params = queued_params(layout, 4)
    chain = ReferenceChain(layout, params)
    trips = simulate_trips(chain, 4, np.random.default_rng(6), cadence=(3, 8), first_hold_s=(0, 19),
                           max_steps=400, linger=20)
    assert any(s.kind == "queue" for s in chain.simulate(200, [5, NO_HOLD], np.random.default_rng(0)))
    expected = [chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips]
    theta = Parameters(layout, n_phases=3, queue=True).set_from(params)
    got = ForwardModel(layout).log_likelihood(theta, make_batch(trips))
    np.testing.assert_allclose(got.detach().numpy(), expected, rtol=1e-9)
    got.sum().backward()
    assert theta.queue_logit.grad is not None and torch.isfinite(theta.queue_logit.grad).all()
    assert theta.to_params().queue_entry == pytest.approx(params.queue_entry)

    # Without a queue, the queued parameters' model is the plain one.
    plain = default_params(layout, n_phases=3, seed=4)
    a = ForwardModel(layout).log_likelihood(Parameters(layout, n_phases=3).set_from(plain), make_batch(trips))
    from dataclasses import replace
    zero = replace(plain, queue_entry=np.full(layout.n_segments, 1e-12), queue_exit=0.5)
    b = ForwardModel(layout).log_likelihood(Parameters(layout, n_phases=3, queue=True).set_from(zero),
                                            make_batch(trips))
    # (`set_from` clips probabilities at 1e-9, so the queue isn't quite empty.)
    np.testing.assert_allclose(a.detach().numpy(), b.detach().numpy(), rtol=1e-6)


def test_light_zones_and_forward_matches_reference() -> None:
    pytest.importorskip("torch")
    from dataclasses import replace

    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()  # the light is in cell 12
    zone = layout.light_zone_of_cell(100.0)
    assert (zone[8:12] == 0).all() and (zone[:8] == -1).all() and (zone[12:] == -1).all()
    params = replace(queued_params(layout, 9), light_queue_entry=np.array([0.4]), light_queue_exit=0.15,
                     light_queue_ft=100.0)
    entry, exit_ = params.queue_by_cell(layout)
    assert entry[10] == 0.4 and exit_[10] == 0.15 and exit_[5] == 0.2 and entry[layout.end_cell] == 0
    chain = ReferenceChain(layout, params)
    trips = simulate_trips(chain, 4, np.random.default_rng(8), cadence=(3, 8), first_hold_s=(0, 19),
                           max_steps=400, linger=20)
    expected = [chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips]
    theta = Parameters(layout, n_phases=3, queue=True, light_queue_ft=100.0).set_from(params)
    got = ForwardModel(layout).log_likelihood(theta, make_batch(trips))
    np.testing.assert_allclose(got.detach().numpy(), expected, rtol=1e-9)
    got.sum().backward()
    assert theta.light_queue_logit.grad is not None and theta.light_queue_logit.grad.abs().sum() > 0
    back = theta.to_params()
    assert back.light_queue_entry == pytest.approx([0.4]) and back.light_queue_ft == 100.0


def test_crawl_forward_matches_reference() -> None:
    pytest.importorskip("torch")
    from dataclasses import replace

    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    params = replace(queued_params(layout, 5), crawl_probs=np.array([0.5, 0.3, 0.2]), light_queue_entry=np.array([0.3]),
                     light_queue_exit=0.1, light_queue_ft=100.0)
    chain = ReferenceChain(layout, params)
    path = chain.simulate(300, [5, NO_HOLD], np.random.default_rng(1))
    assert any(a.kind == b.kind == "queue" and b.index > a.index for a, b in zip(path, path[1:]))
    trips = simulate_trips(chain, 4, np.random.default_rng(2), cadence=(3, 8), first_hold_s=(0, 19),
                           max_steps=400, linger=20)
    expected = [chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips]
    theta = Parameters(layout, n_phases=3, queue=True, light_queue_ft=100.0, crawl=True).set_from(params)
    got = ForwardModel(layout).log_likelihood(theta, make_batch(trips))
    np.testing.assert_allclose(got.detach().numpy(), expected, rtol=1e-9)
    got.sum().backward()
    assert theta.crawl_logits.grad is not None and theta.crawl_logits.grad.abs().sum() > 0
    assert theta.to_params().crawl_probs == pytest.approx([0.5, 0.3, 0.2])


def test_trim_terminal_waits() -> None:
    from aaata_gtfs.model.data import trim_terminal_waits

    trip = TripObservations(np.array([0, 30, 60, 90, 120, 150, 180]), np.array([0.0, 5.0, 10.0, 400.0, 900.0, 910.0, 905.0]),
                            np.array([45, 200, NO_HOLD]), start_ts=1000)
    (trimmed,) = trim_terminal_waits([trip])
    # Starts at the last ping before it moves (step 60) and ends at the first at rest (step 120).
    assert trimmed.steps.tolist() == [0, 30, 60] and trimmed.dist_ft.tolist() == [10.0, 400.0, 900.0]
    assert trimmed.start_ts == 1060 and trimmed.sched_steps.tolist() == [NO_HOLD, 140, NO_HOLD]
    still = TripObservations(np.array([0, 30, 60]), np.array([0.0, 1.0, 2.0]), np.array([NO_HOLD]))
    assert trim_terminal_waits([still]) == []


def test_soft_holds_forward_matches_reference() -> None:
    pytest.importorskip("torch")
    from dataclasses import replace

    from aaata_gtfs.model.forward import ForwardModel, Parameters

    layout = tiny_layout()
    params = replace(queued_params(layout, 3), crawl_probs=np.array([0.6, 0.3, 0.1]), p_hold=np.array([0.7, 0.4]))
    chain = ReferenceChain(layout, params)
    # Some early buses leave the timepoint without holding.
    sched = [NO_HOLD, 400]
    rng = np.random.default_rng(3)
    paths = [chain.simulate(60, sched, rng, start=State("move", 4)) for _ in range(200)]
    held = sum(any(s.kind == "hold" for s in p) for p in paths)
    passed = sum(any(s.kind == "move" and s.index > 6 for s in p) for p in paths)
    assert held > 0 and passed > 0
    trips = simulate_trips(chain, 4, np.random.default_rng(4), cadence=(3, 8), first_hold_s=(0, 19), timepoints=(1,),
                           max_steps=400, linger=20)
    expected = [chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips]
    theta = Parameters(layout, n_phases=3, queue=True, crawl=True, soft_holds=True).set_from(params)
    got = ForwardModel(layout).log_likelihood(theta, make_batch(trips))
    np.testing.assert_allclose(got.detach().numpy(), expected, rtol=1e-9)
    got.sum().backward()
    assert theta.hold_logit.grad is not None and theta.hold_logit.grad.abs().sum() > 0
    assert theta.to_params().p_hold == pytest.approx([0.7, 0.4])


def test_trim_terminal_waits_near_the_end() -> None:
    from aaata_gtfs.model.data import trim_terminal_waits

    # Laying over ~150 ft short of the end, drifting more than 25 ft.
    trip = TripObservations(np.array([0, 30, 60, 90, 120]), np.array([0.0, 400.0, 850.0, 890.0, 860.0]),
                            np.array([NO_HOLD]))
    assert len(trim_terminal_waits([trip])[0].steps) == 5
    (trimmed,) = trim_terminal_waits([trip], end_ft=1000.0)
    assert trimmed.dist_ft.tolist() == [0.0, 400.0, 850.0]


def test_segments_only_forward_matches_reference() -> None:
    pytest.importorskip("torch")
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    full = tiny_layout()
    trips = simulated_trips(full, 7, 4, seed=8)
    layout, trips = segments_only(full, trips)
    assert not layout.elements and layout.n_segments == full.n_segments
    np.testing.assert_array_equal(layout.segment_of_cell(), full.segment_of_cell())
    dest, arrival = layout.moves()
    assert (arrival < 0).all() and (dest[:-1] == np.minimum(np.arange(full.n_cells - 1)[:, None]
                                                            + np.arange(full.max_advance + 1), full.end_cell)).all()
    for params in (default_params(layout, n_phases=3, seed=7), queued_params(layout, 7)):
        chain = ReferenceChain(layout, params)
        assert {s.kind for s in chain.states} == {"move", "queue"}
        expected = [chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips]
        theta = Parameters(layout, n_phases=3, queue=params.queue_entry is not None).set_from(params)
        got = ForwardModel(layout).log_likelihood(theta, make_batch(trips))
        np.testing.assert_allclose(got.detach().numpy(), expected, rtol=1e-9)
        # Forecasts run too (no elements to wait at).
        fc = ForwardModel(layout).forecast(theta, make_batch(trips), [0, 30])
        np.testing.assert_allclose(fc.probs.sum(-1), 1.0)


def test_segment_summary_and_observed_segments(tmp_path) -> None:
    from dataclasses import replace

    from aaata_gtfs.model.chain import FTPS_PER_MPH
    from aaata_gtfs.model.summary import (
        element_summary, load_fit, observed_segments, parse_fit_log, segment_bounds_ft, segment_summary,
    )

    layout = tiny_layout()  # stops at cells 0 and 6, a light at 12, end cell 19
    starts, ends = segment_bounds_ft(layout)
    np.testing.assert_allclose(starts, [0, 0, 150, 300])  # segment 0 is empty (a stop in cell 0)
    np.testing.assert_allclose(ends, [0, 150, 300, 475])
    params = default_params(layout, n_phases=3)
    move = np.tile([0.0, 0.5, 0.5], (layout.n_segments, 1))  # 1.5 cells per step
    params = replace(params, move_probs=move)
    seg = segment_summary(params, layout)
    elements = element_summary(params, layout)
    assert [e.segment for e in elements] == [1, 2, 3] and elements[0].delay_s == 0.0
    np.testing.assert_allclose(seg.moving_mph, 1.5 * 25 / FTPS_PER_MPH)
    np.testing.assert_allclose(seg.time_s[1:], [6 / 1.5, 6 / 1.5 + elements[1].delay_s, 7 / 1.5 + elements[2].delay_s])
    # A queue entered with a and left with r per step slows a bus to a share r / (a + r).
    queued = segment_summary(replace(params, queue_entry=np.full(layout.n_segments, 0.1), queue_exit=0.3), layout)
    np.testing.assert_allclose(queued.time_s - queued.element_delay_s, (seg.time_s - seg.element_delay_s) * 0.4 / 0.3)
    np.testing.assert_allclose(queued.queue_share[1:], 0.25)

    # A bus at 10 ft/s, pinged every 7 s, crosses each segment in its length / 10.
    steps = np.arange(0, 45, 7)
    trip = TripObservations(steps, 10.0 * steps, np.array([NO_HOLD, NO_HOLD]))
    obs = observed_segments(layout, [trip])
    np.testing.assert_allclose(obs.mean_time_s[1:3], [15.0, 15.0])
    assert obs.n_trips.tolist() == [0, 1, 1, 0]  # the trip ends before the last segment's end

    # Saved fits and their logs read back.
    path = tmp_path / "fit.npz"
    arrays: dict[str, np.ndarray] = {f"fitted_{k}": np.asarray(v) for k, v in vars(params).items() if v is not None}
    arrays |= {"layout_key": np.array("k"), "command": np.array("fit_shape.py --cell-ft 12.5 --trim-terminals"),
               "train_trip_id": np.array(["a", "b"]), "test_trip_id": np.array(["c"])}
    np.savez(path, allow_pickle=False, **arrays)
    fit = load_fit(path)
    assert fit.params.sigma_ft == params.sigma_ft and fit.cell_ft == 12.5 and fit.trim_terminals
    assert not fit.segments_only and (fit.n_train, fit.n_test) == (2, 1) and fit.max_advance == 2
    path.with_suffix(".log").write_text(
        "mean log-likelihood per observation   train   held-out\n"
        "  start                               -10.308  -10.326\n"
        "  fitted                               -7.363   -7.621\n"
        " h (s)      n                    fitted                     start            constant speed\n"
        "     60   1415      621 (0.64)     491      867 (0.40)     746      630 ( nan)     630\n")
    scores = parse_fit_log(path.with_suffix(".log"))
    assert (scores.train_ll, scores.test_ll, scores.start_test_ll) == (-7.363, -7.621, -10.326)
    assert scores.crps_ft == {60: 491.0} and scores.constant_crps_ft == {60: 630.0}


@pytest.mark.parametrize("kinds,holds", [(("stop",), True), (("stop",), False), (("light",), True)])
def test_keep_elements_forward_matches_reference(kinds, holds) -> None:
    pytest.importorskip("torch")
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    full = tiny_layout()
    layout, trips = keep_elements(full, simulated_trips(full, 7, 4, seed=8), kinds, holds)
    assert {e.kind for e in layout.elements} == set(kinds) and layout.n_segments == full.n_segments
    np.testing.assert_array_equal(layout.segment_of_cell(), full.segment_of_cell())
    assert all(len(t.sched_steps) == len(layout.stops) for t in trips)
    assert holds or all((t.sched_steps == NO_HOLD).all() for t in trips)
    params = queued_params(layout, 7)
    chain = ReferenceChain(layout, params)
    expected = [chain.log_likelihood(t.steps, t.dist_ft, t.sched_steps) for t in trips]
    theta = Parameters(layout, n_phases=3, queue=True).set_from(params)
    got = ForwardModel(layout).log_likelihood(theta, make_batch(trips))
    np.testing.assert_allclose(got.detach().numpy(), expected, rtol=1e-9)
