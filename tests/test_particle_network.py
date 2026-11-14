"""The particle model's parameters shared through the street network (`aaata_gtfs.model.particle.network`).

1. Layouts with segment boundaries: the speed segments, and the filters'
   step and ancestor weights against the simulator / Monte Carlo with a
   boundary inside a light's approach.
2. Layouts on a network: boundaries where a shape's parameter group
   changes, rows shared between routes.
3. Gather / scatter: round trips, and scatter is gather's adjoint.
4. The M-step on shared rows: with disjoint rows it is each shape's own
   M-step (the scalars pooled); with one shape and identity rows the network
   SAEM is `saem` exactly; complete-data statistics of two simulated shapes
   sharing a stretch, summed, recover the shared truth.

Run with `JAX_PLATFORMS=cpu`.
"""

import json
from typing import Any
from dataclasses import fields, replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from aaata_gtfs.model.network import NetworkRows  # noqa: E402
from aaata_gtfs.model.particle.data import ParticleTrip, TripBatch, batch_of  # noqa: E402
from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout  # noqa: E402
from aaata_gtfs.model.particle.model import ParticleModel, State  # noqa: E402
from aaata_gtfs.model.particle.network import (  # noqa: E402
    NetworkFamily, SharedLayout, add_stats, gather, network_saem, particle_network_layouts, scatter,
    shared_from_shapes, shared_sizes,
)
from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params  # noqa: E402
from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig, saem  # noqa: E402
from aaata_gtfs.model.particle.simulate import AT, episode_departures, observe, simulate_path  # noqa: E402
from aaata_gtfs.model.particle.stats import SuffStats, m_step, path_statistics  # noqa: E402
from aaata_gtfs.model.particle.tables import ModelTables  # noqa: E402
from tests.test_particle import (  # noqa: E402
    TINY_EDGES, ancestor_weight_failures, compare_with_simulator, tiny_params, tiny_playout, tiny_sched, tiny_trips,
)

# ------------------------------------------------------------------ 1. boundaries


def bounded_playout() -> ParticleLayout:
    """The tiny layout with boundaries at 150 ft (before the stop at 250) and
    400 ft (on the light's approach): seven speed segments."""
    return replace(tiny_playout(), boundaries=(150.0, 400.0))


def bounded_params() -> ParticleParams:
    """Very different speeds either side of each boundary."""
    p = tiny_params()
    return replace(p, seg_mu=np.log([20.0, 30.0, 10.0, 15.0, 35.0, 18.0, 22.0]),
                   seg_sigma=np.array([0.3, 0.3, 0.3, 0.3, 0.4, 0.25, 0.35]),
                   seg_queue=np.array([0.04, 0.02, 0.08, 0.04, 0.01, 0.04, 0.04]))


def test_layout_boundaries() -> None:
    layout = bounded_playout()
    assert layout.n_segments == 7 and layout.n_element_segments == 5
    assert layout.segment_starts_ft().tolist() == [0.0, 0.0, 150.0, 250.0, 400.0, 520.0, 700.0]
    assert layout.segment_lengths_ft().sum() == pytest.approx(900.0)
    assert [layout.segment_of(x) for x in (0.0, 100.0, 150.0, 300.0, 450.0, 600.0, 800.0)] == [1, 1, 2, 3, 4, 5, 6]
    assert layout.element_segment_of(450.0) == 2
    assert ParticleLayout.from_dict(json.loads(json.dumps(layout.to_dict()))) == layout
    with pytest.raises(ValueError):
        replace(tiny_playout(), boundaries=(250.0,))  # at an element
    with pytest.raises(ValueError):
        replace(tiny_playout(), boundaries=(400.0, 150.0))
    tables = ModelTables.build(layout, bounded_params())
    x, k = np.array([100.0, 300.0, 450.0, 450.0]), np.array([1, 2, 2, 3])  # the last: red served at 450
    assert tables.law(x, k).tolist() == [1, 3, 4, 4]


@pytest.mark.parametrize("start_x", [None, 330.0])
def test_step_matches_simulator_with_boundaries(start_x: float | None) -> None:
    compare_with_simulator(bounded_playout(), bounded_params(), np.array([10, 30, 75]), start_x, (8, 25, 45, 70),
                           np.unique(np.concatenate([TINY_EDGES, [150, 151, 399, 400, 401]])))


def test_ancestor_weights_with_a_boundary() -> None:
    """A boundary at 280 ft on the light's approach: particles either side of
    it (250, 270 / 290) step with different laws."""
    layout = replace(tiny_playout(), boundaries=(280.0,))
    p = replace(tiny_params(), seg_mu=np.log([20.0, 30.0, 30.0, 45.0, 18.0, 22.0]),
                seg_sigma=np.array([0.3, 0.5, 0.5, 0.4, 0.25, 0.35]), seg_queue=np.full(6, 0.04))
    assert ancestor_weight_failures(ParticleModel.build(layout, p)) == []


# ------------------------------------------------------------------ 2. layouts on a network


def test_network_layouts_cut_segments_at_group_changes() -> None:
    from tests.test_network import two_route_network

    net = two_route_network()
    rows, layouts = particle_network_layouts(net)
    la, lb = layouts["static:v:A"], layouts["static:v:B"]
    for sl in (la, lb):
        lay = sl.layout
        assert len(sl.segment_row) == lay.n_segments
        assert len(sl.light_row) == len(lay.lights) == 1 and len(sl.stop_row) == len(lay.stops)
        assert all(np.abs(lay.positions() - b).min() >= 25 for b in lay.boundaries)
    # Route 1 has boundaries where route 2 joins (~500 ft) and leaves (~1,500 ft).
    assert len(la.layout.boundaries) == 2
    assert la.layout.boundaries[0] == pytest.approx(500, abs=30)
    assert la.layout.boundaries[1] == pytest.approx(1500, abs=30)
    # The stretches they share (500–800, 800–1,200, 1,200–1,500 ft on route 1) have the same rows.
    starts_a = la.layout.segment_starts_ft()
    rows_a = {round(float(s)): int(r) for s, r in zip(starts_a, la.segment_row)}
    shared = set(la.segment_row.tolist()) & set(lb.segment_row.tolist())
    assert len(shared) == 3, (rows_a, lb.segment_row)
    assert la.light_row[0] == lb.light_row[0]
    s1 = [sl.stop_row[[e.ref for e in sl.layout.stops].index("s1")] for sl in (la, lb)]
    assert s1[0] != s1[1] and rows.stops[s1[0]][0] == rows.stops[s1[1]][0]


# ------------------------------------------------------------------ 3. gather / scatter


def two_shapes() -> tuple[NetworkRows, SharedLayout, SharedLayout, ParticleParams]:
    """Two shapes over one 900 ft stretch (four groups: 0–250, 250–520,
    520–700, 700–900), sharing the light at 520; route "A" has the tiny
    layout's stops, route "B" only the first and the stop at 700 (its
    stretch has a boundary at 250, where A's stop is). Shared truth."""
    a = tiny_playout()
    b = ParticleLayout("B", 900.0, (ParticleElement("stop", 0.0, "s0", 1), ParticleElement("light", 520.0, "1"),
                                    ParticleElement("stop", 700.0, "s2", 2)), (250.0,))
    rows = NetworkRows(4, np.array([250.0, 270.0, 180.0, 200.0]), (99,), ((1, "A"), (1, "B"), (2, "A"), (3, "A"),
                                                                            (3, "B")))
    # A: segments [before 0, 0–250, 250–520, 520–700, 700–900]; stops s0, s1, s2 → (1, A), (2, A), (3, A).
    sa = SharedLayout(a, "A", np.array([0, 0, 1, 2, 3]), np.array([0]), np.array([0, 2, 3]))
    # B: speed segments [before 0, 0–250, 250–520, 520–700, 700–900]; stops s0, s2 → (1, B), (3, B).
    sb = SharedLayout(b, "B", np.array([0, 0, 1, 2, 3]), np.array([0]), np.array([1, 4]))
    t = tiny_params()
    truth = replace(t, seg_mu=np.log([15.0, 25.0, 18.0, 22.0]), seg_sigma=np.array([0.3, 0.4, 0.25, 0.35]),
                    seg_queue=np.full(4, 0.04), p_stop=np.array([0.5, 0.2, 0.6, 0.4, 0.8]),
                    dwell_mu=np.log([10.0, 10.0, 12.0, 8.0, 20.0]), dwell_sigma=np.array([0.5, 0.5, 0.4, 0.6, 0.4]),
                    p_hold=np.array([0.5, 0.5, 0.7, 0.3, 0.1]))
    return rows, sa, sb, truth


def test_gather_scatter_round_trip() -> None:
    rows, sa, sb, truth = two_shapes()
    pa, pb = gather(truth, sa), gather(truth, sb)
    assert len(pa.seg_mu) == sa.layout.n_segments and len(pb.p_stop) == len(sb.layout.stops)
    assert pa.seg_mu[2] == truth.seg_mu[1] == pb.seg_mu[2] and pa.p_red[0] == pb.p_red[0]
    assert pa.p_stop.tolist() == truth.p_stop[[0, 2, 3]].tolist()
    # Every row is on some shape, so shared values back from the shapes' are the truth.
    back = shared_from_shapes([pa, pb], [sa, sb], rows)
    for f in fields(truth):
        assert close(getattr(back, f.name), getattr(truth, f.name)), f.name
    # Scatter is gather's adjoint: Σ_rows scatter(s) θ = Σ_parts s gather(θ).
    rng = np.random.default_rng(3)
    st = SuffStats(**{f.name: rng.random(np.shape(getattr(m_stats_zero(sa), f.name))) for f in fields(SuffStats)})
    sc = scatter(st, sa, shared_sizes(rows))
    for name, param in (("seg_sum", "seg_mu"), ("light_reds", "p_red"), ("stop_dwells", "p_stop")):
        lhs = float(getattr(sc, name) @ getattr(truth, param))
        rhs = float(getattr(st, name) @ getattr(pa, param))
        assert lhs == pytest.approx(rhs), name
    assert float(sc.obs_sumsq) == float(st.obs_sumsq)
    # The step law's cells ([segments, 1 + K, ...]) go to their segments' rows (acceleration: [rows, K]).
    assert sc.acc_sum.shape == (shared_sizes(rows)[0], 2)
    assert np.allclose(sc.acc_sum.T @ truth.seg_mu, st.acc_sum.T @ pa.seg_mu)


def close(a: Any, b: Any) -> bool:
    """`np.allclose`, with optional parameters that are off (None) on both sides equal."""
    return (a is None and b is None) or (a is not None and b is not None and bool(np.allclose(a, b)))


def m_stats_zero(sl: SharedLayout) -> SuffStats:
    """Zero statistics sized for a shape."""
    s, i, j = sl.layout.n_segments, len(sl.layout.lights), len(sl.layout.stops)
    # The step law's cells: [segments, 1 + K, time-of-day bins, regimes], with acceleration (K = 2) here.
    size = {"seg": (s,), "light": (i,), "q": (i,), "w": (i,), "qw": (i,), "stop": (j,), "step": (s, 3, 1, 1),
            "regime": (s,)}
    out: dict[str, np.ndarray] = {}
    for f in fields(SuffStats):
        prefix = f.name.split("_")[0]
        out[f.name] = np.zeros(size[prefix]) if prefix in size else np.zeros(())
    return SuffStats(**out)


# ------------------------------------------------------------------ 4. the M-step on shared rows


def simulated_statistics(layout: ParticleLayout, p: ParticleParams, n: int, seed: int
                         ) -> tuple[SuffStats, list[ParticleTrip]]:
    """Complete-data statistics of `n` simulated trips' true paths (pings every 5–10 s)."""
    rng = np.random.default_rng(seed)
    paths, trips = [], []
    for _ in range(n):
        sched = tiny_sched(rng)[: len(layout.stops)]
        path = simulate_path(layout, p, sched, rng, linger=20)
        steps = np.array([0] + list(np.cumsum(rng.integers(5, 11, 200))))
        steps = steps[steps <= path.n_steps]
        trips.append(ParticleTrip(steps, observe(path, steps, p, layout.length_ft, rng), sched,
                                  np.zeros(len(sched), dtype=bool)))
        paths.append(path)
    batch: TripBatch = batch_of(trips)
    t1 = batch.n_steps + 1

    def padded(a: np.ndarray) -> np.ndarray:
        return np.concatenate([a[:t1], np.repeat(a[-1:], max(t1 - len(a), 0))])

    cols = {f: np.stack([padded(np.asarray(getattr(path, f))) for path in paths], 1)
            for f in ("x", "k", "mode", "kind", "entry")}
    dep = np.stack([episode_departures(cols["mode"][:, b], cols["k"][:, b], cols["entry"][:, b])
                    for b in range(n)], 1)
    censored = (cols["mode"] == AT) & (dep >= batch.last[None])
    state = State(jax.numpy.asarray(cols["x"]),
                  *(jax.numpy.asarray(cols[f], dtype=np.int32) for f in ("k", "mode", "kind", "entry")),
                  still=jax.numpy.ones(cols["x"].shape, dtype=bool))
    st = path_statistics(ModelTables.build(layout, p), state, batch, dep, censored, rng)
    return st, trips


def test_statistics_stay_finite_when_steps_underflow() -> None:
    """With absurdly wide step laws some steps are too short to change x in float64;
    their log length is drawn below the float spacing, never log(0) (E026's NaN)."""
    _, sa, _, truth = two_shapes()
    p = gather(truth, sa)
    p = replace(p, seg_mu=np.full_like(p.seg_mu, -30.0), seg_sigma=np.full_like(p.seg_sigma, 25.0))
    st, _ = simulated_statistics(sa.layout, p, 5, 3)
    for name in ("seg_sum", "seg_sumsq"):
        assert np.isfinite(getattr(st, name)).all(), name
    assert np.isfinite(m_step(st).seg_mu).all()


def test_disjoint_rows_give_each_shapes_own_m_step() -> None:
    _, sa, sb, truth = two_shapes()
    pa, pb = gather(truth, sa), gather(truth, sb)
    st_a, _ = simulated_statistics(sa.layout, pa, 20, 1)
    st_b, _ = simulated_statistics(sb.layout, pb, 20, 2)
    # Disjoint rows: each shape's parts get rows of their own.
    na, la, ja = sa.layout.n_segments, len(sa.layout.lights), len(sa.layout.stops)
    nb, lb, jb = sb.layout.n_segments, len(sb.layout.lights), len(sb.layout.stops)
    da = SharedLayout(sa.layout, "A", np.arange(na), np.arange(la), np.arange(ja))
    db = SharedLayout(sb.layout, "B", na + np.arange(nb), la + np.arange(lb), ja + np.arange(jb))
    sizes = (na + nb, la + lb, ja + jb)
    shared = m_step(add_stats(scatter(st_a, da, sizes), scatter(st_b, db, sizes)))
    for sl, st in ((da, st_a), (db, st_b)):
        own, mine = m_step(st), gather(shared, sl)
        for name in ("seg_mu", "seg_sigma", "seg_queue", "p_red", "red_log_mean", "red_q_log_mean", "p_stop",
                     "dwell_mu", "dwell_sigma", "p_hold"):
            assert np.allclose(getattr(own, name), getattr(mine, name)), name
    # The scalars are shared: the M-step of the two shapes' statistics added.
    pooled = m_step(SuffStats(**{f.name: (np.asarray(getattr(st_a, f.name)) + np.asarray(getattr(st_b, f.name))
                                          if np.ndim(getattr(st_a, f.name)) == 0
                                          else np.zeros((0, 1, 1, 1) if f.name.startswith("step_cell") else 0))
                                 for f in fields(SuffStats)}))
    for name in ("queue_exit", "sigma_ft", "outlier"):
        assert getattr(shared, name) == pytest.approx(getattr(pooled, name)), name


def test_fixed_sigma_holds_sigma_and_fits_the_rest() -> None:
    _, sa, _, truth = two_shapes()
    st, _ = simulated_statistics(sa.layout, gather(truth, sa), 20, 1)
    free, held = m_step(st), m_step(st, fixed_sigma_ft=45.0)
    assert held.sigma_ft == 45.0 and free.sigma_ft != 45.0
    for f in fields(ParticleParams):
        if f.name != "sigma_ft":
            assert close(getattr(free, f.name), getattr(held, f.name)), f.name
    assert ParticleFamily(sa.layout, fixed_sigma_ft=45.0).m_step(st).sigma_ft == 45.0


def test_one_shape_network_saem_is_saem() -> None:
    layout = tiny_playout()
    batch = batch_of(tiny_trips(40, seed=21))  # the SAEM test's (it reuses the compiled filters)
    config = SaemConfig(30, 3, 2)
    init = uninformed_params(layout)
    ref = saem(ParticleFamily(layout), init, batch, config, 22)
    sl = SharedLayout(layout, "A", np.arange(layout.n_segments), np.arange(len(layout.lights)),
                      np.arange(len(layout.stops)))
    rows = NetworkRows(layout.n_segments, layout.segment_lengths_ft(), (0,), tuple((j, "A") for j in range(3)))
    net = network_saem(NetworkFamily((sl,), rows), init, [batch], config, 22)
    for a, b in zip(ref.trace, net.trace):
        for f in fields(a):
            assert np.array_equal(getattr(a, f.name), getattr(b, f.name)), f.name
    assert np.array_equal(np.asarray(ref.path.x), np.asarray(net.paths[0].x))


def test_summed_statistics_recover_the_shared_truth() -> None:
    """Two shapes driving the same stretch with different stops: the summed
    statistics give the shared rows' truth, and the shared light's estimate
    pools both shapes' approaches."""
    rows, sa, sb, truth = two_shapes()
    st_a, _ = simulated_statistics(sa.layout, gather(truth, sa), 150, 5)
    st_b, _ = simulated_statistics(sb.layout, gather(truth, sb), 150, 6)
    sizes = shared_sizes(rows)
    sc_a, sc_b = scatter(st_a, sa, sizes), scatter(st_b, sb, sizes)
    total = add_stats(sc_a, sc_b)
    fit = m_step(total)
    assert total.light_arrivals[0] == pytest.approx(float(st_a.light_arrivals[0] + st_b.light_arrivals[0]))
    assert (sc_a.seg_n[1:] > 0).all() and (sc_b.seg_n[1:] > 0).all()  # both drive every group
    assert np.abs(np.exp(fit.seg_mu) / np.exp(truth.seg_mu) - 1).max() < 0.05, np.exp(fit.seg_mu)
    assert np.abs(fit.seg_sigma - truth.seg_sigma).max() < 0.05
    assert abs(fit.p_red[0] - truth.p_red[0]) < 0.08
    assert abs(fit.red_q_log_mean[0] - truth.red_q_log_mean[0]) < 0.25
    # (Trips start at the first stop, so its rows, 0 and 1, aren't learnt.)
    assert np.abs(fit.p_stop[2:] - truth.p_stop[2:]).max() < 0.1, fit.p_stop
    assert abs(fit.sigma_ft - truth.sigma_ft) < 1.0
    # Per shape, the light is estimated from half the approaches.
    assert total.light_arrivals[0] > 1.5 * max(st_a.light_arrivals[0], st_b.light_arrivals[0])


def test_observed_group_speeds() -> None:
    """A trip at 20 ft/s on A and one at 45 ft/s on B, each over the whole stretch: each group's
    starting speed is the two shapes' distance over their time on it."""
    from aaata_gtfs.model.particle.network import observed_group_speeds, observed_start

    rows, sa, sb, _ = two_shapes()
    steps = np.arange(0, 46, 5)
    trip_a = ParticleTrip(steps, 20.0 * steps, np.zeros(3, dtype=int), np.zeros(3, dtype=bool))
    trip_b = ParticleTrip(steps[:5], 45.0 * steps[:5], np.zeros(2, dtype=int), np.zeros(2, dtype=bool))
    v = observed_group_speeds([(sa, [trip_a]), (sb, [trip_b])], rows.n_groups, prior_s=0.0)
    assert v == pytest.approx(np.full(4, 2 / (1 / 20 + 1 / 45)))
    p = observed_start(uninformed_params(sa.layout), np.full(5, 30.0))
    assert np.exp(p.seg_mu + p.seg_sigma**2 / 2) == pytest.approx(np.full(5, 30.0))
