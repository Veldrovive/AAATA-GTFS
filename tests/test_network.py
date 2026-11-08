"""The street network shared by routes (model.network): synthetic streets and the fixture's shapes."""

from collections.abc import Sequence

import numpy as np
import pytest
from sqlmodel import Session

from aaata_gtfs.geometry import ShapeGeometry, ShapeStop
from aaata_gtfs.model.network import Network, NetworkShape, NetworkSettings, build_network, static_shapes, stop_node_counts
from aaata_gtfs.osm import Signal
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs

FT_PER_DEG_LAT = 364_000.0
LAT0, LON0 = 42.28, -83.74
FT_PER_DEG_LON = FT_PER_DEG_LAT * 0.74


def point(east_ft: float, north_ft: float = 0.0) -> tuple[float, float]:
    return LAT0 + north_ft / FT_PER_DEG_LAT, LON0 + east_ft / FT_PER_DEG_LON


def stop(stop_id: str, east_ft: float, north_ft: float = 0.0, seq: int = 1) -> ShapeStop:
    lat, lon = point(east_ft, north_ft)
    return ShapeStop(stop_id, stop_id, None, lat, lon, seq)


def shape(name: str, route: str, xy: list[tuple[float, float]], stops: Sequence[ShapeStop] = (), trips: int = 10) -> NetworkShape:
    # Vertices every 100 ft, so stops can sit on one.
    pts: list[tuple[float, float]] = []
    for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
        n = max(int(np.hypot(x1 - x0, y1 - y0) // 100), 1)
        pts += [point(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n)]
    pts.append(point(*xy[-1]))
    return NetworkShape(ShapeGeometry(f"static:v:{name}", route, pts, stops), route, name, trips)


def check_paths(net: Network) -> None:
    for path in net.paths.values():
        assert all(edge in net.edges for edge in path.edges)
        assert np.all(np.diff(path.dist_ft) >= 0)


def shared_edges(net: Network) -> list[tuple[int, int]]:
    return [k for k, e in net.edges.items() if len(e.routes) > 1]


def test_shared_street_merges() -> None:
    a = shape("A", "1", [(0, 0), (2000, 0)])
    b = shape("B", "2", [(500, -1000), (500, 0), (1500, 0), (1500, 1000)])
    net = build_network([a, b])
    check_paths(net)
    edge_ft = np.array([e.length_ft for e in net.edges.values()])
    assert np.median(edge_ft) == pytest.approx(25.0, abs=0.5)
    assert edge_ft.max() < 50
    shared = sum(net.edges[k].length_ft for k in shared_edges(net))
    assert 900 <= shared <= 1050  # the 1,000 ft both drive
    assert sum(net.is_junction(n.id) for n in net.nodes) == 2  # B joins, then leaves
    assert len(net.nodes) < (2000 + 2000 + 1000) / 25 + 10  # nothing laid twice


def test_directions_and_cross_streets_stay_apart() -> None:
    east = shape("E", "1", [(0, 0), (2000, 0)])
    west = shape("W", "2", [(2000, 5), (0, 5)])
    north = shape("N", "3", [(1000, -1000), (1000, 1000)])
    net = build_network([east, west, north])
    check_paths(net)
    assert shared_edges(net) == []


def test_match_tolerance() -> None:
    a = shape("A", "1", [(0, 0), (2000, 0)], trips=20)
    near = shape("B", "2", [(0, 10), (2000, 10)])  # drawn 10 ft off
    far = shape("C", "3", [(0, 60), (2000, 60)])  # a parallel street
    net = build_network([a, near, far], settings=NetworkSettings(match_ft=30))
    check_paths(net)
    routes = {r for k in shared_edges(net) for r in net.edges[k].routes}
    assert routes == {"1", "2"}
    assert net.paths["static:v:B"].offset_ft.max() <= 12


def test_stops_and_lights_are_shared_nodes() -> None:
    a = shape("A", "1", [(0, 0), (2000, 0)], [stop("s0", 0), stop("s1", 800, seq=2), stop("s2", 2000, seq=3)])
    b = shape("B", "2", [(500, -1000), (500, 0), (1500, 0), (1500, 1000)],
              [stop("t0", 500, -1000), stop("s1", 800, seq=2), stop("t2", 1500, 1000, seq=3)])
    lat, lon = point(1200, 20)
    net = build_network([a, b], [Signal(7, lat, lon, "intersection", {})])
    check_paths(net)
    assert stop_node_counts(net)["s1"] == 1
    s1 = [n.id for n in net.nodes if n.stop_id == "s1"]
    light_nodes: set[int] = set()
    for path in net.paths.values():
        assert s1[0] in [path.nodes[s.index] for s in path.stops]
        lights = [path.nodes[i] for i in path.lights]
        assert len(lights) == 1 and net.nodes[lights[0]].light == (7,)
        light_nodes.add(lights[0])
    assert {n.id for n in net.nodes if n.light} == light_nodes and len(light_nodes) == 1
    # The stop is where it should be along A.
    path = net.paths["static:v:A"]
    i = next(s.index for s in path.stops if s.stop_id == "s1")
    assert path.dist_ft[i] == pytest.approx(800, abs=13)


def test_runs_cover_every_edge_once() -> None:
    a = shape("A", "1", [(0, 0), (2000, 0)])
    b = shape("B", "2", [(500, -1000), (500, 0), (1500, 0), (1500, 1000)])
    net = build_network([a, b])
    runs = net.runs()
    covered = [e for run in runs for e in zip(run[:-1], run[1:])]
    assert sorted(covered) == sorted(net.edges)
    assert len(runs) == 5  # A before, shared, A after; B before, B after


def test_fixture_shapes(static_session: Session, static: StaticGtfs, tmp_path) -> None:
    resolver = GeometryResolver(static_session, static, tmp_path)
    version = static.latest_version()
    assert version is not None
    shapes = static_shapes(static, resolver, version)
    assert {s.route_id for s in shapes} == {"4", "22"}
    net = build_network(shapes)
    check_paths(net)
    edge_ft = np.array([e.length_ft for e in net.edges.values()])
    assert np.median(edge_ft) == pytest.approx(25.0, abs=0.5)
    for path in net.paths.values():
        assert path.offset_ft.max() < 2 * net.settings.match_ft
        assert path.dist_ft[-1] == pytest.approx(path.length_ft, abs=net.settings.node_ft)
        assert not path.dropped_stops


def test_chevrons_point_along_the_line() -> None:
    from aaata_gtfs.visualization.network_map import chevrons

    east = np.array([[0.0, 0.0], [1000.0, 0.0]])
    heads = chevrons(east, spacing_ft=250, length_ft=20, half_width_ft=10)
    assert len(heads) == 4
    for left, tip, right in heads:
        assert tip[0] > left[0] and tip[0] > right[0]  # points east
        assert left[1] == pytest.approx(10) and right[1] == pytest.approx(-10)
    assert chevrons(east[::-1], spacing_ft=250)[0][1][0] < chevrons(east[::-1], spacing_ft=250)[0][0][0]  # west
    assert len(chevrons(np.array([[0.0, 0.0], [100.0, 0.0]]), spacing_ft=250)) == 1


def test_shape_driving_a_stretch_twice_reuses_its_nodes() -> None:
    # East to 1,300 ft, back to 1,000, then east again over the same 300 ft and on.
    loop = shape("L", "1", [(0, 0), (1300, 0), (1000, 2), (2000, 0)])
    other = shape("O", "2", [(0, 5), (2000, 5)], trips=1)  # built after, on the same street
    net = build_network([loop, other])
    check_paths(net)
    east = [n for n in net.nodes if np.cos(n.heading) > 0.9]
    xy = np.array([[n.x, n.y] for n in east])
    close = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(close, np.inf)
    assert close.min() > 15  # no second chain laid over the first
    path = net.paths["static:v:L"]
    assert np.diff(path.dist_ft).max() < 3 * net.settings.node_ft
    # The other shape follows the one eastbound chain from end to end.
    assert net.shared_fraction(net.paths["static:v:O"]) > 0.95


def two_route_network() -> Network:
    # Route 1 east along the street; route 2 joins at 500 ft and leaves at 1,500 ft.
    # Both serve s1 at 800 ft; a light at 1,200 ft.
    a = shape("A", "1", [(0, 0), (2000, 0)], [stop("s0", 0), stop("s1", 800, seq=2), stop("s2", 2000, seq=3)])
    b = shape("B", "2", [(500, -1000), (500, 0), (1500, 0), (1500, 1000)],
              [stop("t0", 500, -1000), stop("s1", 800, seq=2), stop("t2", 1500, 1000, seq=3)])
    lat, lon = point(1200, 20)
    return build_network([a, b], [Signal(7, lat, lon, "intersection", {})])


def test_network_layouts_share_rows() -> None:
    from aaata_gtfs.model.network import network_layouts

    net = two_route_network()
    rows, layouts = network_layouts(net)
    la, lb = layouts["static:v:A"], layouts["static:v:B"]
    for nl in (la, lb):
        assert len(nl.segment_group) == nl.layout.n_segments
        assert len(nl.light_row) == len(nl.layout.lights) == 1
        assert len(nl.stop_row) == len(nl.layout.stops)
        assert np.all(np.diff(nl.layout.segment_of_cell()) >= 0)
    assert la.light_row[0] == lb.light_row[0]  # one light, shared
    shared = set(la.segment_group) & set(lb.segment_group)
    assert len(shared) >= 2  # the stretches either side of s1 and the light
    # s1 is one node, but stop parameters are per route.
    s1_a = la.stop_row[[e.ref for e in la.layout.stops].index("s1")]
    s1_b = lb.stop_row[[e.ref for e in lb.layout.stops].index("s1")]
    assert s1_a != s1_b and rows.stops[s1_a][0] == rows.stops[s1_b][0]
    assert {rows.stops[s1_a][1], rows.stops[s1_b][1]} == {"1", "2"}


def test_parameter_groups_split_long_stretches() -> None:
    from aaata_gtfs.model.network import parameter_groups

    net = build_network([shape("A", "1", [(0, 0), (3000, 0)])])
    _, whole = parameter_groups(net)
    _, pieces = parameter_groups(net, max_ft=1100)  # the street is ~3,006 ft
    assert len(whole) == 1 and len(pieces) == 3
    assert pieces.sum() == pytest.approx(whole.sum())


def test_layout_view_matches_per_shape_parameters() -> None:
    torch = pytest.importorskip("torch")
    from aaata_gtfs.model.chain import ReferenceChain, default_params
    from aaata_gtfs.model.data import make_batch
    from aaata_gtfs.model.forward import ForwardModel, parameters_for
    from aaata_gtfs.model.network import network_layouts
    from aaata_gtfs.model.network_params import NetworkParameters
    from aaata_gtfs.model.simulate import simulate_trips

    net = two_route_network()
    rows, layouts = network_layouts(net)
    params = NetworkParameters(rows, max_advance=3)
    starts = []
    for k, nl in enumerate(layouts.values()):
        mp = default_params(nl.layout, seed=k)
        mp = ModelParams_with(mp, nl.layout)
        starts.append((nl, mp, 1.0))
    params.set_from_layouts(starts)
    for nl in layouts.values():
        view = params.view(nl)
        mp = view.to_params()
        trips = simulate_trips(ReferenceChain(nl.layout, mp), 3, np.random.default_rng(1))
        model = ForwardModel(nl.layout)
        batch = make_batch(trips)
        ll_view = model.log_likelihood(view, batch).sum()
        ll_shape = model.log_likelihood(parameters_for(nl.layout, mp), batch).sum()
        assert ll_view.item() == pytest.approx(ll_shape.item(), rel=1e-9)
        # The gradient reaches the shared rows.
        params.zero_grad()
        ll_view.backward()
        assert params.move_logits.grad is not None
        assert torch.count_nonzero(params.move_logits.grad.abs().sum(1)) >= len(set(nl.segment_group)) - 1


def ModelParams_with(mp, layout):  # noqa: N802
    """`default_params` plus a queue and soft holds (the network parameters have both)."""
    from dataclasses import replace

    return replace(mp, queue_entry=np.full(layout.n_segments, 0.02), queue_exit=0.1,
                   p_hold=np.full(len(layout.stops), 0.8))


def test_network_adam_by_shapes_improves_the_fit() -> None:
    pytest.importorskip("torch")
    from aaata_gtfs.model.chain import ReferenceChain, default_params
    from aaata_gtfs.model.forward import ForwardModel
    from aaata_gtfs.model.network import network_layouts
    from aaata_gtfs.model.network_params import (
        NetworkParameters, ShapeData, fit_network_adam, network_log_likelihood,
    )
    from aaata_gtfs.model.simulate import simulate_trips

    net = two_route_network()
    rows, layouts = network_layouts(net)
    truth = NetworkParameters(rows, max_advance=3)
    truth.set_from_layouts([(nl, ModelParams_with(default_params(nl.layout, seed=3), nl.layout), 1.0)
                            for nl in layouts.values()])
    params = NetworkParameters(rows, max_advance=3)
    data = []
    for k, nl in enumerate(layouts.values()):
        trips = simulate_trips(ReferenceChain(nl.layout, truth.view(nl).to_params()), 6, np.random.default_rng(k))
        data.append(ShapeData(nl.layout.key, ForwardModel(nl.layout), params.view(nl), trips, []))
    before = network_log_likelihood(data)
    history = fit_network_adam(params, data, n_iter=15, batch_size=4, shapes_per_batch=2, lr=0.1)
    assert len(history) == 15
    assert network_log_likelihood(data) > before


def test_cost_batches_bound_cells_times_seconds() -> None:
    from aaata_gtfs.model.data import TripObservations
    from aaata_gtfs.model.network_params import cost_batches, trip_cost

    def trip(seconds: int) -> TripObservations:
        steps = np.arange(0, seconds + 1, 30)
        return TripObservations(steps, np.zeros(len(steps)), np.zeros(0, dtype=int), 0, "t", "d", "v")

    trips = [trip(s) for s in (600, 600, 3000, 600, 600, 600)]
    batches = cost_batches(trips, 100, max_cost=1.3e5, max_trips=3)
    assert [len(b) for b in batches] == [2, 1, 2, 1]  # the long trip alone; at most 2 short ones fit
    assert all(sum(trip_cost(t, 100) for t in b) <= 1.3e5 or len(b) == 1 for b in batches)
    assert [len(b) for b in cost_batches(trips, 100, max_trips=4)] == [4, 2]


def _fit_setup():  # a small network with simulated trips, and parameters to fit
    from aaata_gtfs.model.chain import ReferenceChain, default_params
    from aaata_gtfs.model.forward import ForwardModel
    from aaata_gtfs.model.network import network_layouts
    from aaata_gtfs.model.network_params import NetworkParameters, ShapeData
    from aaata_gtfs.model.simulate import simulate_trips

    rows, layouts = network_layouts(two_route_network())
    truth = NetworkParameters(rows, max_advance=3)
    truth.set_from_layouts([(nl, ModelParams_with(default_params(nl.layout, seed=3), nl.layout), 1.0)
                            for nl in layouts.values()])
    params = NetworkParameters(rows, max_advance=3)
    data = []
    for k, nl in enumerate(layouts.values()):
        trips = simulate_trips(ReferenceChain(nl.layout, truth.view(nl).to_params()), 4, np.random.default_rng(k))
        data.append(ShapeData(nl.layout.key, ForwardModel(nl.layout), params.view(nl), trips, [], trips[:2]))
    return params, data


def test_plateau_tracker_counts_real_improvements_and_restores() -> None:
    torch = pytest.importorskip("torch")
    from aaata_gtfs.model.network_params import PlateauTracker

    p = torch.nn.Linear(1, 1)
    tracker = PlateauTracker(p, min_improvement=0.01)
    assert tracker.update(100.0)
    kept = p.weight.detach().clone()
    p.weight.data += 1
    assert not tracker.update(99.5)  # within 1%
    assert not tracker.update(float("nan"))
    assert tracker.since == 2 and tracker.best == 100.0
    tracker.restore()
    assert torch.equal(p.weight, kept)
    assert tracker.update(98.0) and tracker.since == 0


def test_split_validation_days_keeps_every_trip_once() -> None:
    from aaata_gtfs.model.data import TripObservations
    from aaata_gtfs.model.network_params import split_validation_days

    steps = np.arange(3) * 30
    trips = [TripObservations(steps, np.zeros(3), np.zeros(0, dtype=int), 0, str(i), d, "v")
             for i, d in enumerate(["20261102", "20261104", "20261107", "20261102"])]
    train, val = split_validation_days(trips, {"20261104", "20261107"})
    assert [t.trip_id for t in train] == ["0", "3"] and [t.trip_id for t in val] == ["1", "2"]


def test_adam_halves_on_a_plateau_then_stops_on_the_best_parameters() -> None:
    pytest.importorskip("torch")
    from aaata_gtfs.model.network_params import fit_network_adam

    params, data = _fit_setup()
    scores = iter([100.0, 90.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0])
    lrs: list[float] = []
    snapshots = []

    def validate(step: int, phase: str) -> float:
        snapshots.append(params.log_sigma.item())
        return next(scores)

    history = fit_network_adam(params, data, n_iter=50, lr=0.1, batch_size=2, validate=validate, validate_every=1,
                               patience=2, lr_halvings=1, log_every=0,
                               log_metrics=lambda m: lrs.append(m["adam/lr"]))
    # Checks at 0, 1 (best) then two bad (halve), two bad (stop): 5 steps.
    assert len(history) == 5
    assert lrs == [0.1, 0.1, 0.1, 0.05, 0.05]
    assert params.log_sigma.item() == snapshots[1]


def test_lbfgs_iterates_without_reevaluating_and_stops_on_a_plateau() -> None:
    pytest.importorskip("torch")
    from aaata_gtfs.model.network_params import fit_network_lbfgs

    params, data = _fit_setup()
    scores = iter([100.0, 90.0, 95.0, 95.0, 95.0])
    snapshots = []

    def validate(step: int, phase: str) -> float:
        snapshots.append((step, params.log_sigma.item()))
        return next(scores)

    history = fit_network_lbfgs(params, data, max_iter=20, validate=validate, patience=2, step_offset=10)
    assert [s for s, _ in snapshots] == [10, 11, 12, 13]  # stopped after two iterations without improvement
    assert params.log_sigma.item() == snapshots[1][1]
    # Each iteration's closing point isn't evaluated again by the next one.
    assert len(set(history)) == len(history)


def test_trip_cache_key_follows_the_database_and_settings(tmp_path) -> None:
    from aaata_gtfs.model.trip_cache import cache_key

    db = tmp_path / "a.sqlite3"
    db.write_bytes(b"one")
    first = cache_key(db, {"start": 1, "routes": "all"})
    assert first == cache_key(db, {"routes": "all", "start": 1})  # order doesn't matter
    assert first != cache_key(db, {"start": 2, "routes": "all"})
    db.write_bytes(b"two")
    assert first != cache_key(db, {"start": 1, "routes": "all"})


def test_trip_cache_round_trip_and_unreadable_entry(tmp_path) -> None:
    from aaata_gtfs.model.data import TripObservations
    from aaata_gtfs.model.trip_cache import cache_path, load_cached, save_cached

    path = cache_path(tmp_path, "k")
    assert load_cached(path) is None
    steps = np.arange(3) * 30
    save_cached(path, ({"s": [TripObservations(steps, np.ones(3), np.zeros(0, dtype=int), 5, "t", "d", "v")]}, 2))
    loaded = load_cached(path)
    assert loaded is not None
    by_shape, other = loaded
    assert other == 2 and by_shape["s"][0].start_ts == 5 and np.array_equal(by_shape["s"][0].steps, steps)
    assert list(path.parent.iterdir()) == [path]  # no temporary file left
    path.write_bytes(b"not a pickle")
    assert load_cached(path) is None

