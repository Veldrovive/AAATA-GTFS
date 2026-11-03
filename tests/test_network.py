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
