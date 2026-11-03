"""A street network shared by routes, built from the GTFS shapes (notebook plan P002).

The network is a directed graph. Its **nodes** are points along the streets the
shapes drive, about `node_ft` apart (25 ft, a model cell), in one direction of
travel each; a node can also be a bus stop (one GTFS `stop_id`) or a traffic
light (one or more OSM signal nodes). Its **edges** join consecutive nodes and
record which routes and shapes drive them. Each shape is a **path**: its
sequence of nodes, with each node's distance along the shape.

The network is built shape by shape (most trips first). Each shape is walked
every `node_ft / 2`; a point within `match_ft` of an existing node whose heading
is within `match_angle_deg` of the shape's is on that node, so the two
directions of a street, and a cross street, never merge. Between matched nodes
the shape follows the network's edges when a short enough route exists (so a
shape drawn a few feet differently for a while doesn't fork the street), and
otherwise lays new nodes evenly along itself: that's where it joins or leaves
the streets other shapes drive, or drives a street of its own.

Stops and lights are placed after all shapes, on each path's node nearest
them: lights first (shared by every route), then stops (one node per stop,
reused by every shape that serves it). Parameters on the network (per edge,
light node, and stop node per route) come later; this module is only the
graph.

Everything here is in a flat local frame in feet (an equirectangular
projection around the shapes' mean point), like `ShapeGeometry`'s.
"""

import logging
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from math import ceil, cos, radians

import numpy as np

from aaata_gtfs.geometry import EARTH_RADIUS_FT, ShapeGeometry
from aaata_gtfs.model.layout import CELL_FT, MAX_ADVANCE, Element, Layout, n_cells_for, place_elements
from aaata_gtfs.osm import Signal, lights_on_shape
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs, StaticTrip

log = logging.getLogger(__name__)

#: Default spacing of the network's nodes: one model cell.
NODE_FT = 25.0
#: A shape within this distance of a node, heading the same way, is on it.
MATCH_FT = 30.0
#: ... where "the same way" is within this angle.
MATCH_ANGLE_DEG = 45.0
#: Between two matched nodes at most this far apart along the shape, the
#: network's route between them is used (if one exists that is at most
#: `REUSE_LENGTH_RATIO` times as long, plus `node_ft` slack each end): the shape
#: was drawn a little differently for a while. Further apart, the shape drove
#: somewhere else in between, and gets its own nodes.
REUSE_GAP_FT = 200.0
REUSE_LENGTH_RATIO = 1.5
#: Nodes recently added to a path aren't matched again (a shape doesn't go backwards).
RECENT_NODES = 12
#: A path node's distance along its shape is found within this window around
#: where the walk put it.
PROJECT_WINDOW_FT = 150.0
#: A stop or light already on a node within this many nodes of where a shape
#: puts it is the same one.
SAME_ELEMENT_NODES = 4


@dataclass(frozen=True)
class NetworkShape:
    """A shape to build the network from."""

    geometry: ShapeGeometry  # with the stops of the shape's usual stop list
    route_id: str
    shape_id: str
    n_trips: int = 0

    @property
    def key(self) -> str:
        return self.geometry.key


@dataclass
class Node:
    """A point on the network, in one direction of travel."""

    id: int
    x: float
    y: float
    lat: float
    lon: float
    heading: float  # direction of travel, radians from east, counterclockwise
    stop_id: str | None = None
    light: tuple[int, ...] | None = None  # OSM signal node ids

    @property
    def kind(self) -> str:
        return "stop" if self.stop_id is not None else "light" if self.light is not None else "node"


@dataclass
class Edge:
    """A directed edge between consecutive nodes."""

    src: int
    dst: int
    length_ft: float
    routes: set[str] = field(default_factory=set)
    shapes: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class PathStop:
    index: int  # in the path's nodes
    stop_id: str
    stop_sequence: int | None


@dataclass(frozen=True)
class ShapePath:
    """A shape's way through the network."""

    key: str
    route_id: str
    shape_id: str
    n_trips: int
    length_ft: float  # the shape's own length
    nodes: tuple[int, ...]
    #: Each node's distance along the shape (non-decreasing).
    dist_ft: np.ndarray
    #: Each node's distance from the shape (how far the network strays from it).
    offset_ft: np.ndarray
    stops: tuple[PathStop, ...]
    #: Indices (in `nodes`) of the lights the shape passes.
    lights: tuple[int, ...]
    #: The shape's stops that found no free node (stop ids).
    dropped_stops: tuple[str, ...] = ()

    @property
    def edges(self) -> list[tuple[int, int]]:
        return list(zip(self.nodes[:-1], self.nodes[1:]))


@dataclass(frozen=True)
class NetworkSettings:
    node_ft: float = NODE_FT
    match_ft: float = MATCH_FT
    match_angle_deg: float = MATCH_ANGLE_DEG


class Network:
    """The graph: nodes, edges, and each shape's path (see the module docstring)."""

    def __init__(self, lat0: float, lon0: float, settings: NetworkSettings) -> None:
        self.lat0, self.lon0 = lat0, lon0
        self.settings = settings
        self._x_scale = EARTH_RADIUS_FT * cos(radians(lat0))
        self.nodes: list[Node] = []
        self.edges: dict[tuple[int, int], Edge] = {}
        self.paths: dict[str, ShapePath] = {}
        self.succ: dict[int, list[int]] = defaultdict(list)
        self.pred: dict[int, list[int]] = defaultdict(list)

    # Coordinates.
    def to_xy(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        x = np.radians(np.asarray(lon) - self.lon0) * self._x_scale
        y = np.radians(np.asarray(lat) - self.lat0) * EARTH_RADIUS_FT
        return np.stack([x, y], axis=-1)

    def to_latlon(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lat = self.lat0 + np.degrees(xy[..., 1] / EARTH_RADIUS_FT)
        lon = self.lon0 + np.degrees(xy[..., 0] / self._x_scale)
        return lat, lon

    # Structure.
    def add_node(self, xy: np.ndarray, heading: float) -> int:
        lat, lon = self.to_latlon(xy)
        node = Node(len(self.nodes), float(xy[0]), float(xy[1]), float(lat), float(lon), float(heading))
        self.nodes.append(node)
        return node.id

    def add_edge(self, a: int, b: int, route_id: str, key: str) -> None:
        if a == b:
            return
        edge = self.edges.get((a, b))
        if edge is None:
            na, nb = self.nodes[a], self.nodes[b]
            edge = Edge(a, b, float(np.hypot(nb.x - na.x, nb.y - na.y)))
            self.edges[(a, b)] = edge
            self.succ[a].append(b)
            self.pred[b].append(a)
        edge.routes.add(route_id)
        edge.shapes.add(key)

    def is_junction(self, n: int) -> bool:
        """Where shapes join or part: more than one edge in or out."""
        return len(self.succ.get(n, ())) > 1 or len(self.pred.get(n, ())) > 1

    def route_between(self, a: int, b: int, max_hops: int) -> list[int] | None:
        """The fewest-edge route from `a` to `b` (excluding `a`) within `max_hops`, or None."""
        if a == b:
            return []
        parent: dict[int, int] = {a: a}
        queue: deque[tuple[int, int]] = deque([(a, 0)])
        while queue:
            n, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for m in self.succ.get(n, ()):
                if m in parent:
                    continue
                parent[m] = n
                if m == b:
                    route = [b]
                    while route[-1] != a:
                        route.append(parent[route[-1]])
                    return route[-2::-1]
                queue.append((m, depth + 1))
        return None

    def route_length_ft(self, a: int, route: Sequence[int]) -> float:
        total, prev = 0.0, a
        for n in route:
            p, q = self.nodes[prev], self.nodes[n]
            total += float(np.hypot(q.x - p.x, q.y - p.y))
            prev = n
        return total

    # Summaries.
    def routes_of_node(self, n: int) -> set[str]:
        out: set[str] = set()
        for m in self.succ.get(n, ()):
            out |= self.edges[(n, m)].routes
        for m in self.pred.get(n, ()):
            out |= self.edges[(m, n)].routes
        return out

    def stats(self) -> dict[str, float]:
        lengths = np.array([e.length_ft for e in self.edges.values()])
        n_routes = np.array([len(e.routes) for e in self.edges.values()])
        out: dict[str, float] = {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "junctions": sum(self.is_junction(n.id) for n in self.nodes),
            "stop nodes": sum(n.stop_id is not None for n in self.nodes),
            "light nodes": sum(n.light is not None for n in self.nodes),
            "edge length (mi)": float(lengths.sum() / 5280) if len(lengths) else 0.0,
            "edge length median (ft)": float(np.median(lengths)) if len(lengths) else 0.0,
            "edge length max (ft)": float(lengths.max()) if len(lengths) else 0.0,
        }
        for k in (1, 2, 3):
            out[f"length with {k} route{'s' if k > 1 else ''} (mi)"] = float(lengths[n_routes == k].sum() / 5280)
        out["length with 4+ routes (mi)"] = float(lengths[n_routes >= 4].sum() / 5280)
        return out

    def shared_fraction(self, path: ShapePath) -> float:
        """The share of a path's length on edges other routes drive too."""
        total = shared = 0.0
        for a, b in path.edges:
            e = self.edges[(a, b)]
            total += e.length_ft
            if len(e.routes) > 1:
                shared += e.length_ft
        return shared / total if total else 0.0

    def runs(self) -> list[list[int]]:
        """The edges as maximal chains of nodes through which nothing joins or
        parts and the route set stays the same (for drawing)."""
        def same(a: tuple[int, int], b: tuple[int, int]) -> bool:
            return self.edges[a].routes == self.edges[b].routes

        def continues(n: int) -> bool:
            """Whether the run through n carries on to its one successor."""
            if len(self.pred.get(n, ())) != 1 or len(self.succ.get(n, ())) != 1:
                return False
            return same((self.pred[n][0], n), (n, self.succ[n][0]))

        seen: set[tuple[int, int]] = set()
        out: list[list[int]] = []
        starts = [k for k in self.edges if not continues(k[0])]
        for start in starts + list(self.edges):  # the rest are cycles
            if start in seen:
                continue
            chain = [start[0], start[1]]
            seen.add(start)
            while continues(chain[-1]):
                nxt = (chain[-1], self.succ[chain[-1]][0])
                if nxt in seen:
                    break
                seen.add(nxt)
                chain.append(nxt[1])
            out.append(chain)
        return out


class _Builder:
    def __init__(self, net: Network) -> None:
        self.net = net
        s = net.settings
        self.cell = s.match_ft
        self.cos_tol = cos(radians(s.match_angle_deg))
        self.grid: dict[tuple[int, int], list[int]] = defaultdict(list)

    def add_node(self, xy: np.ndarray, heading: float) -> int:
        n = self.net.add_node(xy, heading)
        self.grid[(int(xy[0] // self.cell), int(xy[1] // self.cell))].append(n)
        return n

    def match(self, xy: np.ndarray, heading: float, exclude: set[int]) -> int | None:
        """The nearest node within `match_ft` heading the same way, if any."""
        gx, gy = int(xy[0] // self.cell), int(xy[1] // self.cell)
        best, best_d = None, self.net.settings.match_ft
        hx, hy = np.cos(heading), np.sin(heading)
        for i in (gx - 1, gx, gx + 1):
            for j in (gy - 1, gy, gy + 1):
                for n in self.grid.get((i, j), ()):
                    node = self.net.nodes[n]
                    d = float(np.hypot(node.x - xy[0], node.y - xy[1]))
                    if d > best_d or n in exclude:
                        continue
                    if np.cos(node.heading) * hx + np.sin(node.heading) * hy < self.cos_tol:
                        continue
                    best, best_d = n, d
        return best

    def add_shape(self, shape: NetworkShape) -> tuple[list[int], list[float]]:
        """Walk a shape, matching and adding nodes; its path and each node's
        approximate distance along it."""
        net, s = self.net, self.net.settings
        g = shape.geometry
        xy = net.to_xy(g.latitudes, g.longitudes)
        cum = g.cum_dist_ft
        length = g.length_ft
        step = s.node_ft / 2

        def at(d: float) -> np.ndarray:
            return np.array([np.interp(d, cum, xy[:, 0]), np.interp(d, cum, xy[:, 1])])

        def heading_at(d: float) -> float:
            a, b = at(max(d - step, 0.0)), at(min(d + step, length))
            return float(np.arctan2(b[1] - a[1], b[0] - a[0]))

        path: list[int] = []
        dists: list[float] = []

        def push(n: int, d: float) -> None:
            # Edges are added as the path grows, so a shape that comes back to a
            # stretch it drove (a loop, an out-and-back into a lot) can follow them.
            if path:
                net.add_edge(path[-1], n, shape.route_id, shape.key)
            path.append(n)
            dists.append(d)

        def lay(d0: float, d1: float, end: int | None) -> None:
            """New nodes evenly along the shape from d0 (the last path node, or a
            new one if the path is empty) to d1, ending at `end` (or a new node)."""
            if not path:
                push(self.add_node(at(d0), heading_at(d0)), d0)
            n = max(round((d1 - d0) / s.node_ft), 1)
            for k in range(1, n):
                d = d0 + (d1 - d0) * k / n
                push(self.add_node(at(d), heading_at(d)), d)
            if end is None:
                end = self.add_node(at(d1), heading_at(d1))
            push(end, d1)

        samples = np.append(np.arange(0.0, length, step), length)
        last_match = 0.0  # where along the shape it last matched a node
        for d in samples:
            d = float(d)
            m = self.match(at(d), heading_at(d), set(path[-RECENT_NODES:-1]) if path else set())
            if path and m == path[-1]:
                m = None  # still at the node it reached (possibly one it just laid)
            if m is None:
                # Too far from the last match to be the same street drawn differently:
                # lay nodes as we go, so the shape can find them if it comes back.
                if (d - last_match > REUSE_GAP_FT and length - d >= s.node_ft / 2
                        and (not path or d - dists[-1] >= s.node_ft)):
                    lay(dists[-1] if path else 0.0, d, None)
                continue
            last_match = d
            if not path:
                if d > s.node_ft / 2:
                    lay(0.0, d, m)
                else:
                    push(m, d)
                continue
            gap = d - dists[-1]
            route = net.route_between(path[-1], m, ceil(gap / s.node_ft) + 2) if gap <= REUSE_GAP_FT else None
            if route is not None and net.route_length_ft(path[-1], route) <= REUSE_LENGTH_RATIO * gap + 2 * s.node_ft:
                # Follow the network; spread the distances over the route.
                d_last = dists[-1]
                for k, n in enumerate(route, 1):
                    push(n, d_last + (d - d_last) * k / len(route))
            else:
                lay(dists[-1], d, m)
        if not path:
            lay(0.0, length, None)
        elif length - dists[-1] > s.node_ft / 2:
            lay(dists[-1], length, None)
        return path, dists


def static_shapes(
    static: StaticGtfs, resolver: GeometryResolver, version: str, routes: Iterable[str] | None = None,
) -> list[NetworkShape]:
    """A static version's shapes (of these routes, else all), each with the stop
    list most of its trips have, and its number of trips."""
    wanted = set(routes) if routes is not None else set(static.routes(version))
    by_shape: dict[str, list[StaticTrip]] = defaultdict(list)
    for route_id in sorted(wanted):
        for trip in static.route_trips(version, route_id):
            if trip.shape_id is not None:
                by_shape[trip.shape_id].append(trip)
    out: list[NetworkShape] = []
    for shape_id, trips in sorted(by_shape.items()):
        stop_lists = Counter(tuple(s.stop_id for s in resolver.trip_stops(t)) for t in trips)
        usual = stop_lists.most_common(1)[0][0]
        trip = next(t for t in trips if tuple(s.stop_id for s in resolver.trip_stops(t)) == usual)
        geometry = resolver.static_geometry(trip)
        if geometry is None:
            log.warning("no geometry for shape %s", shape_id)
            continue
        out.append(NetworkShape(geometry, trip.route_id, shape_id, len(trips)))
    return out


def _project_near(
    xy: np.ndarray, cum: np.ndarray, points: np.ndarray, near: np.ndarray, window_ft: float,
    headings: np.ndarray | None = None, cos_tol: float = 0.0, slack_ft: float = MATCH_FT,
) -> tuple[np.ndarray, np.ndarray]:
    """Each point's (distance along, offset from) a polyline, looking only at the
    part within `window_ft` of where it's expected (`near`): a shape can pass the
    same spot several times, and its passes there touch, so the nearest pass
    can't be told apart from the others any other way. With `headings`, among
    segments within `slack_ft` of the nearest, those heading within the angle
    whose cosine is `cos_tol` are preferred, so a node isn't put on the leg of a
    turnaround heading back; at a corner, where none may be, the nearest wins."""
    seg = np.diff(xy, axis=0)
    seg_len2 = (seg ** 2).sum(1)
    dist = np.empty(len(points))
    offset = np.empty(len(points))
    for i, (p, d) in enumerate(zip(points, near)):
        lo = max(int(np.searchsorted(cum, d - window_ft)) - 1, 0)
        hi = min(int(np.searchsorted(cum, d + window_ft)) + 1, len(seg))
        idx = np.arange(lo, hi)
        idx = idx[seg_len2[idx] > 0]
        if len(idx) == 0:
            dist[i], offset[i] = d, 0.0
            continue
        t = np.clip(((p - xy[idx]) * seg[idx]).sum(1) / seg_len2[idx], 0.0, 1.0)
        foot = xy[idx] + t[:, None] * seg[idx]
        off = np.hypot(*(p - foot).T)
        j = int(off.argmin())
        if headings is not None:
            u = seg[idx] / np.sqrt(seg_len2[idx])[:, None]
            ok = (off <= off[j] + slack_ft) & (u @ np.array([np.cos(headings[i]), np.sin(headings[i])]) >= cos_tol)
            if ok.any():
                j = int(np.where(ok, off, np.inf).argmin())
        dist[i] = cum[idx[j]] + t[j] * np.sqrt(seg_len2[idx[j]])
        offset[i] = off[j]
    return dist, offset


def _nearest_index(dist_ft: np.ndarray, d: float) -> int:
    return int(np.abs(dist_ft - d).argmin())


def build_network(
    shapes: Iterable[NetworkShape],
    signals: Sequence[Signal] = (),
    settings: NetworkSettings = NetworkSettings(),
) -> Network:
    """Build the network from shapes (most trips first) and place their stops and lights."""
    shapes = sorted(shapes, key=lambda s: (-s.n_trips, s.key))
    if not shapes:
        raise ValueError("no shapes")
    lats = np.concatenate([s.geometry.latitudes for s in shapes])
    lons = np.concatenate([s.geometry.longitudes for s in shapes])
    net = Network(float(lats.mean()), float(lons.mean()), settings)
    builder = _Builder(net)

    raw: dict[str, tuple[NetworkShape, list[int], np.ndarray, np.ndarray]] = {}
    for shape in shapes:
        path, approx = builder.add_shape(shape)
        g = shape.geometry
        dist, offset = _project_near(net.to_xy(g.latitudes, g.longitudes), g.cum_dist_ft,
                                     np.array([[net.nodes[n].x, net.nodes[n].y] for n in path]),
                                     np.asarray(approx), PROJECT_WINDOW_FT,
                                     np.array([net.nodes[n].heading for n in path]), builder.cos_tol,
                                     settings.match_ft)
        dist = np.maximum.accumulate(dist)
        raw[shape.key] = (shape, path, dist, offset)

    # Lights first: they're shared by every route.
    lights: dict[str, list[int]] = {}
    for key, (shape, path, dist, _) in raw.items():
        found: list[int] = []
        for light in lights_on_shape(shape.geometry, signals) if signals else ():
            i = _nearest_index(dist, light.dist_along_ft)
            ids = set(light.osm_ids)
            near = range(max(i - SAME_ELEMENT_NODES, 0), min(i + SAME_ELEMENT_NODES + 1, len(path)))
            same = [j for j in near if net.nodes[path[j]].light and ids & set(net.nodes[path[j]].light or ())]
            if same:
                j = min(same, key=lambda j: abs(j - i))
                node = net.nodes[path[j]]
                node.light = tuple(sorted(set(node.light or ()) | ids))
            else:
                j = i
                node = net.nodes[path[j]]
                node.light = tuple(sorted(set(node.light or ()) | ids))
            found.append(j)
        lights[key] = sorted(set(found))

    # Then stops: one node per stop, reused by every shape serving it.
    for key, (shape, path, dist, offset) in raw.items():
        stops: list[PathStop] = []
        dropped: list[str] = []
        for stop in shape.geometry.stops:
            i = _nearest_index(dist, stop.dist_along_ft)
            near = range(max(i - SAME_ELEMENT_NODES, 0), min(i + SAME_ELEMENT_NODES + 1, len(path)))
            same = [j for j in near if net.nodes[path[j]].stop_id == stop.stop_id]
            if same:
                j: int | None = min(same, key=lambda j: abs(j - i))
            else:
                j = next((k for k in (i, i + 1, i - 1, i + 2, i - 2)
                          if 0 <= k < len(path) and net.nodes[path[k]].kind == "node"), None)
            if j is None:
                log.info("%s: no free node for stop %s at %.0f ft", key, stop.stop_id, stop.dist_along_ft)
                dropped.append(stop.stop_id)
                continue
            net.nodes[path[j]].stop_id = stop.stop_id
            stops.append(PathStop(j, stop.stop_id, stop.stop_sequence))
        net.paths[key] = ShapePath(
            key, shape.route_id, shape.shape_id, shape.n_trips, shape.geometry.length_ft, tuple(path), dist, offset,
            tuple(stops), tuple(j for j in lights[key] if net.nodes[path[j]].light is not None), tuple(dropped),
        )
    return net


def duplicate_stops(net: Network, max_angle_deg: float | None = None) -> dict[str, list[int]]:
    """Stops on more than one node heading the same way (within `max_angle_deg`,
    default the match angle): shapes that disagreed on where the stop is, where
    one node was expected. A stop approached from different directions (a
    transit center, a terminus both directions use, a corner) rightly has a
    node per approach and isn't listed."""
    tol = cos(radians(net.settings.match_angle_deg if max_angle_deg is None else max_angle_deg))
    nodes: dict[str, list[Node]] = defaultdict(list)
    for node in net.nodes:
        if node.stop_id is not None:
            nodes[node.stop_id].append(node)
    out: dict[str, list[int]] = {}
    for stop_id, ns in nodes.items():
        same = {a.id for a in ns for b in ns
                if a.id != b.id and cos(a.heading - b.heading) >= tol}
        if same:
            out[stop_id] = sorted(same)
    return out


def stop_node_counts(net: Network) -> Counter[str]:
    """How many nodes each stop is on (more than one means shapes disagreed on where it is)."""
    return Counter(n.stop_id for n in net.nodes if n.stop_id is not None)


# Layouts on the network: parameters shared by every shape that drives a stretch.


def parameter_groups(net: Network, max_ft: float | None = None) -> tuple[dict[tuple[int, int], int], np.ndarray]:
    """Edges grouped into stretches that share movement and queue parameters:
    chains of edges between stop nodes, light nodes and junctions (as a shape's
    segments run between its stops and lights), each cut into equal pieces of at
    most `max_ft` if given. Returns each edge's group and each group's length."""
    def breaks(n: int) -> bool:
        node = net.nodes[n]
        return node.stop_id is not None or node.light is not None or net.is_junction(n)

    group: dict[tuple[int, int], int] = {}
    lengths: list[float] = []

    def add_chain(chain: list[tuple[int, int]]) -> None:
        total = sum(net.edges[e].length_ft for e in chain)
        pieces = max(int(np.ceil(total / max_ft)), 1) if max_ft else 1
        size = total / pieces
        start, run = len(lengths), 0.0
        lengths.extend([0.0] * pieces)
        for e in chain:
            k = min(int(run // size), pieces - 1) if size > 0 else 0
            group[e] = start + k
            lengths[start + k] += net.edges[e].length_ft
            run += net.edges[e].length_ft

    starts = [e for e in net.edges if breaks(e[0]) or len(net.pred.get(e[0], ())) != 1]
    for first in starts + list(net.edges):  # the rest are cycles
        if first in group:
            continue
        chain = [first]
        while not breaks(chain[-1][1]) and len(net.succ.get(chain[-1][1], ())) == 1:
            nxt = (chain[-1][1], net.succ[chain[-1][1]][0])
            if nxt in group or nxt in chain:
                break
            chain.append(nxt)
        add_chain(chain)
    return group, np.array(lengths)


@dataclass(frozen=True)
class NetworkRows:
    """The network's parameter rows: movement and queue entry per group, light
    parameters per light node, stop parameters (dwell, holds) per (stop node, route)."""

    n_groups: int
    group_length_ft: np.ndarray
    lights: tuple[int, ...]  # node ids
    stops: tuple[tuple[int, str], ...]  # (node id, route id)


@dataclass(frozen=True)
class NetworkLayout:
    """A shape's layout on the network, with each part's parameter row."""

    layout: Layout
    segment_group: np.ndarray  # [n_segments] group row
    light_row: np.ndarray  # [n lights in the layout] light row
    stop_row: np.ndarray  # [n stops in the layout] stop row


def network_layouts(
    net: Network, keys: Iterable[str] | None = None, max_group_ft: float | None = None,
    cell_ft: float = CELL_FT, max_advance: int = MAX_ADVANCE,
) -> tuple[NetworkRows, dict[str, NetworkLayout]]:
    """Layouts for the network's shapes (these keys, else all) and the rows they share.

    Each shape keeps its own cells along its own geometry (as `build_layout`),
    with its stops (all but the last) and lights where its path's stop and
    light nodes are, and a segment boundary wherever its path moves to another
    parameter group. A boundary within two cells of an element is dropped (the
    element already starts a segment)."""
    groups, group_ft = parameter_groups(net, max_group_ft)
    paths = [net.paths[k] for k in (keys if keys is not None else net.paths)]
    light_nodes = sorted({p.nodes[i] for p in paths for i in p.lights})
    stop_keys = sorted({(p.nodes[s.index], p.route_id) for p in paths for s in p.stops})
    light_index = {n: i for i, n in enumerate(light_nodes)}
    stop_index = {k: i for i, k in enumerate(stop_keys)}

    out: dict[str, NetworkLayout] = {}
    for path in paths:
        n_cells = n_cells_for(path.length_ft, cell_ft)
        # Elements, remembering which node each came from.
        candidates: list[Element] = []
        origin: dict[tuple[str, str, float], int] = {}
        stops = list(path.stops)
        if stops and stops[-1].index >= len(path.nodes) - 3:
            stops = stops[:-1]  # the last stop is the end, not an element
        for s in stops:
            e = Element("stop", 0, float(path.dist_ft[s.index]), s.stop_id, s.stop_sequence)
            candidates.append(e)
            origin[("stop", e.ref, e.dist_ft)] = path.nodes[s.index]
        for i in path.lights:
            node = net.nodes[path.nodes[i]]
            e = Element("light", 0, float(path.dist_ft[i]), "+".join(map(str, node.light or ())))
            candidates.append(e)
            origin[("light", e.ref, e.dist_ft)] = node.id
        elements = place_elements(candidates, n_cells, cell_ft, path.key)

        # Each cell's group, from the path edge its centre is on.
        centres = (np.arange(n_cells) + 0.5) * cell_ft
        edge_of_cell = np.clip(np.searchsorted(path.dist_ft, centres, side="right") - 1, 0, len(path.nodes) - 2)
        edge_groups = np.array([groups[e] for e in path.edges])
        cell_group = edge_groups[edge_of_cell]
        element_cells = np.array([e.cell for e in elements], dtype=int)
        boundaries = [c for c in np.flatnonzero(np.diff(cell_group)) + 1
                      if not len(element_cells) or np.abs(element_cells - c).min() > 2]
        layout = Layout(path.key, cell_ft, n_cells, max_advance, elements, tuple(int(c) for c in boundaries))
        seg = layout.segment_of_cell()
        segment_group = np.array([np.bincount(cell_group[seg == k]).argmax() if (seg == k).any() else 0
                                  for k in range(layout.n_segments)], dtype=int)
        light_row = np.array([light_index[origin[("light", e.ref, e.dist_ft)]] for e in layout.lights], dtype=int)
        stop_row = np.array([stop_index[(origin[("stop", e.ref, e.dist_ft)], path.route_id)] for e in layout.stops],
                            dtype=int)
        out[path.key] = NetworkLayout(layout, segment_group, light_row, stop_row)
    rows = NetworkRows(len(group_ft), group_ft, tuple(light_nodes), tuple(stop_keys))
    return rows, out
