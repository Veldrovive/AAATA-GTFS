"""Map of the street network shared by routes (`model.network`), to check it by eye.

- **Streets (OSM):** with `roads`, the OpenStreetMap streets near the network,
  drawn under it in gray (names on hover): a basemap that works where map tiles
  can't load (hosted pages allow no outside images).
- **Network:** edges joined into runs (between junctions, where the routes
  driving them stay the same), colored by how many routes drive them, with
  arrowheads every `ARROW_SPACING_FT` pointing the way buses drive. Each
  direction is drawn offset to the right of travel, so a two-way street shows
  two lines. **Network: true position** (off by default) draws the same edges
  through the nodes themselves, to check them against the grid nodes and shapes. Hover for the routes, shapes and length.
- **Junctions** (where shapes join or part), **stops** and **lights**: the
  network's special nodes. Hover for ids and routes.
- **Grid nodes** (off by default): every node, to check the spacing.
- **Problems:** places to look at: a path node far from its shape, a jump in
  distance along a shape between consecutive nodes, a stop on more than one
  node, a stop that found no node.
- **Route layers** (off by default): each route's GTFS shapes as drawn, dashed,
  to compare with the network.

A panel lists the network's statistics and each shape's.
"""

import html
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import cast

import folium
import numpy as np
from branca.element import Figure
from xyzservices import providers

from aaata_gtfs.config import THERIDE_CREDIT
from aaata_gtfs.geometry import ShapeGeometry
from aaata_gtfs.model.network import Network, ShapePath, duplicate_stops
from aaata_gtfs.osm import OSM_CREDIT, Road
from aaata_gtfs.visualization.route_paths import ANN_ARBOR

#: Colors by number of routes on an edge: gray for one, then a blue ramp.
ROUTE_COUNT_COLORS = {1: "#8a8a8a", 2: "#5598e7", 3: "#1c5cab", 4: "#0d366b"}
STOP_COLOR = "#eb6834"  # orange
LIGHT_COLOR = "#6250d6"  # violet
JUNCTION_COLOR = "#0b0b0b"
PROBLEM_COLOR = "#e34948"  # red
SHAPE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
#: How far each direction is drawn to the right of travel (ft).
DRAW_OFFSET_FT = 9.0
#: Arrowheads showing the direction of travel: one every this many feet along
#: a run (and one on any shorter run), this long and this wide (ft).
ARROW_SPACING_FT = 250.0
ARROW_LENGTH_FT = 22.0
ARROW_HALF_WIDTH_FT = 12.0
#: Streets (OSM) drawn under the network: those within this distance of a node.
STREET_NEAR_FT = 600.0
STREET_COLOR = "#b9b8b3"
#: Line width by street class (others: the smallest).
STREET_WEIGHTS = {"motorway": 5, "trunk": 5, "primary": 4, "secondary": 4, "tertiary": 3}
#: How far the map zooms in (the basemap stops at 16; beyond, its tiles are stretched).
MAX_ZOOM = 22
#: A consecutive pair of path nodes further apart than this many node spacings
#: along the shape is a problem.
JUMP_NODES = 3.0


def _route_key(route_id: str) -> tuple[int, str]:
    return (int(route_id), route_id) if route_id.isdigit() else (10**6, route_id)


def _offset_xy(net: Network, nodes: list[int], offset_ft: float) -> np.ndarray:
    """The nodes' positions (network frame, ft) shifted `offset_ft` to the right of travel."""
    xy = np.array([[net.nodes[n].x, net.nodes[n].y] for n in nodes])
    seg = np.diff(xy, axis=0)
    norm = np.hypot(seg[:, 0], seg[:, 1])[:, None]
    seg = np.divide(seg, norm, out=np.zeros_like(seg), where=norm > 0)
    right = np.stack([seg[:, 1], -seg[:, 0]], axis=1)
    per_node = np.zeros_like(xy)
    per_node[:-1] += right
    per_node[1:] += right
    length = np.hypot(per_node[:, 0], per_node[:, 1])[:, None]
    per_node = np.divide(per_node, length, out=np.zeros_like(per_node), where=length > 0)
    return xy + offset_ft * per_node


def chevrons(xy: np.ndarray, spacing_ft: float = ARROW_SPACING_FT, length_ft: float = ARROW_LENGTH_FT,
             half_width_ft: float = ARROW_HALF_WIDTH_FT) -> list[np.ndarray]:
    """Arrowheads along a polyline (network frame, ft), pointing the way it runs:
    each `[left wing, tip, right wing]`. One every `spacing_ft`, centred along
    the line; a line shorter than that gets one in the middle."""
    seg = np.diff(xy, axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lengths)])
    total = float(cum[-1])
    if total < length_ft:
        return []
    n = max(int(total // spacing_ft), 1)
    out: list[np.ndarray] = []
    for d in (np.arange(n) + 0.5) * total / n:
        i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
        while lengths[i] == 0 and i > 0:
            i -= 1
        if lengths[i] == 0:
            continue
        u = seg[i] / lengths[i]
        tip = xy[i] + u * (d - cum[i]) + u * length_ft / 2
        back = tip - u * length_ft
        left = np.array([-u[1], u[0]]) * half_width_ft
        out.append(np.stack([back + left, tip, back - left]))
    return out


def _offset_line(net: Network, nodes: list[int], offset_ft: float) -> list[tuple[float, float]]:
    """The nodes' positions shifted `offset_ft` to the right of travel, as (lat, lon)."""
    lat, lon = net.to_latlon(_offset_xy(net, nodes, offset_ft))
    return list(zip(lat.tolist(), lon.tolist()))


def _routes_text(routes: set[str]) -> str:
    return ", ".join(sorted(routes, key=_route_key))


def _path_problems(net: Network, path: ShapePath) -> list[tuple[int, str]]:
    """(node, description) for a path's suspicious nodes."""
    s = net.settings
    out: list[tuple[int, str]] = []
    label = f"route {path.route_id} {path.shape_id}"
    far = np.flatnonzero(path.offset_ft > s.match_ft)
    for i in far:
        out.append((path.nodes[i], f"{label}: node {path.offset_ft[i]:.0f} ft from the shape "
                                   f"(at {path.dist_ft[i]:,.0f} ft)"))
    gaps = np.diff(path.dist_ft)
    for i in np.flatnonzero(gaps > JUMP_NODES * s.node_ft):
        out.append((path.nodes[i], f"{label}: next node {gaps[i]:.0f} ft further along the shape "
                                   f"(at {path.dist_ft[i]:,.0f} ft)"))
    return out


def plot_network(
    net: Network,
    geometries: Mapping[str, ShapeGeometry] | None = None,
    stop_names: Mapping[str, str] | None = None,
    grid_nodes: bool = False,
    title: str = "Street network",
    roads: Sequence[Road] = (),
) -> folium.Map:
    """The network map (see the module docstring). `geometries` (by shape key)
    adds the route layers; `stop_names` labels stops; `roads` (OSM streets) are
    drawn under everything, those near the network, as a basemap that needs no
    tiles."""
    stop_names = stop_names or {}
    basemap = providers.query_name("Esri.WorldGrayCanvas")
    fmap = folium.Map(location=ANN_ARBOR, zoom_start=13, tiles=None)
    fmap.options["maxZoom"] = MAX_ZOOM  # folium only writes it with its default tiles
    # Zoom past the basemap's own limit (its tiles are stretched) to see node-level detail.
    folium.TileLayer(basemap.build_url(), name="Basemap", control=False, max_zoom=MAX_ZOOM,
                     max_native_zoom=basemap.max_zoom,
                     attr=f"{basemap.html_attribution} | {THERIDE_CREDIT} | Traffic signals {OSM_CREDIT}").add_to(fmap)

    # Which routes and shapes use each node, for hovers.
    node_shapes: dict[int, set[str]] = defaultdict(set)
    for path in net.paths.values():
        for n in path.nodes:
            node_shapes[n].add(f"{path.route_id} {path.shape_id}")

    if roads:
        _add_streets(fmap, net, roads)

    # The same edges twice: shifted to the right of travel (both directions of a
    # street apart), and at the nodes' true positions (to check against the nodes
    # and the GTFS shapes).
    for name, offset_ft, show in (("Network: routes per edge", DRAW_OFFSET_FT, True),
                                  ("Network: true position", 0.0, False)):
        layer = folium.FeatureGroup(name=name, show=show)
        arrows: dict[str, list[list[tuple[float, float]]]] = defaultdict(list)
        for run in net.runs():
            edge = net.edges[(run[0], run[1])]
            k = min(len(edge.routes), 4)
            length = sum(net.edges[(a, b)].length_ft for a, b in zip(run[:-1], run[1:]))
            shapes = sorted(edge.shapes)
            tip = (f"routes {html.escape(_routes_text(edge.routes))}<br>{len(shapes)} shape(s): "
                   f"{html.escape(', '.join(s.rsplit(':', 1)[-1] for s in shapes))}<br>"
                   f"{length:,.0f} ft, {len(run) - 1} edges")
            xy = _offset_xy(net, run, offset_ft)
            lat, lon = net.to_latlon(xy)
            folium.PolyLine(list(zip(lat.tolist(), lon.tolist())), color=ROUTE_COUNT_COLORS[k], weight=3,
                            opacity=0.9, tooltip=tip).add_to(layer)
            for head in chevrons(xy):
                hlat, hlon = net.to_latlon(head)
                arrows[ROUTE_COUNT_COLORS[k]].append(list(zip(hlat.tolist(), hlon.tolist())))
        # One multi-line per color: thousands of separate arrow layers are slow.
        for color, heads in arrows.items():
            folium.PolyLine(heads, color=color, weight=2.5, opacity=0.95).add_to(layer)
        layer.add_to(fmap)

    junctions = folium.FeatureGroup(name="Junctions")
    stops = folium.FeatureGroup(name="Stops")
    lights = folium.FeatureGroup(name="Lights")
    for node in net.nodes:
        where = (node.lat, node.lon)
        if node.stop_id is not None:
            name = stop_names.get(node.stop_id, "")
            tip = (f"stop {html.escape(node.stop_id)} {html.escape(name)}<br>node {node.id}<br>"
                   f"routes {html.escape(_routes_text(net.routes_of_node(node.id)))}")
            folium.CircleMarker(where, radius=4, color=STOP_COLOR, fill=True, fill_opacity=0.8, weight=1,
                                tooltip=tip).add_to(stops)
        if node.light is not None:
            tip = (f"light (OSM {html.escape(', '.join(map(str, node.light)))})<br>node {node.id}<br>"
                   f"routes {html.escape(_routes_text(net.routes_of_node(node.id)))}")
            folium.CircleMarker(where, radius=4, color=LIGHT_COLOR, fill=True, fill_opacity=0.8, weight=1,
                                tooltip=tip).add_to(lights)
        if net.is_junction(node.id):
            ins = [(m, _routes_text(net.edges[(m, node.id)].routes)) for m in net.pred.get(node.id, ())]
            outs = [(m, _routes_text(net.edges[(node.id, m)].routes)) for m in net.succ.get(node.id, ())]
            tip = (f"junction, node {node.id}<br>in: {html.escape('; '.join(r for _, r in ins))}<br>"
                   f"out: {html.escape('; '.join(r for _, r in outs))}")
            folium.CircleMarker(where, radius=3, color=JUNCTION_COLOR, fill=True, fill_opacity=1.0, weight=1,
                                tooltip=tip).add_to(junctions)
    for group in (junctions, stops, lights):
        group.add_to(fmap)

    if grid_nodes:
        points = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [n.lon, n.lat]},
             "properties": {"node": n.id, "kind": n.kind}}
            for n in net.nodes
        ]}
        folium.GeoJson(
            points, name="Grid nodes", show=False,
            marker=folium.CircleMarker(radius=1.5, color="#52514e", fill=True, fill_opacity=1.0, weight=0),
            tooltip=folium.GeoJsonTooltip(fields=["node", "kind"]),
        ).add_to(fmap)

    problems = folium.FeatureGroup(name="Problems")
    found: dict[int, list[str]] = defaultdict(list)
    for path in net.paths.values():
        for n, text in _path_problems(net, path):
            found[n].append(text)
    for stop_id, nodes in duplicate_stops(net).items():
        for n in nodes:
            found[n].append(f"stop {stop_id} is on {len(nodes)} nodes heading the same way")
    dropped: list[str] = []
    for path in net.paths.values():
        dropped += [f"route {path.route_id} {path.shape_id}: stop {s}" for s in path.dropped_stops]
    for n, texts in found.items():
        node = net.nodes[n]
        tip = "<br>".join(html.escape(t) for t in texts[:8]) + (f"<br>… {len(texts) - 8} more" if len(texts) > 8 else "")
        folium.CircleMarker((node.lat, node.lon), radius=7, color=PROBLEM_COLOR, fill=False, weight=2,
                            tooltip=tip).add_to(problems)
    problems.add_to(fmap)

    if geometries:
        by_route: dict[str, list[ShapePath]] = defaultdict(list)
        for path in net.paths.values():
            by_route[path.route_id].append(path)
        for route_id in sorted(by_route, key=_route_key):
            group = folium.FeatureGroup(name=f"route {html.escape(route_id)}: GTFS shapes", show=False)
            for i, path in enumerate(sorted(by_route[route_id], key=lambda p: p.shape_id)):
                g = geometries.get(path.key)
                if g is None:
                    continue
                folium.PolyLine(g.coordinates, color=SHAPE_COLORS[i % len(SHAPE_COLORS)], weight=2, dash_array="6 6",
                                tooltip=html.escape(f"route {route_id} {path.shape_id} ({path.n_trips} trips), "
                                                    f"{path.length_ft:,.0f} ft as drawn")).add_to(group)
            group.add_to(fmap)

    lats = [n.lat for n in net.nodes]
    lons = [n.lon for n in net.nodes]
    if lats:
        fmap.fit_bounds([(min(lats), min(lons)), (max(lats), max(lons))], padding=(20, 20))
    folium.LayerControl(collapsed=False).add_to(fmap)
    _add_panel(fmap, net, len(found), dropped, title)
    return fmap


def _add_streets(fmap: folium.Map, net: Network, roads: Sequence[Road]) -> None:
    """OSM streets with a point within about `STREET_NEAR_FT` of a node, as one layer."""
    cell = STREET_NEAR_FT
    near = {(int(n.x // cell) + i, int(n.y // cell) + j) for n in net.nodes for i in (-1, 0, 1) for j in (-1, 0, 1)}
    features = []
    for road in roads:
        lat = np.array([p[0] for p in road.points])
        lon = np.array([p[1] for p in road.points])
        xy = net.to_xy(lat, lon)
        if not any((int(x // cell), int(y // cell)) in near for x, y in xy):
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[round(b, 6), round(a, 6)] for a, b in road.points]},
            "properties": {"name": road.name or road.highway, "w": STREET_WEIGHTS.get(road.highway.removesuffix("_link"), 2)},
        })
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features}, name="Streets (OSM)", control=True,
        style_function=lambda f: {"color": STREET_COLOR, "weight": f["properties"]["w"], "opacity": 0.9},
        tooltip=folium.GeoJsonTooltip(fields=["name"], labels=False), smooth_factor=1,
    ).add_to(fmap)


def _add_panel(fmap: folium.Map, net: Network, n_problem_nodes: int, dropped: list[str], title: str) -> None:
    s = net.settings
    stats = "".join(f"<tr><td>{html.escape(k)}</td><td>{v:,.1f}</td></tr>" if isinstance(v, float) and not v.is_integer()
                    else f"<tr><td>{html.escape(k)}</td><td>{int(v):,}</td></tr>" for k, v in net.stats().items())
    rows = []
    for path in sorted(net.paths.values(), key=lambda p: (_route_key(p.route_id), p.shape_id)):
        gaps = np.diff(path.dist_ft)
        rows.append(
            f"<tr><td>{html.escape(path.route_id)}</td><td>{html.escape(path.shape_id)}</td><td>{path.n_trips}</td>"
            f"<td>{path.length_ft:,.0f}</td><td>{len(path.nodes):,}</td>"
            f"<td>{100 * net.shared_fraction(path):.0f}%</td><td>{path.offset_ft.max():.0f}</td>"
            f"<td>{gaps.max() if len(gaps) else 0:.0f}</td><td>{len(path.stops)}</td>"
            f"<td>{len(path.dropped_stops)}</td><td>{len(path.lights)}</td></tr>")
    legend = " &nbsp; ".join(
        f'<span style="color:{c}">&#9644;</span> {k}{"+" if k == 4 else ""} route{"s" if k > 1 else ""}'
        for k, c in ROUTE_COUNT_COLORS.items())
    legend += (f' &nbsp; <span style="color:{STOP_COLOR}">&#9679;</span> stop'
               f' &nbsp; <span style="color:{LIGHT_COLOR}">&#9679;</span> light'
               f' &nbsp; <span style="color:{JUNCTION_COLOR}">&#9679;</span> junction'
               f' &nbsp; <span style="color:{PROBLEM_COLOR}">&#9711;</span> problem')
    dropped_html = ("<p>Stops with no node: " + html.escape("; ".join(dropped)) + "</p>") if dropped else ""
    panel = f"""
    <style>
      .network-panel {{ position: fixed; left: 10px; bottom: 24px; z-index: 1000; max-width: min(95vw, 900px);
        max-height: 60vh; overflow: auto; background: #fcfcfb; color: #0b0b0b; padding: 6px 10px;
        border-radius: 6px; box-shadow: 0 1px 5px rgba(0,0,0,0.4); font: 12px/1.35 sans-serif; }}
      .network-panel table {{ border-collapse: collapse; margin: 4px 0; }}
      .network-panel th, .network-panel td {{ padding: 2px 6px; border-bottom: 1px solid #e0dfdb; text-align: right; }}
      .network-panel td:nth-child(-n+2), .network-panel th:nth-child(-n+2) {{ text-align: left; }}
      .network-panel th {{ color: #52514e; font-weight: 600; }}
      .network-panel summary {{ cursor: pointer; font-weight: 600; }}
    </style>
    <details class="network-panel" open>
      <summary>{html.escape(title)}</summary>
      <p>{legend}<br>Arrowheads point the way buses drive; each direction is drawn {DRAW_OFFSET_FT:g} ft to the right of travel
      (the "true position" layer draws them through the nodes). Nodes every {s.node_ft:g} ft; shapes match a
      node within {s.match_ft:g} ft and {s.match_angle_deg:g}&deg;. {n_problem_nodes} problem node(s).</p>
      {dropped_html}
      <details><summary>Network</summary><table>{stats}</table></details>
      <details open><summary>Shapes</summary><table>
        <tr><th>route</th><th>shape</th><th>trips</th><th>length ft</th><th>nodes</th><th>shared</th>
        <th>max offset ft</th><th>max jump ft</th><th>stops</th><th>dropped</th><th>lights</th></tr>
        {''.join(rows)}
      </table></details>
    </details>
    """
    cast(Figure, fmap.get_root()).html.add_child(folium.Element(panel))
