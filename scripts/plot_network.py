"""
Builds the street network shared by routes (notebook plan P002) from a static
GTFS version's shapes and writes an HTML map of it to check by eye: edges
colored by how many routes drive them (each direction on its own side),
junctions, stops, lights, problem spots, and each route's GTFS shapes.

    uv run scripts/plot_network.py --routes 4,104 --serve
"""
import argparse
import logging
import sys
import time
from pathlib import Path

from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, db_path
from aaata_gtfs.model.network import (
    MATCH_ANGLE_DEG, MATCH_FT, NODE_FT, NetworkSettings, build_network, duplicate_stops, static_shapes,
)
from aaata_gtfs.osm import latest_roads_blob, latest_signals_blob, load_roads, load_signals
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs
from aaata_gtfs.visualization.network_map import plot_network
from aaata_gtfs.visualization.serve import DEFAULT_SERVE_PORT, serve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help=f"Data directory (default: {DATA_PATH})")
    parser.add_argument("--routes", help="Comma-separated route ids (default: all)")
    parser.add_argument("--static-version", help="Static GTFS version id (default: the latest fetched)")
    parser.add_argument("--node-ft", type=float, default=NODE_FT, help=f"Node spacing, ft (default: {NODE_FT:g})")
    parser.add_argument("--match-ft", type=float, default=MATCH_FT,
                        help=f"A shape this close to a node, heading the same way, is on it (default: {MATCH_FT:g})")
    parser.add_argument("--match-angle-deg", type=float, default=MATCH_ANGLE_DEG,
                        help=f"... within this angle (default: {MATCH_ANGLE_DEG:g})")
    parser.add_argument("--grid-nodes", action="store_true", help="Add a layer with every node (heavy for all routes)")
    parser.add_argument("--out", type=Path, help="Output HTML (default: <data>/network.html)")
    parser.add_argument("--serve", action="store_true", help="Serve the map on localhost")
    parser.add_argument("--port", type=int, default=DEFAULT_SERVE_PORT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")

    path = db_path(args.data_path)
    if not path.exists():
        sys.exit(f"no database at {path}")
    session = db.connect(path, read_only=True)
    static = StaticGtfs(session)
    version = args.static_version or static.latest_version()
    if version is None:
        sys.exit("no static GTFS loaded")
    resolver = GeometryResolver(session, static, args.data_path)
    routes = args.routes.split(",") if args.routes else None
    blob = latest_signals_blob(args.data_path)
    signals = load_signals(blob) if blob is not None else []
    if blob is None:
        print("no OSM signals (scripts/fetch_osm_signals.py): no lights")

    t0 = time.monotonic()
    shapes = static_shapes(static, resolver, version, routes)
    if not shapes:
        sys.exit("no shapes for those routes")
    settings = NetworkSettings(args.node_ft, args.match_ft, args.match_angle_deg)
    net = build_network(shapes, signals, settings)
    print(f"static version {version}: {len(shapes)} shapes of {len({s.route_id for s in shapes})} routes, "
          f"built in {time.monotonic() - t0:.1f} s")
    for key, value in net.stats().items():
        print(f"  {key}: {value:,.1f}" if not float(value).is_integer() else f"  {key}: {int(value):,}")
    multi = sorted(duplicate_stops(net))
    if multi:
        print(f"  stops on more than one node heading the same way: {len(multi)} "
              f"({', '.join(multi[:10])}{' …' if len(multi) > 10 else ''})")

    names = {stop_id: stop.name or "" for stop_id, stop in static.stops(version).items()}
    title = f"Street network: {'routes ' + args.routes if args.routes else 'all routes'} (static {version})"
    roads_blob = latest_roads_blob(args.data_path)
    roads = load_roads(roads_blob) if roads_blob is not None else []
    if roads_blob is None:
        print("no OSM streets (scripts/fetch_osm_roads.py): the map relies on its basemap tiles")
    fmap = plot_network(net, {s.key: s.geometry for s in shapes}, names, args.grid_nodes, title, roads)
    out = args.out or args.data_path / "network.html"
    fmap.save(str(out))
    print(f"wrote {out}")
    if args.serve:
        serve(out, args.port)


if __name__ == "__main__":
    main()
