"""
Fetches streets from OpenStreetMap (one Overpass API query over the area of the
newest static feed's shapes) and saves the response as a dated blob under
<data>/blobs/osm/roads/. Maps draw them under the network, since hosted pages
can't load map tiles. Run it rarely, by hand; maps read the latest blob.
"""
import argparse
import asyncio
import sys
import time
from pathlib import Path

from sqlalchemy import select

from aaata_gtfs import db
from aaata_gtfs import models as m
from aaata_gtfs.config import DATA_PATH, db_path, ensure_data_dir
from aaata_gtfs.http import make_client
from aaata_gtfs.osm import fetch_roads, parse_roads, put_roads, roads_query, shapes_bbox
from aaata_gtfs.static_gtfs import StaticGtfs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch OSM streets for the area TheRide's shapes cover.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help=f"Data directory (default: {DATA_PATH})")
    parser.add_argument("--dry-run", action="store_true", help="Print the query and exit")
    args = parser.parse_args()

    path = db_path(args.data_path)
    if not path.exists():
        sys.exit(f"no database at {path}")
    session = db.connect(path, read_only=True)
    version = StaticGtfs(session).latest_version()
    if version is None:
        sys.exit("no static feed loaded")
    sp = m.columns(m.StaticShapePoint)
    points = [(lat, lon) for lat, lon in db.rows(session, select(sp.lat, sp.lon).where(sp.static_version == version))]
    bbox = shapes_bbox(points)
    if args.dry_run:
        print(roads_query(bbox))
        return

    async def fetch() -> bytes:
        async with make_client() as client:
            return await fetch_roads(client, bbox)

    fetched_at = time.time()
    payload = asyncio.run(fetch())
    relpath = put_roads(payload, fetched_at, ensure_data_dir(args.data_path))
    roads = parse_roads(payload)
    print(f"{len(roads)} streets ({sum(len(r.points) for r in roads):,} points, {len(payload) / 1e6:.1f} MB) -> {relpath}")


if __name__ == "__main__":
    main()
