"""A cache of the prepared trips, because reconstructing them takes minutes and
gives the same result for the same database, settings and code.

Entries live in `<data>/cache/trips/<key>.pkl`. The key hashes the database file,
the settings that decide the trips, and the source of the modules that build them,
so a new pull or a change to that code misses the cache by itself. Nothing removes
old entries; deleting the folder is always safe.
"""

import hashlib
import json
import logging
import os
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

PACKAGE = Path(__file__).resolve().parents[1]
#: The modules whose code decides the prepared trips.
SOURCES = (
    "db.py", "geometry.py", "models.py", "osm.py", "queries.py", "service_dates.py", "shapes.py", "static_gtfs.py",
    "trips.py", "model/chain.py", "model/data.py", "model/layout.py", "model/network.py",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def source_sha256(package: Path = PACKAGE) -> str:
    """One hash over the source of `SOURCES`."""
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode())
        digest.update((package / name).read_bytes())
    return digest.hexdigest()


def cache_key(database: Path, settings: Mapping[str, object]) -> str:
    """The entry for this database file, these settings (JSON-able) and this code."""
    parts = [file_sha256(database), json.dumps(settings, sort_keys=True), source_sha256()]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:24]


def cache_path(data_path: Path, key: str) -> Path:
    return data_path / "cache" / "trips" / f"{key}.pkl"


def load_cached(path: Path) -> Any | None:
    """The stored value, or None if there is none or it can't be read."""
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None
    except (OSError, EOFError, AttributeError, ImportError, pickle.UnpicklingError) as e:
        log.warning("ignoring the unreadable trip cache %s: %s", path, e)
        return None


def save_cached(path: Path, value: object) -> None:
    """Store atomically, so an interrupted write leaves no partial entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
