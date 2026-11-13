"""The app's shared state: models, caches of trips and filter runs, and the
limit on concurrent computations."""

import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import HTTPException, Request

from aaata_gtfs.vizapp import adapter
from aaata_gtfs.vizapp.limits import LIMITS, Limits
from aaata_gtfs.vizapp.registry import ModelRegistry


@dataclass
class AppState:
    data_path: Path
    registry: ModelRegistry
    limits: Limits = LIMITS
    trips: dict[tuple[str, str], adapter.TripData] = field(default_factory=dict)
    real_lists: dict[tuple[str, float, float], tuple[list[adapter.TripData], dict[str, int]]] = field(
        default_factory=dict)
    runs: OrderedDict[str, tuple[str, str, adapter.FilterRun]] = field(default_factory=OrderedDict)
    _slots: threading.BoundedSemaphore = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self._slots = threading.BoundedSemaphore(self.limits.max_concurrent)

    @contextmanager
    def computing(self) -> Iterator[None]:
        """Hold one of the computation slots (waits up to 60 s, else 503)."""
        if not self._slots.acquire(timeout=60):
            raise HTTPException(503, "busy: too many computations running")
        try:
            yield
        finally:
            self._slots.release()

    def model(self, model_id: str) -> adapter.ModelData:
        if model_id not in self.registry.sources:
            raise HTTPException(404, f"no model {model_id!r}")
        try:
            return self.registry.get(model_id)
        except adapter.ModelError as e:
            raise HTTPException(422, f"model {model_id!r} can't be built: {e}") from e

    def trip(self, model_id: str, key: str) -> adapter.TripData:
        """A cached trip; simulated trips (`sim:<seed>`) are made on demand."""
        with self._lock:
            trip = self.trips.get((model_id, key))
        if trip is not None:
            return trip
        if key.startswith("sim:"):
            try:
                seed = int(key[4:])
            except ValueError as e:
                raise HTTPException(400, f"bad trip key {key!r}") from e
            trip = adapter.simulated_trip(self.model(model_id), seed)
            with self._lock:
                self.trips[(model_id, key)] = trip
            return trip
        raise HTTPException(404, f"trip {key!r} isn't loaded; list the real trips for its date range first")

    def remember_trips(self, model_id: str, trips: list[adapter.TripData]) -> None:
        with self._lock:
            for t in trips:
                self.trips[(model_id, t.key)] = t

    def add_run(self, model_id: str, trip_key: str, run: adapter.FilterRun) -> str:
        run_id = uuid.uuid4().hex[:12]
        with self._lock:
            self.runs[run_id] = (model_id, trip_key, run)
            while len(self.runs) > self.limits.max_runs:
                self.runs.popitem(last=False)
        return run_id

    def run(self, run_id: str) -> tuple[str, str, adapter.FilterRun]:
        with self._lock:
            found = self.runs.get(run_id)
        if found is None:
            raise HTTPException(404, f"filter run {run_id!r} has expired; run the filter again")
        return found


def get_state(request: Request) -> AppState:
    return request.app.state.viz
