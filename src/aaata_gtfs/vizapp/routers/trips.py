"""`/api/models/{id}/trips`: trips to replay, simulated from the model or real from the database."""

import time

from fastapi import APIRouter, Depends, HTTPException, Query

from aaata_gtfs.vizapp import adapter
from aaata_gtfs.vizapp.routers.common import as_list
from aaata_gtfs.vizapp.schemas import TripDetail, TripList, TripSummary
from aaata_gtfs.vizapp.state import AppState, get_state

router = APIRouter(prefix="/api/models/{model_id}", tags=["trips"])


def _summary(t: adapter.TripData) -> TripSummary:
    return TripSummary(key=t.key, source="simulated" if t.key.startswith("sim:") else "real", n_pings=len(t.steps),
                       duration_s=t.duration_s, start_ts=t.start_ts, trip_id=t.trip_id, service_date=t.service_date,
                       vehicle_id=t.vehicle_id)


@router.get("/trips/simulated")
def simulated(model_id: str, first: int = Query(0, ge=0), count: int = Query(10, ge=1, le=50),
              state: AppState = Depends(get_state)) -> TripList:
    """Trips simulated from the model (exact simulator), seeds `first` …"""
    t0 = time.perf_counter()
    with state.computing():
        trips = [state.trip(model_id, f"sim:{seed}") for seed in range(first, first + count)]
    return TripList(trips=[_summary(t) for t in trips], seconds=time.perf_counter() - t0)


@router.get("/trips/real")
def real(model_id: str, start: float, end: float, trim: bool = True,
         state: AppState = Depends(get_state)) -> TripList:
    """Real trips on the model's shape between `start` and `end` (epoch s),
    reconstructed from the read-only database (slow the first time: tens of
    seconds a day)."""
    m = state.model(model_id)
    if m.shape_id is None:
        raise HTTPException(400, "real trips need a model on a real shape")
    if not 0 < end - start <= state.limits.max_real_days * 86400:
        raise HTTPException(400, f"the range must be positive and at most {state.limits.max_real_days:g} days")
    key = (model_id, float(start), float(end) + (0.5 if trim else 0.0))
    t0 = time.perf_counter()
    cached = state.real_lists.get(key)
    if cached is None:
        with state.computing():
            cached = adapter.real_trips(m, state.data_path, start, end, trim)
        state.real_lists[key] = cached
    trips, counts = cached
    state.remember_trips(model_id, trips)
    return TripList(trips=[_summary(t) for t in trips], counts=counts, seconds=time.perf_counter() - t0)


@router.get("/trip")
def trip(model_id: str, key: str, state: AppState = Depends(get_state)) -> TripDetail:
    t = state.trip(model_id, key)
    return TripDetail(
        **_summary(t).model_dump(),
        steps=as_list(t.steps), dist_ft=as_list(t.dist_ft), sched_steps=as_list(t.sched_steps),
        true_dist_ft=None if t.true_dist_ft is None else [round(float(x), 1) for x in t.true_dist_ft],
        true_mode=None if t.true_mode is None else as_list(t.true_mode),
    )
