"""`/api/models`: the models on offer, their layouts and parameters."""

from fastapi import APIRouter, Depends, HTTPException

from aaata_gtfs.vizapp import adapter
from aaata_gtfs.vizapp.registry import ModelSource
from aaata_gtfs.vizapp.routers.common import as_list, finite_or_none
from aaata_gtfs.vizapp.schemas import Element, Geometry, ModelDetail, ModelSummary, ScheduledTripOut
from aaata_gtfs.vizapp.state import AppState, get_state

router = APIRouter(prefix="/api/models", tags=["models"])


def _summary(s: ModelSource, error: str | None) -> ModelSummary:
    return ModelSummary(id=s.id, name=s.name, kind=s.kind, which=s.which, description=s.description,
                        params_path=str(s.params_path), error=error)


@router.get("")
def list_models(state: AppState = Depends(get_state)) -> list[ModelSummary]:
    return [_summary(s, state.registry.status(s.id)) for s in state.registry.sources.values()]


@router.get("/{model_id}")
def model_detail(model_id: str, state: AppState = Depends(get_state)) -> ModelDetail:
    with state.computing():
        m = state.model(model_id)
    s = state.registry.sources[model_id]
    g = m.geometry
    return ModelDetail(
        **_summary(s, None).model_dump(),
        key=m.key,
        length_ft=m.length_ft,
        elements=[Element(kind=e.kind, dist_ft=e.dist_ft, ref=e.ref, index=e.index, stop_sequence=e.stop_sequence,
                          name=e.name, code=e.code, lat=e.lat, lon=e.lon) for e in m.elements],
        geometry=None if g is None else Geometry(lat=as_list(g.lat), lon=as_list(g.lon), dist_ft=as_list(g.dist_ft)),
        params=m.param_summary,
        sigma_ft=m.sigma_ft,
        outlier=m.outlier,
        nominal_departures_s=as_list(m.nominal_departures),
        route_id=m.route_id,
        shape_id=m.shape_id,
        static_version=m.static_version,
        data_range=adapter.data_time_range(state.data_path) if m.shape_id is not None else None,
    )


@router.get("/{model_id}/schedules")
def schedules(model_id: str, service_date: str, state: AppState = Depends(get_state)) -> list[ScheduledTripOut]:
    """Static trips on the model's shape running on `service_date` (YYYYMMDD)."""
    if len(service_date) != 8 or not service_date.isdigit():
        raise HTTPException(400, "service_date is YYYYMMDD")
    m = state.model(model_id)
    with state.computing():
        trips = adapter.scheduled_trips(m, state.data_path, service_date)
    return [ScheduledTripOut(trip_id=t.trip_id, service_date=t.service_date, headsign=t.headsign,
                             departures_ts=[finite_or_none(x) for x in t.departures_ts]) for t in trips]
