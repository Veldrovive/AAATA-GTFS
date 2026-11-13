"""`/api/meta`: credits, display modes and limits."""

from dataclasses import asdict

from fastapi import APIRouter, Depends

from aaata_gtfs.config import LOCAL_TZ, THERIDE_CREDIT
from aaata_gtfs.osm import OSM_CREDIT
from aaata_gtfs.vizapp.adapter import DISPLAY_MODES, QUANTILES
from aaata_gtfs.vizapp.schemas import Limits, Meta
from aaata_gtfs.vizapp.state import AppState, get_state

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/meta")
def meta(state: AppState = Depends(get_state)) -> Meta:
    lim = asdict(state.limits)
    return Meta(
        credits=[THERIDE_CREDIT, f"Traffic signals: {OSM_CREDIT}"],
        display_modes=list(DISPLAY_MODES),
        quantiles=list(QUANTILES),
        limits=Limits(**{k: lim[k] for k in Limits.model_fields}),
        local_tz=str(LOCAL_TZ),
    )
