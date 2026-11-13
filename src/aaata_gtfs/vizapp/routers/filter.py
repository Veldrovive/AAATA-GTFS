"""`/api/filter`: the bootstrap filter over a trip, forecasts from its pings, smoothed paths."""

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Response

from aaata_gtfs.vizapp import adapter
from aaata_gtfs.vizapp.binpack import quantize_density
from aaata_gtfs.vizapp.routers.common import binary, finite_or_none
from aaata_gtfs.vizapp.schemas import (
    FilterMeta, FilterRequest, ForecastMeta, ForecastRequest, PingMeta, SmoothMeta, SmoothRequest,
)
from aaata_gtfs.vizapp.state import AppState, get_state

router = APIRouter(prefix="/api", tags=["filter"])


def _check_trip(state: AppState, trip: adapter.TripData) -> None:
    if trip.duration_s > state.limits.max_trip_s:
        raise HTTPException(400, f"the trip lasts {trip.duration_s} s; the replay's limit is {state.limits.max_trip_s}")


@router.post("/filter", response_class=Response)
def run_filter(req: FilterRequest, state: AppState = Depends(get_state)) -> Response:
    """The filter's record (binary; see `FilterMeta`). Keeps the run for forecasts."""
    lim = state.limits
    m = state.model(req.model_id)
    trip = state.trip(req.model_id, req.trip_key)
    _check_trip(state, trip)
    with state.computing():
        run = adapter.run_filter(m, trip, req.n, req.seed, lim.n_bins, lim.threads)
    run_id = state.add_run(req.model_id, req.trip_key, run)
    k = min(req.n, lim.max_ping_samples)
    dq, dmax = quantize_density(run.density)
    meta = FilterMeta(
        run_id=run_id, trip_key=req.trip_key, n=req.n, n_steps=run.n_steps, sigma_ft=m.sigma_ft, log_lik=run.log_lik,
        pings=[PingMeta(step=p.step, y_ft=p.y_ft, ess=finite_or_none(p.ess), log_lik_inc=finite_or_none(p.log_lik_inc))
               for p in run.pings],
        bins_ft=run.bins.tolist(), seconds=run.seconds,
    )
    return binary(meta, {
        "density": dq, "density_max": dmax, "quantiles": run.quantiles, "mode_frac": run.mode_frac,
        "prior_x": np.stack([p.prior_x[:k] for p in run.pings]),
        "post_x": np.stack([p.post_x[:k] for p in run.pings]),
        "prior_mode": np.stack([p.prior_mode[:k] for p in run.pings]),
        "post_mode": np.stack([p.post_mode[:k] for p in run.pings]),
    })


@router.post("/filter/{run_id}/forecast", response_class=Response)
def forecast(run_id: str, req: ForecastRequest, state: AppState = Depends(get_state)) -> Response:
    """Position distributions from a ping onwards, with no further observations (binary; see `ForecastMeta`)."""
    model_id, trip_key, run = state.run(run_id)
    if req.ping_index >= len(run.pings):
        raise HTTPException(400, f"the run has {len(run.pings)} pings")
    m = state.model(model_id)
    trip = state.trip(model_id, trip_key)
    with state.computing():
        fc = adapter.forecast(m, run, trip, req.ping_index, req.horizon_s, req.seed, state.limits.threads)
    dq, dmax = quantize_density(fc.density)
    meta = ForecastMeta(run_id=run_id, ping_index=req.ping_index, origin_step=fc.origin_step, horizon_s=req.horizon_s,
                        seconds=fc.seconds)
    return binary(meta, {"density": dq, "density_max": dmax, "quantiles": fc.quantiles})


@router.post("/smooth", response_class=Response)
def smooth(req: SmoothRequest, state: AppState = Depends(get_state)) -> Response:
    """Paths from the smoothing distribution (conditional particle filter sweeps; binary, see `SmoothMeta`)."""
    m = state.model(req.model_id)
    trip = state.trip(req.model_id, req.trip_key)
    _check_trip(state, trip)
    with state.computing():
        paths, seconds = adapter.smoothed_paths(m, trip, req.n, req.m, req.seed, state.limits.threads)
    return binary(SmoothMeta(trip_key=req.trip_key, n=req.n, m=len(paths), seconds=seconds), {"paths": paths})
