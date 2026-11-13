"""`/api/simulate`: N buses simulated forward from a chosen start."""

import math

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Response

from aaata_gtfs.vizapp import adapter
from aaata_gtfs.vizapp.binpack import quantize_density, quantize_positions
from aaata_gtfs.vizapp.routers.common import binary
from aaata_gtfs.vizapp.schemas import ScheduleSpec, SimulateMeta, SimulateRequest
from aaata_gtfs.vizapp.state import AppState, get_state

router = APIRouter(prefix="/api", tags=["simulate"])


def schedule_clock(state: AppState, m: adapter.ModelData, spec: ScheduleSpec) -> tuple[np.ndarray, bool]:
    """Each stop's scheduled departure on the schedule's clock (nan: none),
    and whether the clock is epoch seconds."""
    n_stops = len(m.stops)
    if spec.kind == "none":
        return np.full(n_stops, np.nan), False
    if spec.kind == "nominal":
        return spec.slack * np.asarray(m.nominal_departures, dtype=float), False
    if spec.trip_id is None or spec.service_date is None:
        raise HTTPException(400, "a trip schedule needs trip_id and service_date")
    for t in adapter.scheduled_trips(m, state.data_path, spec.service_date):
        if t.trip_id == spec.trip_id:
            return t.departures_ts, True
    raise HTTPException(404, f"no trip {spec.trip_id} on {spec.service_date} with this shape and stop list")


def start_and_steps(m: adapter.ModelData, clock: np.ndarray, start_ft: float, lateness_s: float,
                    start_clock: float | None) -> tuple[float | None, np.ndarray]:
    """The start on the schedule's clock and the stops' scheduled departure steps from it."""
    no_hold = adapter.no_hold()
    ok = np.isfinite(clock)
    if not ok.any():
        return start_clock, np.full(len(clock), no_hold, dtype=int)
    if start_clock is None:
        dists = np.array([e.dist_ft for e in m.stops])[ok]
        start_clock = float(np.interp(start_ft, dists, clock[ok])) + lateness_s
    steps = np.where(ok, np.ceil(np.nan_to_num(clock) - start_clock), no_hold).astype(int)
    return start_clock, steps


@router.post("/simulate", response_class=Response)
def simulate(req: SimulateRequest, state: AppState = Depends(get_state)) -> Response:
    """Particles over time (binary; see `SimulateMeta`)."""
    lim = state.limits
    m = state.model(req.model_id)
    if req.start_ft > m.length_ft:
        raise HTTPException(400, f"start_ft is past the end of the route ({m.length_ft:.0f} ft)")
    clock, epoch = schedule_clock(state, m, req.schedule)
    start_clock, sched = start_and_steps(m, clock, req.start_ft, req.lateness_s, req.start_clock)
    with state.computing():
        try:
            frames = adapter.simulate(m, req.start_ft, req.start_mode, sched, req.n, req.horizon_s, req.seed,
                                      req.engine, lim.threads)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
    stride = max(1, math.ceil((req.horizon_s + 1) * req.n / lim.max_sent_values))
    x = frames.x[::stride]
    xq, ft_per_unit = quantize_positions(x, m.length_ft)
    bins = np.linspace(0, m.length_ft, lim.n_bins + 1)
    density = adapter.histograms(frames.x, m.length_ft, lim.n_bins)
    dq, dmax = quantize_density(density)
    quant = np.quantile(frames.x, adapter.QUANTILES, axis=1).T.astype(np.float32)
    meta = SimulateMeta(
        n=req.n, horizon_s=req.horizon_s, stride=stride, n_frames=len(x), ft_per_unit=ft_per_unit,
        engine=frames.engine, start_ft=req.start_ft, start_mode=req.start_mode, start_clock=start_clock,
        clock_is_epoch=epoch, sched_steps=sched.tolist(), bins_ft=bins.tolist(), seconds=frames.seconds,
    )
    return binary(meta, {
        "x": xq, "mode": frames.mode[::stride].astype(np.uint8), "density": dq, "density_max": dmax,
        "quantiles": quant, "reached": np.round(frames.reached * 255).astype(np.uint8),
        "departed": np.round(frames.departed * 255).astype(np.uint8),
    })
