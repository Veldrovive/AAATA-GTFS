"""Request and response schemas (pydantic). Bulky arrays go in binary
responses (`binpack`), whose JSON `meta` is one of the `*Meta` models here.
Units: distances in feet along the shape, times in seconds (steps), epoch
seconds for clock times."""

from typing import Literal

from pydantic import BaseModel, Field

from aaata_gtfs.vizapp.limits import LIMITS


class Limits(BaseModel):
    max_particles: int
    max_horizon_s: int
    max_filter_particles: int
    max_trip_s: int
    max_forecast_s: int
    max_smooth_particles: int
    max_smooth_paths: int
    max_real_days: float
    n_bins: int


class Meta(BaseModel):
    credits: list[str]
    display_modes: list[str]
    quantiles: list[float]
    limits: Limits
    local_tz: str


class ModelSummary(BaseModel):
    id: str
    name: str
    kind: Literal["synthetic", "real"]
    which: Literal["fitted", "true"]
    description: str
    params_path: str
    error: str | None = None


class Element(BaseModel):
    kind: Literal["stop", "light"]
    dist_ft: float
    ref: str
    index: int
    stop_sequence: int | None = None
    name: str | None = None
    code: str | None = None
    lat: float | None = None
    lon: float | None = None


class Geometry(BaseModel):
    lat: list[float]
    lon: list[float]
    dist_ft: list[float]


class ModelDetail(ModelSummary):
    key: str
    length_ft: float
    elements: list[Element]
    geometry: Geometry | None
    params: dict[str, dict[str, list[float] | float]]
    sigma_ft: float
    outlier: float
    nominal_departures_s: list[float]
    route_id: str | None
    shape_id: str | None
    static_version: str | None
    data_range: tuple[float, float] | None = None


class ScheduleSpec(BaseModel):
    """Scheduled departures for holds: none, the model's nominal schedule
    (no-hold departure times stretched by `slack`, first departure at 0), or a
    static trip on the shape (real models)."""

    kind: Literal["none", "nominal", "trip"] = "nominal"
    slack: float = Field(1.1, gt=0.1, le=5)
    trip_id: str | None = None
    service_date: str | None = None


class SimulateRequest(BaseModel):
    model_id: str
    start_ft: float = Field(ge=0)
    start_mode: Literal["moving", "light", "dwell", "hold"] = "moving"
    n: int = Field(1000, ge=1, le=LIMITS.max_particles)
    horizon_s: int = Field(600, ge=1, le=LIMITS.max_horizon_s)
    seed: int = 0
    engine: Literal["auto", "exact", "vectorised"] = "auto"
    schedule: ScheduleSpec = ScheduleSpec()
    #: Seconds behind schedule at the start (if `start_clock` is None): the
    #: start is the schedule's time at `start_ft` plus this.
    lateness_s: float = 0.0
    #: The start on the schedule's clock (epoch s for a trip, s from its first
    #: departure for the nominal schedule).
    start_clock: float | None = None


class SimulateMeta(BaseModel):
    """Arrays: `x` `[F, N]` uint16 (times `ft_per_unit`), `mode` `[F, N]` uint8
    (frames every `stride` s), `density` `[T + 1, B]` uint8 (each row scaled
    to its max, `density_max`), `quantiles` `[T + 1, Q]` float32,
    `reached` / `departed` `[n_stops, T + 1]` uint8 (fraction × 255)."""

    n: int
    horizon_s: int
    stride: int
    n_frames: int
    ft_per_unit: float
    engine: str
    start_ft: float
    start_mode: str
    start_clock: float | None
    clock_is_epoch: bool
    sched_steps: list[int]
    bins_ft: list[float]
    seconds: float


class TripSummary(BaseModel):
    key: str
    source: Literal["simulated", "real"]
    n_pings: int
    duration_s: int
    start_ts: float | None = None
    trip_id: str | None = None
    service_date: str | None = None
    vehicle_id: str | None = None


class TripList(BaseModel):
    trips: list[TripSummary]
    counts: dict[str, int] = {}
    seconds: float = 0.0


class TripDetail(TripSummary):
    steps: list[int]
    dist_ft: list[float]
    sched_steps: list[int]
    true_dist_ft: list[float] | None = None
    true_mode: list[int] | None = None


class ScheduledTripOut(BaseModel):
    trip_id: str
    service_date: str
    headsign: str | None
    departures_ts: list[float | None]


class FilterRequest(BaseModel):
    model_id: str
    trip_key: str
    n: int = Field(1000, ge=10, le=LIMITS.max_filter_particles)
    seed: int = 0


class PingMeta(BaseModel):
    step: int
    y_ft: float
    ess: float | None
    log_lik_inc: float | None


class FilterMeta(BaseModel):
    """Arrays: `density` `[T + 1, B]` uint8 (rows scaled to `density_max`),
    `quantiles` `[T + 1, Q]`, `mode_frac` `[T + 1, M]` float32, and per ping
    `prior_x`, `post_x` `[P, K]` float32 and `prior_mode`, `post_mode` `[P, K]`
    uint8 (K = min(n, the sample cap))."""

    run_id: str
    trip_key: str
    n: int
    n_steps: int
    sigma_ft: float
    log_lik: float
    pings: list[PingMeta]
    bins_ft: list[float]
    seconds: float


class ForecastRequest(BaseModel):
    ping_index: int = Field(ge=0)
    horizon_s: int = Field(600, ge=1, le=LIMITS.max_forecast_s)
    seed: int = 0


class ForecastMeta(BaseModel):
    """Arrays: `density` `[H + 1, B]` uint8 (rows scaled to `density_max`), `quantiles` `[H + 1, Q]`."""

    run_id: str
    ping_index: int
    origin_step: int
    horizon_s: int
    seconds: float


class SmoothRequest(BaseModel):
    model_id: str
    trip_key: str
    n: int = Field(100, ge=10, le=LIMITS.max_smooth_particles)
    m: int = Field(5, ge=1, le=LIMITS.max_smooth_paths)
    seed: int = 0


class SmoothMeta(BaseModel):
    """Arrays: `paths` `[m, T + 1]` float32 (ft)."""

    trip_key: str
    n: int
    m: int
    seconds: float
