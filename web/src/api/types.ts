// Mirrors aaata_gtfs/vizapp/schemas.py. Distances in feet along the shape,
// times in seconds (steps); clock times in epoch seconds.

import type { NdArray } from "./binpack";

export interface Limits {
  max_particles: number;
  max_horizon_s: number;
  max_filter_particles: number;
  max_trip_s: number;
  max_forecast_s: number;
  max_smooth_particles: number;
  max_smooth_paths: number;
  max_real_days: number;
  n_bins: number;
}

export interface Meta {
  credits: string[];
  display_modes: string[];
  quantiles: number[];
  limits: Limits;
  local_tz: string;
}

export interface ModelSummary {
  id: string;
  name: string;
  kind: "synthetic" | "real";
  which: "fitted" | "true";
  description: string;
  params_path: string;
  error: string | null;
}

export interface Element {
  kind: "stop" | "light";
  dist_ft: number;
  ref: string;
  index: number;
  stop_sequence: number | null;
  name: string | null;
  code: string | null;
  lat: number | null;
  lon: number | null;
}

export interface Geometry {
  lat: number[];
  lon: number[];
  dist_ft: number[];
}

export interface ParamSummary {
  segments: {
    start_ft: number[];
    length_ft: number[];
    moving_mph: number[];
    effective_mph: number[];
    step_sigma: number[];
    queue_entry: number[];
  };
  lights: { p_red: number[]; mean_red_wait_s: number[]; median_queue_ft: number[] };
  stops: { p_stop: number[]; mean_dwell_s: number[]; p_hold: number[] };
  scalars: Record<string, number>;
}

export interface ModelDetail extends ModelSummary {
  key: string;
  length_ft: number;
  elements: Element[];
  geometry: Geometry | null;
  params: ParamSummary;
  sigma_ft: number;
  outlier: number;
  nominal_departures_s: number[];
  route_id: string | null;
  shape_id: string | null;
  static_version: string | null;
  data_range: [number, number] | null;
}

export type StartMode = "moving" | "light" | "dwell" | "hold";
export type Engine = "auto" | "exact" | "vectorised";

export interface ScheduleSpec {
  kind: "none" | "nominal" | "trip";
  slack?: number;
  trip_id?: string | null;
  service_date?: string | null;
}

export interface SimulateRequest {
  model_id: string;
  start_ft: number;
  start_mode: StartMode;
  n: number;
  horizon_s: number;
  seed: number;
  engine: Engine;
  schedule: ScheduleSpec;
  lateness_s: number;
  start_clock?: number | null;
}

export interface SimulateMeta {
  n: number;
  horizon_s: number;
  stride: number;
  n_frames: number;
  ft_per_unit: number;
  engine: string;
  start_ft: number;
  start_mode: string;
  start_clock: number | null;
  clock_is_epoch: boolean;
  sched_steps: number[];
  bins_ft: number[];
  seconds: number;
}

export interface TripSummary {
  key: string;
  source: "simulated" | "real";
  n_pings: number;
  duration_s: number;
  start_ts: number | null;
  trip_id: string | null;
  service_date: string | null;
  vehicle_id: string | null;
}

export interface TripList {
  trips: TripSummary[];
  counts: Record<string, number>;
  seconds: number;
}

export interface TripDetail extends TripSummary {
  steps: number[];
  dist_ft: number[];
  sched_steps: number[];
  true_dist_ft: number[] | null;
  true_mode: number[] | null;
}

export interface ScheduledTrip {
  trip_id: string;
  service_date: string;
  headsign: string | null;
  departures_ts: (number | null)[];
}

export interface PingMeta {
  step: number;
  y_ft: number;
  ess: number | null;
  log_lik_inc: number | null;
}

export interface FilterMeta {
  run_id: string;
  trip_key: string;
  n: number;
  n_steps: number;
  sigma_ft: number;
  log_lik: number;
  pings: PingMeta[];
  bins_ft: number[];
  seconds: number;
}

export interface ForecastMeta {
  run_id: string;
  ping_index: number;
  origin_step: number;
  horizon_s: number;
  seconds: number;
}

export interface SmoothMeta {
  trip_key: string;
  n: number;
  m: number;
  seconds: number;
}

/** A position density over time: `[T, B]` rows, each scaled to its maximum. */
export interface DensityGrid {
  /** First row's time (s from the run start). */
  t0: number;
  rows: number;
  bins: number;
  binsFt: number[];
  /** uint8 intensity (0–255, row-normalised). */
  q: Uint8Array;
  /** Each row's maximum probability. */
  rowMax: Float32Array;
}

export interface Quantiles {
  t0: number;
  rows: number;
  levels: number[];
  /** `[rows, levels]` ft. */
  data: Float32Array;
}

export interface SimulationResult {
  meta: SimulateMeta;
  x: NdArray<Uint16Array>;
  mode: NdArray<Uint8Array>;
  density: DensityGrid;
  quantiles: Quantiles;
  reached: NdArray<Uint8Array>;
  departed: NdArray<Uint8Array>;
  wallSeconds: number;
}

export interface FilterResult {
  meta: FilterMeta;
  density: DensityGrid;
  quantiles: Quantiles;
  modeFrac: NdArray<Float32Array>;
  priorX: NdArray<Float32Array>;
  postX: NdArray<Float32Array>;
  priorMode: NdArray<Uint8Array>;
  postMode: NdArray<Uint8Array>;
  wallSeconds: number;
}

export interface ForecastResult {
  meta: ForecastMeta;
  density: DensityGrid;
  quantiles: Quantiles;
}

export interface SmoothResult {
  meta: SmoothMeta;
  paths: NdArray<Float32Array>;
}
