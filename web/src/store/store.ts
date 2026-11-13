// The shared store: the selected model and trip, the results being shown, one
// time cursor that every view follows, and the display toggles.

import { create } from "zustand";
import type {
  Engine,
  FilterResult,
  ForecastResult,
  Meta,
  ModelDetail,
  ModelSummary,
  ScheduledTrip,
  SimulationResult,
  SmoothResult,
  StartMode,
  TripDetail,
  TripSummary,
} from "../api/types";

export type Feature = "simulate" | "replay";
export type Display = "particles" | "heatmap" | "both";

export interface SimForm {
  startFt: number;
  startMode: StartMode;
  n: number;
  horizonS: number;
  seed: number;
  engine: Engine;
  scheduleKind: "none" | "nominal" | "trip";
  slack: number;
  latenessS: number;
  serviceDate: string; // YYYY-MM-DD
  scheduledTrips: ScheduledTrip[];
  tripId: string | null;
}

export interface ReplayForm {
  source: "simulated" | "real";
  realStart: string; // YYYY-MM-DD (local)
  realDays: number;
  n: number;
  seed: number;
  forecastHorizonS: number;
  smoothN: number;
  smoothM: number;
}

export interface State {
  meta: Meta | null;
  models: ModelSummary[];
  modelId: string | null;
  model: ModelDetail | null;
  feature: Feature;

  /** The time cursor (s from the start of what's shown), shared by every view. */
  t: number;
  playing: boolean;
  /** Seconds of model time per second of playback. */
  speed: number;

  display: Display;
  /** Visibility of each registered layer, by id (missing: the layer's default). */
  layers: Record<string, boolean>;
  /** Hidden views, by id. */
  hiddenViews: Record<string, boolean>;

  sim: SimForm;
  simResult: SimulationResult | null;
  /** Stops (indices among the stops) whose passage probabilities are charted. */
  selectedStops: number[];

  replay: ReplayForm;
  trips: TripSummary[];
  tripCounts: Record<string, number>;
  tripKey: string | null;
  trip: TripDetail | null;
  filterResult: FilterResult | null;
  forecast: ForecastResult | null;
  smooth: SmoothResult | null;

  busy: string | null;
  error: string | null;
  /** Last computation's timings, for the status line. */
  status: string | null;
}

export const useStore = create<State>(() => ({
  meta: null,
  models: [],
  modelId: null,
  model: null,
  feature: "simulate",
  t: 0,
  playing: false,
  speed: 10,
  display: "both",
  layers: {},
  hiddenViews: {},
  sim: {
    startFt: 0,
    startMode: "moving",
    n: 1000,
    horizonS: 900,
    seed: 0,
    engine: "auto",
    scheduleKind: "nominal",
    slack: 1.1,
    latenessS: 0,
    serviceDate: "",
    scheduledTrips: [],
    tripId: null,
  },
  simResult: null,
  selectedStops: [],
  replay: {
    source: "simulated",
    realStart: "",
    realDays: 1,
    n: 1000,
    seed: 0,
    forecastHorizonS: 600,
    smoothN: 200,
    smoothM: 5,
  },
  trips: [],
  tripCounts: {},
  tripKey: null,
  trip: null,
  filterResult: null,
  forecast: null,
  smooth: null,
  busy: null,
  error: null,
  status: null,
}));

export const set = useStore.setState;
export const get = useStore.getState;

export function setSim(patch: Partial<SimForm>): void {
  set((s) => ({ sim: { ...s.sim, ...patch } }));
}

export function setReplay(patch: Partial<ReplayForm>): void {
  set((s) => ({ replay: { ...s.replay, ...patch } }));
}

export function setTime(t: number): void {
  const d = duration(get());
  set({ t: Math.max(0, Math.min(d, t)) });
}

export function toggleLayer(id: string, on: boolean): void {
  set((s) => ({ layers: { ...s.layers, [id]: on } }));
}

/** The length of the timeline currently shown (s). */
export function duration(s: State): number {
  if (s.feature === "simulate") return s.simResult?.meta.horizon_s ?? 0;
  return s.filterResult?.meta.n_steps ?? s.trip?.duration_s ?? 0;
}

/** Epoch seconds at time 0 of the timeline, if it's on a real clock. */
export function clockOrigin(s: State): number | null {
  if (s.feature === "simulate") {
    const m = s.simResult?.meta;
    return m && m.clock_is_epoch ? m.start_clock : null;
  }
  return s.trip?.start_ts ?? null;
}
