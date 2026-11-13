// Actions that talk to the backend and update the store.

import { api } from "../api/client";
import { get, set, setSim } from "./store";

async function run<T>(label: string, fn: () => Promise<T>): Promise<T | null> {
  set({ busy: label, error: null });
  try {
    return await fn();
  } catch (e) {
    set({ error: e instanceof Error ? e.message : String(e) });
    return null;
  } finally {
    set({ busy: null });
  }
}

function levels(): number[] {
  return get().meta?.quantiles ?? [0.05, 0.25, 0.5, 0.75, 0.95];
}

export async function init(): Promise<void> {
  await run("loading", async () => {
    const [meta, models] = await Promise.all([api.meta(), api.models()]);
    set({ meta, models });
    const fromHash = new URLSearchParams(location.hash.slice(1)).get("model");
    const first = models.find((m) => m.id === fromHash) ?? models[0];
    if (first) await selectModel(first.id);
  });
}

export async function selectModel(id: string): Promise<void> {
  set({
    modelId: id,
    model: null,
    simResult: null,
    filterResult: null,
    forecast: null,
    smooth: null,
    trip: null,
    tripKey: null,
    trips: [],
    t: 0,
    playing: false,
  });
  const params = new URLSearchParams(location.hash.slice(1));
  params.set("model", id);
  history.replaceState(null, "", `#${params.toString()}`);
  const model = await run("loading model", () => api.model(id));
  if (!model || get().modelId !== id) return;
  const firstStop = model.elements.find((e) => e.kind === "stop");
  const startFt = Math.round(model.length_ft * 0.15);
  const stops = model.elements.filter((e) => e.kind === "stop");
  const next = stops.filter((e) => e.dist_ft > startFt).slice(0, 3).map((e) => e.index);
  let serviceDate = "";
  if (model.data_range) serviceDate = localDate(model.data_range[1]);
  set({ model, selectedStops: next.length ? next : firstStop ? [firstStop.index] : [] });
  setSim({ startFt, serviceDate, scheduledTrips: [], tripId: null, scheduleKind: "nominal" });
  set((s) => ({ replay: { ...s.replay, realStart: serviceDate, source: "simulated" } }));
  await loadSimulatedTrips();
}

export function localDate(epoch: number): string {
  const tz = get().meta?.local_tz ?? "America/Detroit";
  // en-CA formats as YYYY-MM-DD.
  return new Intl.DateTimeFormat("en-CA", { timeZone: tz }).format(new Date(epoch * 1000));
}

export async function simulate(): Promise<void> {
  const s = get();
  if (!s.model) return;
  const f = s.sim;
  const res = await run("simulating", () =>
    api.simulate(
      {
        model_id: s.model!.id,
        start_ft: f.startFt,
        start_mode: f.startMode,
        n: f.n,
        horizon_s: f.horizonS,
        seed: f.seed,
        engine: f.engine,
        schedule:
          f.scheduleKind === "trip"
            ? { kind: "trip", trip_id: f.tripId, service_date: f.serviceDate.replaceAll("-", "") }
            : { kind: f.scheduleKind, slack: f.slack },
        lateness_s: f.latenessS,
      },
      levels(),
    ),
  );
  if (!res) return;
  const after = s.model.elements.filter((e) => e.kind === "stop" && e.dist_ft > f.startFt).slice(0, 3).map((e) => e.index);
  const keep = s.selectedStops.filter((j) => (s.model!.elements.find((e) => e.kind === "stop" && e.index === j)?.dist_ft ?? 0) > f.startFt);
  set({
    selectedStops: keep.length ? keep : after,
    simResult: res,
    t: 0,
    playing: true,
    status: `${res.meta.n} buses × ${res.meta.horizon_s} s (${res.meta.engine}): computed in ${res.meta.seconds.toFixed(
      2,
    )} s, ${res.wallSeconds.toFixed(2)} s with transfer`,
  });
}

export async function loadScheduledTrips(): Promise<void> {
  const s = get();
  if (!s.model || !s.sim.serviceDate) return;
  const trips = await run("loading schedules", () => api.schedules(s.model!.id, s.sim.serviceDate.replaceAll("-", "")));
  if (trips) setSim({ scheduledTrips: trips, tripId: trips[0]?.trip_id ?? null });
}

export async function loadSimulatedTrips(): Promise<void> {
  const id = get().modelId;
  if (!id) return;
  const list = await run("simulating trips", () => api.simulatedTrips(id, 0, 12));
  if (list && get().modelId === id) set({ trips: list.trips, tripCounts: list.counts });
}

export async function loadRealTrips(): Promise<void> {
  const s = get();
  if (!s.model || !s.replay.realStart) return;
  const id = s.model.id;
  const start = localMidnight(s.replay.realStart);
  const end = start + s.replay.realDays * 86400;
  const list = await run("reconstructing real trips (can take a minute)", () => api.realTrips(id, start, end));
  if (list && get().modelId === id) {
    set({ trips: list.trips, tripCounts: list.counts, status: `${list.trips.length} trips in ${list.seconds.toFixed(1)} s` });
  }
}

/** Epoch seconds of local midnight starting a YYYY-MM-DD date (in the feed's time zone). */
export function localMidnight(date: string): number {
  const tz = get().meta?.local_tz ?? "America/Detroit";
  const utc = Date.parse(`${date}T00:00:00Z`) / 1000;
  // The zone's offset at that moment, from how it formats.
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: tz,
    hourCycle: "h23",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).formatToParts(new Date(utc * 1000));
  const v = (t: string) => Number(parts.find((p) => p.type === t)?.value);
  const asLocal = Date.UTC(v("year"), v("month") - 1, v("day"), v("hour"), v("minute")) / 1000;
  return utc - (asLocal - utc);
}

export async function selectTrip(key: string): Promise<void> {
  const id = get().modelId;
  if (!id) return;
  set({ tripKey: key, filterResult: null, forecast: null, smooth: null, t: 0, playing: false });
  const trip = await run("loading trip", () => api.trip(id, key));
  if (trip && get().tripKey === key) set({ trip });
}

export async function runFilter(): Promise<void> {
  const s = get();
  if (!s.model || !s.tripKey) return;
  const res = await run("filtering", () => api.filter(s.model!.id, s.tripKey!, s.replay.n, s.replay.seed, levels()));
  if (!res) return;
  set({
    filterResult: res,
    forecast: null,
    smooth: null,
    t: 0,
    status: `filter: ${res.meta.n} particles, ${res.meta.pings.length} pings, log-lik ${res.meta.log_lik.toFixed(
      1,
    )}; ${res.meta.seconds.toFixed(2)} s (${res.wallSeconds.toFixed(2)} s with transfer)`,
  });
}

export async function forecastFrom(pingIndex: number): Promise<void> {
  const s = get();
  const fr = s.filterResult;
  if (!fr) return;
  const res = await run("forecasting", () =>
    api.forecast(fr.meta.run_id, pingIndex, s.replay.forecastHorizonS, fr.meta.bins_ft, levels()),
  );
  if (res) set({ forecast: res, status: `forecast from ping ${pingIndex + 1}: ${res.meta.seconds.toFixed(2)} s` });
}

export async function smoothPaths(): Promise<void> {
  const s = get();
  if (!s.model || !s.tripKey) return;
  const res = await run("sampling smoothed paths", () =>
    api.smooth(s.model!.id, s.tripKey!, s.replay.smoothN, s.replay.smoothM, s.replay.seed),
  );
  if (res) set({ smooth: res, status: `${res.meta.m} smoothed paths: ${res.meta.seconds.toFixed(1)} s` });
}
