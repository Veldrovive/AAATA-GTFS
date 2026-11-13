// The typed API client. JSON endpoints return the schema types; bulky ones
// come back in the binary format and are unpacked into typed arrays here.

import { arr, unpack, type Pack } from "./binpack";
import type {
  DensityGrid,
  FilterMeta,
  FilterResult,
  ForecastMeta,
  ForecastResult,
  Meta,
  ModelDetail,
  ModelSummary,
  Quantiles,
  ScheduledTrip,
  SimulateMeta,
  SimulateRequest,
  SimulationResult,
  SmoothMeta,
  SmoothResult,
  TripDetail,
  TripList,
} from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function check(res: Response): Promise<Response> {
  if (res.ok) return res;
  let detail = res.statusText;
  try {
    const body = await res.json();
    detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  } catch {
    /* not JSON */
  }
  throw new ApiError(res.status, `${res.status}: ${detail}`);
}

async function getJson<T>(path: string): Promise<T> {
  return (await check(await fetch(path))).json() as Promise<T>;
}

async function postBinary<M>(path: string, body: unknown): Promise<Pack<M>> {
  const res = await check(
    await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  );
  return unpack<M>(await res.arrayBuffer());
}

function density(pack: Pack<unknown>, binsFt: number[], t0 = 0): DensityGrid {
  const d = arr<Uint8Array>(pack, "density");
  return {
    t0,
    rows: d.shape[0],
    bins: d.shape[1],
    binsFt,
    q: d.data,
    rowMax: arr<Float32Array>(pack, "density_max").data,
  };
}

function quantiles(pack: Pack<unknown>, levels: number[], t0 = 0): Quantiles {
  const q = arr<Float32Array>(pack, "quantiles");
  return { t0, rows: q.shape[0], levels, data: q.data };
}

const q = encodeURIComponent;

export const api = {
  meta: () => getJson<Meta>("/api/meta"),
  models: () => getJson<ModelSummary[]>("/api/models"),
  model: (id: string) => getJson<ModelDetail>(`/api/models/${q(id)}`),
  schedules: (id: string, serviceDate: string) =>
    getJson<ScheduledTrip[]>(`/api/models/${q(id)}/schedules?service_date=${q(serviceDate)}`),
  simulatedTrips: (id: string, first = 0, count = 10) =>
    getJson<TripList>(`/api/models/${q(id)}/trips/simulated?first=${first}&count=${count}`),
  realTrips: (id: string, start: number, end: number) =>
    getJson<TripList>(`/api/models/${q(id)}/trips/real?start=${start}&end=${end}`),
  trip: (id: string, key: string) => getJson<TripDetail>(`/api/models/${q(id)}/trip?key=${q(key)}`),

  async simulate(req: SimulateRequest, levels: number[]): Promise<SimulationResult> {
    const t = performance.now();
    const p = await postBinary<SimulateMeta>("/api/simulate", req);
    return {
      meta: p.meta,
      x: arr(p, "x"),
      mode: arr(p, "mode"),
      density: density(p, p.meta.bins_ft),
      quantiles: quantiles(p, levels),
      reached: arr(p, "reached"),
      departed: arr(p, "departed"),
      wallSeconds: (performance.now() - t) / 1000,
    };
  },

  async filter(modelId: string, tripKey: string, n: number, seed: number, levels: number[]): Promise<FilterResult> {
    const t = performance.now();
    const p = await postBinary<FilterMeta>("/api/filter", { model_id: modelId, trip_key: tripKey, n, seed });
    return {
      meta: p.meta,
      density: density(p, p.meta.bins_ft),
      quantiles: quantiles(p, levels),
      modeFrac: arr(p, "mode_frac"),
      priorX: arr(p, "prior_x"),
      postX: arr(p, "post_x"),
      priorMode: arr(p, "prior_mode"),
      postMode: arr(p, "post_mode"),
      wallSeconds: (performance.now() - t) / 1000,
    };
  },

  async forecast(runId: string, pingIndex: number, horizon: number, binsFt: number[], levels: number[]): Promise<ForecastResult> {
    const p = await postBinary<ForecastMeta>(`/api/filter/${q(runId)}/forecast`, { ping_index: pingIndex, horizon_s: horizon });
    return {
      meta: p.meta,
      density: density(p, binsFt, p.meta.origin_step),
      quantiles: quantiles(p, levels, p.meta.origin_step),
    };
  },

  async smooth(modelId: string, tripKey: string, n: number, m: number, seed: number): Promise<SmoothResult> {
    const p = await postBinary<SmoothMeta>("/api/smooth", { model_id: modelId, trip_key: tripKey, n, m, seed });
    return { meta: p.meta, paths: arr(p, "paths") };
  },
};
