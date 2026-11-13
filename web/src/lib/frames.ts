// What every view needs at the time cursor, whichever feature produced it.

import type { DensityGrid, Quantiles } from "../api/types";
import type { State } from "../store/store";

export interface Particles {
  x: Float32Array;
  mode: Uint8Array;
}

/** The density grid of the current feature. */
export function densityGrid(s: State): DensityGrid | null {
  return s.feature === "simulate" ? s.simResult?.density ?? null : s.filterResult?.density ?? null;
}

export function quantileGrid(s: State): Quantiles | null {
  return s.feature === "simulate" ? s.simResult?.quantiles ?? null : s.filterResult?.quantiles ?? null;
}

/** Row `t` of a grid as probabilities per bin. */
export function densityRow(g: DensityGrid, t: number): Float32Array | null {
  const r = Math.round(t - g.t0);
  if (r < 0 || r >= g.rows) return null;
  const out = new Float32Array(g.bins);
  const scale = g.rowMax[r] / 255;
  for (let b = 0; b < g.bins; b++) out[b] = g.q[r * g.bins + b] * scale;
  return out;
}

export function quantileRow(q: Quantiles, t: number): Float32Array | null {
  const r = Math.round(t - q.t0);
  if (r < 0 || r >= q.rows) return null;
  const k = q.levels.length;
  return q.data.slice(r * k, r * k + k);
}

/** The ping index in effect at `t`: the last at or before it. */
export function pingIndexAt(s: State, t: number): number | null {
  const pings = s.filterResult?.meta.pings;
  if (!pings || !pings.length) return null;
  let lo = 0;
  let hi = pings.length - 1;
  if (pings[0].step > t) return null;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (pings[mid].step <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Individual particles at `t`: every frame of a simulation; in a replay, the
 * posterior at a ping (exactly at its second). */
export function particlesAt(s: State, t: number): Particles | null {
  if (s.feature === "simulate") {
    const r = s.simResult;
    if (!r) return null;
    const f = Math.min(r.meta.n_frames - 1, Math.max(0, Math.round(t / r.meta.stride)));
    const n = r.meta.n;
    const x = new Float32Array(n);
    const raw = r.x.data;
    for (let i = 0; i < n; i++) x[i] = raw[f * n + i] * r.meta.ft_per_unit;
    return { x, mode: r.mode.data.subarray(f * n, f * n + n) };
  }
  const fr = s.filterResult;
  const i = pingIndexAt(s, t);
  if (!fr || i === null || fr.meta.pings[i].step !== Math.round(t)) return null;
  const k = fr.postX.shape[1];
  return { x: fr.postX.data.subarray(i * k, i * k + k), mode: fr.postMode.data.subarray(i * k, i * k + k) };
}

/** The true position at `t` of a simulated trip being replayed. */
export function truthAt(s: State, t: number): number | null {
  if (s.feature !== "replay") return null;
  const d = s.trip?.true_dist_ft;
  if (!d) return null;
  return d[Math.min(d.length - 1, Math.max(0, Math.round(t)))];
}
