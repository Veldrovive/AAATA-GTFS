// Distance along a shape ↔ lat/lon, from its vertices and their distances.

import type { Geometry } from "../api/types";

export function pointAt(g: Geometry, distFt: number): [number, number] {
  const d = g.dist_ft;
  const n = d.length;
  if (distFt <= d[0]) return [g.lon[0], g.lat[0]];
  if (distFt >= d[n - 1]) return [g.lon[n - 1], g.lat[n - 1]];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (d[mid] <= distFt) lo = mid;
    else hi = mid;
  }
  const u = d[hi] > d[lo] ? (distFt - d[lo]) / (d[hi] - d[lo]) : 0;
  return [g.lon[lo] + (g.lon[hi] - g.lon[lo]) * u, g.lat[lo] + (g.lat[hi] - g.lat[lo]) * u];
}

/** The distance along the shape of the point on it nearest to (lon, lat). */
export function nearestDist(g: Geometry, lon: number, lat: number): { distFt: number; offsetFt: number } {
  const kx = 364000 * Math.cos((lat * Math.PI) / 180); // ft per degree of longitude
  const ky = 364000; // ft per degree of latitude
  let best = Infinity;
  let bestDist = 0;
  for (let i = 0; i + 1 < g.lat.length; i++) {
    const ax = (g.lon[i] - lon) * kx;
    const ay = (g.lat[i] - lat) * ky;
    const bx = (g.lon[i + 1] - lon) * kx;
    const by = (g.lat[i + 1] - lat) * ky;
    const vx = bx - ax;
    const vy = by - ay;
    const l2 = vx * vx + vy * vy;
    const u = l2 > 0 ? Math.max(0, Math.min(1, -(ax * vx + ay * vy) / l2)) : 0;
    const px = ax + u * vx;
    const py = ay + u * vy;
    const e = px * px + py * py;
    if (e < best) {
      best = e;
      bestDist = g.dist_ft[i] + u * (g.dist_ft[i + 1] - g.dist_ft[i]);
    }
  }
  return { distFt: bestDist, offsetFt: Math.sqrt(best) };
}

/** The shape's path between two distances, as [lon, lat] pairs. */
export function pathBetween(g: Geometry, a: number, b: number): [number, number][] {
  const out: [number, number][] = [pointAt(g, a)];
  for (let i = 0; i < g.dist_ft.length; i++) {
    if (g.dist_ft[i] > a && g.dist_ft[i] < b) out.push([g.lon[i], g.lat[i]]);
  }
  out.push(pointAt(g, b));
  return out;
}
