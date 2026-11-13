// Layers of the space-time diagram (time on x, distance along the route on y).
// To add one: write a `SpaceTimeLayer` and put it in `SPACETIME_LAYERS`
// (drawn in that order). `dynamic` layers redraw as the time cursor moves;
// the rest only when what they show changes.

import type { DensityGrid, ModelDetail, Quantiles } from "../../api/types";
import { DENSITY_RAMP, INK, MODE_COLORS } from "../../lib/colors";
import type { Scale } from "../../lib/canvas";
import { pingIndexAt } from "../../lib/frames";
import type { State } from "../../store/store";
import type { LayerBase } from "../registry";

export interface SpaceTimeCtx {
  c: CanvasRenderingContext2D;
  x: Scale; // seconds → px
  y: Scale; // ft → px
  s: State;
  model: ModelDetail;
  t: number;
}

export interface SpaceTimeLayer extends LayerBase {
  dynamic?: boolean;
  draw(ctx: SpaceTimeCtx): void;
}

const images = new WeakMap<object, HTMLCanvasElement>();

/** A density grid as an image: one pixel per (second, bin), bin 0 at the bottom. */
function gridImage(g: DensityGrid, ramp: Uint8ClampedArray = DENSITY_RAMP): HTMLCanvasElement {
  const cached = images.get(g);
  if (cached) return cached;
  const cv = document.createElement("canvas");
  cv.width = g.rows;
  cv.height = g.bins;
  const ctx = cv.getContext("2d")!;
  const img = ctx.createImageData(g.rows, g.bins);
  for (let r = 0; r < g.rows; r++) {
    for (let b = 0; b < g.bins; b++) {
      const v = g.q[r * g.bins + b];
      const o = ((g.bins - 1 - b) * g.rows + r) * 4;
      img.data[o] = ramp[v * 4];
      img.data[o + 1] = ramp[v * 4 + 1];
      img.data[o + 2] = ramp[v * 4 + 2];
      img.data[o + 3] = ramp[v * 4 + 3];
    }
  }
  ctx.putImageData(img, 0, 0);
  images.set(g, cv);
  return cv;
}

function drawGrid({ c, x, y }: SpaceTimeCtx, g: DensityGrid): void {
  const img = gridImage(g);
  const x0 = x(g.t0 - 0.5);
  const x1 = x(g.t0 + g.rows - 0.5);
  const yTop = y(g.binsFt[g.binsFt.length - 1]);
  const yBot = y(g.binsFt[0]);
  c.save();
  c.imageSmoothingEnabled = false;
  c.drawImage(img, x0, yTop, x1 - x0, yBot - yTop);
  c.restore();
}

function drawQuantiles({ c, x, y }: SpaceTimeCtx, q: Quantiles, color: string, fill: boolean): void {
  const k = q.levels.length;
  const mid = q.levels.indexOf(0.5);
  const line = (j: number) => {
    c.beginPath();
    for (let r = 0; r < q.rows; r++) {
      const px = x(q.t0 + r);
      const py = y(q.data[r * k + j]);
      if (r) c.lineTo(px, py);
      else c.moveTo(px, py);
    }
  };
  c.save();
  if (fill) {
    // Outer and inner bands as translucent fills.
    for (const [lo, hi, a] of [
      [0, k - 1, 0.12],
      [1, k - 2, 0.2],
    ] as const) {
      if (lo >= hi) continue;
      c.beginPath();
      for (let r = 0; r < q.rows; r++) c.lineTo(x(q.t0 + r), y(q.data[r * k + lo]));
      for (let r = q.rows - 1; r >= 0; r--) c.lineTo(x(q.t0 + r), y(q.data[r * k + hi]));
      c.closePath();
      c.globalAlpha = a;
      c.fillStyle = color;
      c.fill();
    }
    c.globalAlpha = 1;
  }
  c.strokeStyle = color;
  for (let j = 0; j < k; j++) {
    if (fill && j !== mid) continue;
    c.lineWidth = j === mid ? 2 : 1;
    c.setLineDash(j === mid ? [] : [4, 3]);
    line(j);
    c.stroke();
  }
  c.restore();
}

const replay = (s: State) => s.feature === "replay";

export const SPACETIME_LAYERS: SpaceTimeLayer[] = [
  {
    id: "st-density",
    title: "Density",
    defaultOn: true,
    display: "heatmap",
    draw(ctx) {
      const g = ctx.s.feature === "simulate" ? ctx.s.simResult?.density : ctx.s.filterResult?.density;
      if (g) drawGrid(ctx, g);
    },
  },
  {
    id: "st-elements",
    title: "Stops and lights",
    defaultOn: true,
    draw({ c, x, y, model }) {
      c.save();
      for (const e of model.elements) {
        const py = Math.round(y(e.dist_ft)) + 0.5;
        c.strokeStyle = e.kind === "stop" ? INK.stop : INK.light;
        c.globalAlpha = e.kind === "stop" ? 0.22 : 0.28;
        c.setLineDash(e.kind === "stop" ? [] : [3, 3]);
        c.lineWidth = 1;
        c.beginPath();
        c.moveTo(x.range[0], py);
        c.lineTo(x.range[1], py);
        c.stroke();
      }
      c.restore();
    },
  },
  {
    id: "st-traces",
    title: "Particle paths (sample of 40)",
    defaultOn: true,
    display: "particles",
    applies: (s) => s.feature === "simulate",
    draw({ c, x, y, s }) {
      const r = s.simResult;
      if (!r) return;
      const n = r.meta.n;
      const m = Math.min(40, n);
      c.save();
      c.globalAlpha = 0.35;
      c.lineWidth = 1;
      c.strokeStyle = MODE_COLORS.moving;
      for (let i = 0; i < m; i++) {
        c.beginPath();
        for (let f = 0; f < r.meta.n_frames; f++) {
          const px = x(f * r.meta.stride);
          const py = y(r.x.data[f * n + i] * r.meta.ft_per_unit);
          if (f) c.lineTo(px, py);
          else c.moveTo(px, py);
        }
        c.stroke();
      }
      c.restore();
    },
  },
  {
    id: "st-quantiles",
    title: "Quantiles (median; 5, 25, 75, 95%)",
    defaultOn: true,
    draw(ctx) {
      const q = ctx.s.feature === "simulate" ? ctx.s.simResult?.quantiles : ctx.s.filterResult?.quantiles;
      if (q) drawQuantiles(ctx, q, INK.primary, false);
    },
  },
  {
    id: "st-smooth",
    title: "Smoothed paths (conditional PF)",
    defaultOn: true,
    applies: (s) => replay(s) && !!s.smooth,
    draw({ c, x, y, s }) {
      const p = s.smooth?.paths;
      if (!p) return;
      const [m, len] = p.shape;
      c.save();
      c.strokeStyle = INK.secondary;
      c.globalAlpha = 0.45;
      c.lineWidth = 1;
      for (let i = 0; i < m; i++) {
        c.beginPath();
        for (let t = 0; t < len; t++) {
          const v = p.data[i * len + t];
          if (t) c.lineTo(x(t), y(v));
          else c.moveTo(x(t), y(v));
        }
        c.stroke();
      }
      c.restore();
    },
  },
  {
    id: "st-truth",
    title: "True path (simulated trips)",
    defaultOn: true,
    applies: (s) => replay(s) && !!s.trip?.true_dist_ft,
    draw({ c, x, y, s }) {
      const d = s.trip?.true_dist_ft;
      if (!d) return;
      c.save();
      c.strokeStyle = INK.truth;
      c.lineWidth = 2;
      c.beginPath();
      d.forEach((v, t) => (t ? c.lineTo(x(t), y(v)) : c.moveTo(x(t), y(v))));
      c.stroke();
      c.restore();
    },
  },
  {
    id: "st-forecast",
    title: "Forecast fan from a ping",
    defaultOn: true,
    applies: (s) => replay(s) && !!s.forecast,
    draw(ctx) {
      const f = ctx.s.forecast;
      if (f) drawQuantiles(ctx, f.quantiles, INK.forecast, true);
    },
  },
  {
    id: "st-pings",
    title: "Pings (± σ)",
    defaultOn: true,
    applies: (s) => replay(s) && !!s.trip,
    draw({ c, x, y, s, model }) {
      const trip = s.trip;
      if (!trip) return;
      const sig = model.sigma_ft;
      c.save();
      trip.steps.forEach((t, i) => {
        const px = x(t);
        const v = trip.dist_ft[i];
        c.strokeStyle = INK.ping;
        c.globalAlpha = 0.5;
        c.lineWidth = 1;
        c.beginPath();
        c.moveTo(px, y(v - sig));
        c.lineTo(px, y(v + sig));
        c.stroke();
        c.globalAlpha = 1;
        c.fillStyle = INK.ping;
        c.strokeStyle = INK.surface;
        c.lineWidth = 1.5;
        c.beginPath();
        c.arc(px, y(v), 3, 0, 2 * Math.PI);
        c.fill();
        c.stroke();
      });
      c.restore();
    },
  },
  {
    id: "st-cursor",
    title: "Time cursor",
    defaultOn: true,
    dynamic: true,
    draw({ c, x, y, s, t }) {
      const px = Math.round(x(t)) + 0.5;
      c.save();
      c.strokeStyle = INK.accent;
      c.lineWidth = 1.5;
      c.beginPath();
      c.moveTo(px, y.range[0]);
      c.lineTo(px, y.range[1]);
      c.stroke();
      const i = replay(s) ? pingIndexAt(s, t) : null;
      const p = i !== null ? s.filterResult?.meta.pings[i] : undefined;
      if (p) {
        c.strokeStyle = INK.accent;
        c.lineWidth = 2;
        c.beginPath();
        c.arc(x(p.step), y(p.y_ft), 6, 0, 2 * Math.PI);
        c.stroke();
      }
      c.restore();
    },
  },
];
