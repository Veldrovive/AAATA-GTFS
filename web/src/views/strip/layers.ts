// Layers of the linear strip (distance along the route on x, at the time
// cursor). To add one: write a `StripLayer` and put it in `STRIP_LAYERS`.

import type { ModelDetail } from "../../api/types";
import { INK, modeColor, rampCss } from "../../lib/colors";
import type { Scale } from "../../lib/canvas";
import { densityGrid, densityRow, particlesAt, pingIndexAt, truthAt } from "../../lib/frames";
import type { State } from "../../store/store";
import type { LayerBase } from "../registry";

export interface StripCtx {
  c: CanvasRenderingContext2D;
  x: Scale; // ft → px
  /** Vertical bands: [top, bottom] px. */
  bands: { elements: [number, number]; density: [number, number]; particles: [number, number] };
  s: State;
  model: ModelDetail;
  t: number;
}

export interface StripLayer extends LayerBase {
  draw(ctx: StripCtx): void;
}

export const STRIP_LAYERS: StripLayer[] = [
  {
    id: "strip-route",
    title: "Route, stops and lights",
    defaultOn: true,
    draw({ c, x, bands, model }) {
      const [top, bot] = bands.elements;
      const mid = (top + bot) / 2;
      c.save();
      c.strokeStyle = INK.muted;
      c.lineWidth = 2;
      c.beginPath();
      c.moveTo(x(0), mid);
      c.lineTo(x(model.length_ft), mid);
      c.stroke();
      for (const e of model.elements) {
        const px = Math.round(x(e.dist_ft)) + 0.5;
        if (e.kind === "stop") {
          c.fillStyle = INK.surface;
          c.strokeStyle = INK.stop;
          c.lineWidth = 1.5;
          c.beginPath();
          c.arc(px, mid, 4, 0, 2 * Math.PI);
          c.fill();
          c.stroke();
        } else {
          c.fillStyle = INK.light;
          c.beginPath();
          c.moveTo(px, mid - 9);
          c.lineTo(px + 4, mid - 3);
          c.lineTo(px - 4, mid - 3);
          c.closePath();
          c.fill();
        }
      }
      c.restore();
    },
  },
  {
    id: "strip-density",
    title: "Density",
    defaultOn: true,
    display: "heatmap",
    draw({ c, x, bands, s, t }) {
      const g = densityGrid(s);
      const row = g && densityRow(g, t);
      if (!g || !row) return;
      const max = Math.max(...row);
      const [top, bot] = bands.density;
      for (let b = 0; b < g.bins; b++) {
        if (row[b] <= 0) continue;
        const x0 = x(g.binsFt[b]);
        const x1 = x(g.binsFt[b + 1]);
        c.fillStyle = rampCss((row[b] / max) * 255);
        c.fillRect(x0, top, Math.max(1, x1 - x0), bot - top);
      }
    },
  },
  {
    id: "strip-particles",
    title: "Particles (coloured by mode)",
    defaultOn: true,
    display: "particles",
    draw({ c, x, bands, s, t }) {
      const p = particlesAt(s, t);
      if (!p) return;
      const modes = s.meta?.display_modes ?? [];
      const [top, bot] = bands.particles;
      const n = Math.min(p.x.length, 1500);
      c.save();
      c.globalAlpha = 0.7;
      for (let i = 0; i < n; i++) {
        // A fixed jitter per particle, so a particle keeps its row.
        const jy = top + 4 + (((i * 2654435761) >>> 0) % 1000) / 1000 * (bot - top - 8);
        c.fillStyle = modeColor(modes, p.mode[i]);
        c.beginPath();
        c.arc(x(p.x[i]), jy, 2.2, 0, 2 * Math.PI);
        c.fill();
      }
      c.restore();
    },
  },
  {
    id: "strip-ping",
    title: "Ping (± σ) and truth",
    defaultOn: true,
    applies: (s) => s.feature === "replay" && !!s.filterResult,
    draw({ c, x, bands, s, model, t }) {
      const i = pingIndexAt(s, t);
      const [top] = bands.density;
      const [, bot] = bands.particles;
      c.save();
      if (i !== null) {
        const p = s.filterResult!.meta.pings[i];
        const fresh = p.step === Math.round(t);
        c.globalAlpha = fresh ? 0.18 : 0.08;
        c.fillStyle = INK.ping;
        c.fillRect(x(p.y_ft - model.sigma_ft), top, x(p.y_ft + model.sigma_ft) - x(p.y_ft - model.sigma_ft), bot - top);
        c.globalAlpha = fresh ? 1 : 0.4;
        c.strokeStyle = INK.ping;
        c.lineWidth = 2;
        c.beginPath();
        c.moveTo(x(p.y_ft), top);
        c.lineTo(x(p.y_ft), bot);
        c.stroke();
      }
      const truth = truthAt(s, t);
      if (truth !== null) {
        c.globalAlpha = 1;
        c.fillStyle = INK.truth;
        c.beginPath();
        c.moveTo(x(truth), bot + 1);
        c.lineTo(x(truth) + 6, bot + 10);
        c.lineTo(x(truth) - 6, bot + 10);
        c.closePath();
        c.fill();
      }
      c.restore();
    },
  },
  {
    id: "strip-start",
    title: "Simulation start",
    defaultOn: true,
    applies: (s) => s.feature === "simulate",
    draw({ c, x, bands, s }) {
      const px = x(s.sim.startFt);
      const [top] = bands.elements;
      const [, bot] = bands.particles;
      c.save();
      c.strokeStyle = INK.accent;
      c.setLineDash([4, 3]);
      c.lineWidth = 1.5;
      c.beginPath();
      c.moveTo(px, top);
      c.lineTo(px, bot + 10);
      c.stroke();
      c.fillStyle = INK.accent;
      c.font = "11px system-ui, sans-serif";
      c.fillText("start", px + 4, top + 9);
      c.restore();
    },
  },
];
