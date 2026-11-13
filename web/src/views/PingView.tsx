// The filter at one ping: the prior just before it against the posterior just
// after resampling, the ping with its noise σ, ESS and the log-likelihood
// increment; and ESS / increments over all pings.

import { useEffect, useMemo } from "react";
import { drawAxes, fmtDuration, linear, prepare, useCanvas } from "../lib/canvas";
import { INK } from "../lib/colors";
import { pingIndexAt } from "../lib/frames";
import { forecastFrom } from "../store/actions";
import { setTime, useStore } from "../store/store";
import type { ViewDef, ViewProps } from "./registry";

const PRIOR = "#8a8984";
const POST = "#2a78d6";

function hist(x: Float32Array, lo: number, hi: number, nb: number): Float32Array {
  const h = new Float32Array(nb);
  const w = (hi - lo) / nb;
  for (let i = 0; i < x.length; i++) {
    const b = Math.floor((x[i] - lo) / w);
    if (b >= 0 && b < nb) h[b] += 1 / x.length;
  }
  return h;
}

function PriorPosterior({ model }: ViewProps) {
  const [ref, size] = useCanvas();
  const fr = useStore((s) => s.filterResult);
  const t = useStore((s) => s.t);
  const s = useStore();
  const i = pingIndexAt(s, t);
  const truth = s.trip?.true_dist_ft;

  useEffect(() => {
    const c = prepare(ref.current, size);
    if (!c || !fr || i === null) return;
    const p = fr.meta.pings[i];
    const k = fr.priorX.shape[1];
    const prior = fr.priorX.data.subarray(i * k, i * k + k);
    const post = fr.postX.data.subarray(i * k, i * k + k);
    const sorted = Float32Array.from(prior).sort();
    const spread = sorted[Math.floor(0.95 * (k - 1))] - sorted[Math.floor(0.05 * (k - 1))];
    const half = Math.max(6 * model.sigma_ft, 0.75 * spread, 600);
    const lo = Math.max(0, Math.min(p.y_ft, sorted[Math.floor(0.5 * (k - 1))]) - half);
    const hi = Math.min(model.length_ft, Math.max(p.y_ft, sorted[Math.floor(0.5 * (k - 1))]) + half);
    const nb = 60;
    const hp = hist(prior, lo, hi, nb);
    const hq = hist(post, lo, hi, nb);
    const ymax = Math.max(...hp, ...hq, 1e-6);
    const M = { left: 46, right: 10, top: 10, bottom: 26 };
    const x = linear([lo, hi], [M.left, size.width - M.right]);
    const y = linear([0, ymax * 1.1], [size.height - M.bottom, M.top]);
    drawAxes(c, x, y, { xFmt: (v) => `${Math.round(v)}`, yFmt: (v) => v.toFixed(2), xLabel: "ft", yLabel: "share" });
    // σ band around the ping.
    c.fillStyle = INK.ping;
    c.globalAlpha = 0.08;
    c.fillRect(x(p.y_ft - model.sigma_ft), M.top, x(p.y_ft + model.sigma_ft) - x(p.y_ft - model.sigma_ft), y.range[0] - M.top);
    c.globalAlpha = 1;
    const w = (hi - lo) / nb;
    const bars = (h: Float32Array, color: string, alpha: number, inset: number) => {
      c.fillStyle = color;
      c.globalAlpha = alpha;
      for (let b = 0; b < nb; b++) {
        if (h[b] <= 0) continue;
        const x0 = x(lo + b * w) + inset;
        const x1 = x(lo + (b + 1) * w) - inset;
        c.fillRect(x0, y(h[b]), Math.max(1, x1 - x0), y(0) - y(h[b]));
      }
      c.globalAlpha = 1;
    };
    bars(hp, PRIOR, 0.55, 0.5);
    bars(hq, POST, 0.7, 2);
    c.strokeStyle = INK.ping;
    c.lineWidth = 2;
    c.beginPath();
    c.moveTo(x(p.y_ft), M.top);
    c.lineTo(x(p.y_ft), y.range[0]);
    c.stroke();
    if (truth) {
      const v = truth[Math.min(truth.length - 1, p.step)];
      c.fillStyle = INK.truth;
      c.beginPath();
      c.moveTo(x(v), M.top + 10);
      c.lineTo(x(v) + 6, M.top);
      c.lineTo(x(v) - 6, M.top);
      c.closePath();
      c.fill();
    }
  }, [ref, size, fr, i, model, truth]);

  if (!fr || i === null) return <div className="empty">Run the filter on a trip.</div>;
  const p = fr.meta.pings[i];
  return (
    <div className="ping-top">
      <div className="ping-facts">
        <span>
          Ping <b>{i + 1}</b> of {fr.meta.pings.length} at {fmtDuration(p.step)}
        </span>
        <span>y = {Math.round(p.y_ft).toLocaleString()} ft, σ = {model.sigma_ft.toFixed(0)} ft</span>
        <span>ESS {p.ess === null ? "—" : `${(p.ess * 100).toFixed(0)}%`}</span>
        <span>Δ log-lik {p.log_lik_inc === null ? "—" : p.log_lik_inc.toFixed(2)}</span>
        <span className="legend-item">
          <i style={{ background: PRIOR }} /> prior (before the ping)
        </span>
        <span className="legend-item">
          <i style={{ background: POST }} /> posterior (after resampling)
        </span>
        {truth && (
          <span className="legend-item">
            <i style={{ background: INK.truth }} /> truth
          </span>
        )}
        <button onClick={() => forecastFrom(i)}>Forecast from this ping</button>
      </div>
      <div className="canvas-wrap ping-hist">
        <canvas ref={ref} />
      </div>
    </div>
  );
}

function PingSeries() {
  const [ref, size] = useCanvas();
  const fr = useStore((s) => s.filterResult);
  const t = useStore((s) => s.t);
  const s = useStore();
  const cur = pingIndexAt(s, t);
  const pings = fr?.meta.pings;
  const incs = useMemo(() => (pings ?? []).map((p) => p.log_lik_inc ?? 0), [pings]);

  useEffect(() => {
    const c = prepare(ref.current, size);
    if (!c || !pings || !pings.length) return;
    const n = pings.length;
    const half = size.height / 2;
    const M = { left: 46, right: 10 };
    const x = linear([0, n], [M.left, size.width - M.right]);
    const yE = linear([0, 1], [half - 6, 6]);
    const lo = Math.min(...incs, -1);
    const yL = linear([lo, Math.max(0, ...incs)], [size.height - 6, half + 6]);
    c.font = "11px system-ui, sans-serif";
    c.fillStyle = INK.secondary;
    c.textAlign = "right";
    c.fillText("ESS", M.left - 6, half / 2);
    c.fillText("Δ log-lik", M.left - 6, half + half / 2);
    const bw = Math.max(1, x(1) - x(0) - 2);
    pings.forEach((p, i) => {
      c.fillStyle = i === cur ? INK.accent : INK.muted;
      if (p.ess !== null) c.fillRect(x(i) + 1, yE(p.ess), bw, yE(0) - yE(p.ess));
      const v = p.log_lik_inc ?? 0;
      c.fillRect(x(i) + 1, yL(Math.max(0, v)), bw, Math.abs(yL(v) - yL(0)));
    });
  }, [ref, size, pings, incs, cur]);

  if (!pings) return null;
  return (
    <div className="canvas-wrap ping-series">
      <canvas
        ref={ref}
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          const i = Math.floor(((e.clientX - r.left - 46) / (r.width - 56)) * pings.length);
          if (i >= 0 && i < pings.length) setTime(pings[i].step);
        }}
      />
    </div>
  );
}

function PingView(props: ViewProps) {
  return (
    <div className="ping-view">
      <PriorPosterior {...props} />
      <PingSeries />
    </div>
  );
}

export const pingView: ViewDef = {
  id: "ping",
  title: "Filter at the ping",
  hint: "Prior just before the ping (grey) against the posterior after resampling (blue), the ping ± σ; below, ESS and log-likelihood increments at every ping (click to jump).",
  size: "half",
  height: 420,
  applies: ({ feature }) => feature === "replay",
  component: PingView,
};
