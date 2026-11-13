// The model's parameters along the route, in physical units.

import { useEffect } from "react";
import { drawAxes, fmtFt, linear, prepare, useCanvas } from "../lib/canvas";
import { INK } from "../lib/colors";
import type { ViewDef, ViewProps } from "./registry";

function ParamsView({ model }: ViewProps) {
  const [ref, size] = useCanvas();
  const p = model.params;

  useEffect(() => {
    const c = prepare(ref.current, size);
    if (!c) return;
    const M = { left: 46, right: 12, top: 10, bottom: 28 };
    const split = Math.round(size.height * 0.55);
    const x = linear([0, model.length_ft], [M.left, size.width - M.right]);
    // Up to the longer segments' fastest (short segments can have wild fits), at most 80 mph.
    const vmax = Math.min(80, Math.max(10, ...p.segments.moving_mph.filter((_, i) => p.segments.length_ft[i] > 300)));
    const ys = linear([0, Math.ceil(vmax / 10) * 10], [split - 6, M.top]);
    const yp = linear([0, 1], [size.height - M.bottom, split + 10]);
    drawAxes(c, x, ys, { xFmt: fmtFt, yLabel: "mph", grid: true });
    drawAxes(c, x, yp, { xFmt: fmtFt, xLabel: "ft along the route", grid: true });
    const steps = (vals: number[], color: string, width: number, dash: number[] = []) => {
      c.strokeStyle = color;
      c.lineWidth = width;
      c.setLineDash(dash);
      c.beginPath();
      vals.forEach((v, i) => {
        if (p.segments.length_ft[i] <= 0) return;
        const a = p.segments.start_ft[i];
        c.moveTo(x(a), ys(v));
        c.lineTo(x(a + p.segments.length_ft[i]), ys(v));
      });
      c.stroke();
      c.setLineDash([]);
    };
    c.save();
    c.beginPath();
    c.rect(M.left, M.top, size.width, split - 6 - M.top);
    c.clip();
    steps(p.segments.moving_mph, INK.accent, 2);
    steps(p.segments.effective_mph, INK.secondary, 1.5, [4, 3]);
    c.restore();
    const lollipop = (dist: number, v: number, color: string, off: number) => {
      const px = x(dist) + off;
      c.strokeStyle = color;
      c.lineWidth = 2;
      c.beginPath();
      c.moveTo(px, yp(0));
      c.lineTo(px, yp(v));
      c.stroke();
      c.fillStyle = color;
      c.beginPath();
      c.arc(px, yp(v), 3, 0, 2 * Math.PI);
      c.fill();
    };
    for (const e of model.elements) {
      if (e.kind === "light") lollipop(e.dist_ft, p.lights.p_red[e.index], INK.light, 0);
      else {
        lollipop(e.dist_ft, p.stops.p_stop[e.index], "#1baf7a", -2);
        lollipop(e.dist_ft, p.stops.p_hold[e.index], "#6250d6", 2);
      }
    }
  }, [ref, size, model, p]);

  const sc = p.scalars;
  return (
    <div className="params-view">
      <div className="legend">
        <span className="legend-item"><i style={{ background: INK.accent }} />moving speed</span>
        <span className="legend-item"><i style={{ background: INK.secondary }} />with queueing</span>
        <span className="legend-item"><i style={{ background: INK.light }} />P(red)</span>
        <span className="legend-item"><i style={{ background: "#1baf7a" }} />P(stop)</span>
        <span className="legend-item"><i style={{ background: "#6250d6" }} />P(hold)</span>
        <span>
          σ {sc.sigma_ft.toFixed(0)} ft · outliers {(sc.outlier * 100).toFixed(1)}% · resume {sc.queue_exit.toFixed(2)}/s
        </span>
      </div>
      <div className="canvas-wrap params-canvas">
        <canvas ref={ref} />
      </div>
    </div>
  );
}

export const paramsView: ViewDef = {
  id: "params",
  title: "Parameters along the route",
  hint: "Per segment speeds (mph); per light P(red) and per stop P(stop) and P(hold).",
  size: "half",
  height: 300,
  applies: () => true,
  component: ParamsView,
};
