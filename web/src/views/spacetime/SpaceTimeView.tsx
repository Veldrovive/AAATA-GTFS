// The space-time diagram: distance along the route (y) against time (x). The
// main view for synthetic routes; shares the time cursor with every other view.

import { useEffect, useMemo, useRef, useState } from "react";
import { drawAxes, fmtClock, fmtDuration, fmtFt, linear, prepare, useCanvas, type Scale } from "../../lib/canvas";
import { clockOrigin, duration, get, setTime, useStore } from "../../store/store";
import { layerOn, type ViewDef, type ViewProps } from "../registry";
import { SPACETIME_LAYERS } from "./layers";

const MARGIN = { top: 10, right: 12, bottom: 34, left: 56 };

function SpaceTimeView({ model }: ViewProps) {
  const [ref, size] = useCanvas();
  const overlay = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ t: number; ft: number } | null>(null);
  const s = useStore();
  const dur = duration(s);
  const t = s.t;
  const tz = s.meta?.local_tz ?? "America/Detroit";
  const origin = clockOrigin(s);

  const scales = useMemo((): [Scale, Scale] | null => {
    if (size.width <= 0) return null;
    const x = linear([0, Math.max(dur, 1)], [MARGIN.left, size.width - MARGIN.right]);
    const y = linear([0, model.length_ft], [size.height - MARGIN.bottom, MARGIN.top]);
    return [x, y];
  }, [size, dur, model.length_ft]);

  // Static layers: redrawn when what they show changes, not as time moves.
  useEffect(() => {
    if (!scales) return;
    const c = prepare(ref.current, size);
    if (!c) return;
    const [x, y] = scales;
    const st = get();
    drawAxes(c, x, y, {
      xLabel: "s from start",
      yLabel: "ft along the route",
      xFmt: (v) => fmtDuration(v),
      yFmt: fmtFt,
      grid: false,
    });
    c.save();
    c.beginPath();
    c.rect(x.range[0], y.range[1], x.range[1] - x.range[0], y.range[0] - y.range[1]);
    c.clip();
    for (const layer of SPACETIME_LAYERS) {
      if (!layer.dynamic && layerOn(st, layer)) layer.draw({ c, x, y, s: st, model, t: st.t });
    }
    c.restore();
  }, [
    scales,
    size,
    ref,
    model,
    s.feature,
    s.simResult,
    s.filterResult,
    s.trip,
    s.forecast,
    s.smooth,
    s.display,
    s.layers,
  ]);

  // Dynamic layers (the cursor).
  useEffect(() => {
    if (!scales) return;
    const c = prepare(overlay.current, size);
    if (!c) return;
    const [x, y] = scales;
    const st = get();
    for (const layer of SPACETIME_LAYERS) {
      if (layer.dynamic && layerOn(st, layer)) layer.draw({ c, x, y, s: st, model, t });
    }
  }, [scales, size, t, model, s.filterResult, s.layers]);

  const pos = (e: React.MouseEvent) => {
    if (!scales) return null;
    const r = (e.target as HTMLElement).getBoundingClientRect();
    const [x, y] = scales;
    return { t: x.invert(e.clientX - r.left), ft: y.invert(e.clientY - r.top) };
  };

  if (dur <= 0) {
    return <div className="empty">Run a simulation or the filter to see the space-time diagram.</div>;
  }
  return (
    <div className="canvas-wrap">
      <canvas ref={ref} />
      <canvas
        ref={overlay}
        className="overlay"
        onMouseMove={(e) => setHover(pos(e))}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => {
          const p = pos(e);
          if (p) setTime(Math.round(p.t));
        }}
      />
      {hover && hover.t >= 0 && hover.t <= dur && hover.ft >= 0 && hover.ft <= model.length_ft && (
        <div className="readout">
          {fmtDuration(hover.t)}
          {origin !== null ? ` (${fmtClock(origin + hover.t, tz)})` : ""} · {Math.round(hover.ft).toLocaleString()} ft
        </div>
      )}
    </div>
  );
}

export const spaceTimeView: ViewDef = {
  id: "spacetime",
  title: "Space-time",
  hint: "Distance along the route against time; density shaded, stops (grey) and lights (red, dashed). Click to move the cursor.",
  size: "full",
  height: 380,
  applies: () => true,
  component: SpaceTimeView,
};
