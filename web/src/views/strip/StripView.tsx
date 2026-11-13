// The linear strip: the whole route as a line, with the distribution at the
// time cursor. Works for every model (no map needed). Click to pick the
// simulation's start.

import { useEffect, useMemo, useState } from "react";
import type { Element } from "../../api/types";
import { drawAxes, fmtFt, linear, prepare, useCanvas } from "../../lib/canvas";
import { get, setSim, useStore } from "../../store/store";
import { layerOn, type ViewDef, type ViewProps } from "../registry";
import { STRIP_LAYERS } from "./layers";

const MARGIN = { left: 56, right: 16 };

function StripView({ model }: ViewProps) {
  const [ref, size] = useCanvas();
  const s = useStore();
  const [hover, setHover] = useState<Element | null>(null);

  const x = useMemo(() => linear([0, model.length_ft], [MARGIN.left, Math.max(MARGIN.left + 1, size.width - MARGIN.right)]), [
    model.length_ft,
    size.width,
  ]);
  const bands = useMemo(() => {
    const h = size.height;
    const axis = 30;
    return {
      elements: [4, 30] as [number, number],
      density: [32, 50] as [number, number],
      particles: [52, Math.max(60, h - axis - 12)] as [number, number],
    };
  }, [size.height]);

  useEffect(() => {
    const c = prepare(ref.current, size);
    if (!c) return;
    const st = get();
    const y = linear([0, 1], [size.height - 30, size.height - 30]);
    drawAxes(c, x, y, { xFmt: fmtFt, xLabel: "ft along the route", grid: false, noY: true });
    for (const layer of STRIP_LAYERS) {
      if (layerOn(st, layer)) layer.draw({ c, x, bands, s: st, model, t: st.t });
    }
  }, [ref, size, x, bands, model, s.t, s.simResult, s.filterResult, s.display, s.layers, s.sim.startFt, s.feature, s.trip]);

  const nearest = (px: number): Element | null => {
    let best: Element | null = null;
    let bd = 8;
    for (const e of model.elements) {
      const d = Math.abs(x(e.dist_ft) - px);
      if (d < bd) {
        bd = d;
        best = e;
      }
    }
    return best;
  };

  return (
    <div className="canvas-wrap">
      <canvas
        ref={ref}
        style={{ cursor: s.feature === "simulate" ? "crosshair" : "default" }}
        onMouseMove={(e) => setHover(nearest(e.clientX - e.currentTarget.getBoundingClientRect().left))}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => {
          if (get().feature !== "simulate") return;
          const ft = x.invert(e.clientX - e.currentTarget.getBoundingClientRect().left);
          setSim({ startFt: Math.round(Math.max(0, Math.min(model.length_ft, ft))) });
        }}
      />
      {hover && (
        <div className="readout">
          {hover.kind === "stop"
            ? `Stop ${hover.index + 1}${hover.name ? `: ${hover.name}` : ""}${hover.code ? ` (#${hover.code})` : ""}`
            : `Light ${hover.index + 1}`}{" "}
          · {Math.round(hover.dist_ft).toLocaleString()} ft
        </div>
      )}
    </div>
  );
}

export const stripView: ViewDef = {
  id: "strip",
  title: "Route strip",
  hint: "The route as a line at the time cursor: density band, particles by mode. Click to set the simulation's start.",
  size: "full",
  height: 170,
  applies: () => true,
  component: StripView,
};
