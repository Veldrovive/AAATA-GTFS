// A small canvas line / stacked-area chart against time, with the shared time
// cursor, a legend and a hover readout.

import { useEffect, useMemo, useState } from "react";
import { drawAxes, fmtDuration, linear, prepare, useCanvas } from "../lib/canvas";
import { INK } from "../lib/colors";
import { setTime } from "../store/store";

export interface Series {
  label: string;
  color: string;
  /** Values at times `t0 + i * dt`. */
  values: ArrayLike<number>;
  dash?: number[];
  width?: number;
}

interface Props {
  series: Series[];
  t0?: number;
  dt?: number;
  xMax: number;
  yDomain: [number, number];
  yFmt?: (v: number) => string;
  yLabel?: string;
  cursor: number;
  /** Stack the series as filled areas (they should sum to at most the domain's top). */
  stacked?: boolean;
  legend?: boolean;
}

const M = { top: 8, right: 10, bottom: 24, left: 46 };

export function LineChart({ series, t0 = 0, dt = 1, xMax, yDomain, yFmt, yLabel, cursor, stacked, legend = true }: Props) {
  const [ref, size] = useCanvas();
  const [hover, setHover] = useState<number | null>(null);
  const scales = useMemo(() => {
    const x = linear([0, Math.max(1, xMax)], [M.left, Math.max(M.left + 1, size.width - M.right)]);
    const y = linear(yDomain, [Math.max(M.top + 1, size.height - M.bottom), M.top]);
    return { x, y };
  }, [size, xMax, yDomain]);

  useEffect(() => {
    const c = prepare(ref.current, size);
    if (!c) return;
    const { x, y } = scales;
    drawAxes(c, x, y, { xFmt: fmtDuration, yFmt, yLabel });
    if (stacked) {
      const n = series[0]?.values.length ?? 0;
      const base = new Float64Array(n);
      for (const sr of series) {
        c.beginPath();
        for (let i = 0; i < n; i++) c.lineTo(x(t0 + i * dt), y(base[i] + sr.values[i]));
        for (let i = n - 1; i >= 0; i--) c.lineTo(x(t0 + i * dt), y(base[i]));
        c.closePath();
        c.fillStyle = sr.color;
        c.globalAlpha = 0.85;
        c.fill();
        for (let i = 0; i < n; i++) base[i] += sr.values[i];
      }
      c.globalAlpha = 1;
    } else {
      for (const sr of series) {
        c.strokeStyle = sr.color;
        c.lineWidth = sr.width ?? 2;
        c.setLineDash(sr.dash ?? []);
        c.beginPath();
        for (let i = 0; i < sr.values.length; i++) {
          const px = x(t0 + i * dt);
          const py = y(sr.values[i]);
          if (i) c.lineTo(px, py);
          else c.moveTo(px, py);
        }
        c.stroke();
      }
      c.setLineDash([]);
    }
    const px = Math.round(x(cursor)) + 0.5;
    c.strokeStyle = INK.accent;
    c.lineWidth = 1.5;
    c.beginPath();
    c.moveTo(px, y.range[0]);
    c.lineTo(px, y.range[1]);
    c.stroke();
  }, [ref, size, scales, series, t0, dt, cursor, stacked, yFmt, yLabel]);

  const at = hover ?? cursor;
  const idx = Math.round((at - t0) / dt);
  return (
    <div className="chart">
      <div className="canvas-wrap">
        <canvas
          ref={ref}
          onMouseMove={(e) => setHover(scales.x.invert(e.clientX - e.currentTarget.getBoundingClientRect().left))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => setTime(Math.round(scales.x.invert(e.clientX - e.currentTarget.getBoundingClientRect().left)))}
        />
      </div>
      {legend && (
        <div className="legend">
          <span className="legend-t">{fmtDuration(at)}</span>
          {series.map((sr) => {
            const v = idx >= 0 && idx < sr.values.length ? sr.values[idx] : NaN;
            return (
              <span key={sr.label} className="legend-item">
                <i style={{ background: sr.color }} />
                {sr.label}
                {Number.isFinite(v) && <b>{yFmt ? yFmt(v) : v.toFixed(2)}</b>}
              </span>
            );
          })}
        </div>
      )}
    </div>
  );
}
