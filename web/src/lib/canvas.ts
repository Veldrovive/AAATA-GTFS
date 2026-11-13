// Small canvas helpers: a HiDPI canvas that tracks its element's size, linear
// scales and recessive axes.

import { useEffect, useRef, useState } from "react";
import { INK } from "./colors";

export interface Size {
  width: number;
  height: number;
}

/** A canvas sized to its container (CSS px), drawn at devicePixelRatio. */
export function useCanvas(): [React.RefObject<HTMLCanvasElement>, Size] {
  const ref = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState<Size>({ width: 0, height: 0 });
  // The canvas may mount after the component does (empty states), so follow its parent.
  const [parent, setParent] = useState<HTMLElement | null>(null);
  useEffect(() => {
    const p = ref.current?.parentElement ?? null;
    if (p !== parent) setParent(p);
  });
  useEffect(() => {
    const el = parent;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      setSize({ width: el.clientWidth, height: el.clientHeight });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [parent]);
  return [ref, size];
}

/** Resets a canvas to `size` at the device's pixel ratio; returns its context (CSS px units). */
export function prepare(canvas: HTMLCanvasElement | null, size: Size): CanvasRenderingContext2D | null {
  if (!canvas || size.width <= 0 || size.height <= 0) return null;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(size.width * dpr);
  const h = Math.round(size.height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    canvas.style.width = `${size.width}px`;
    canvas.style.height = `${size.height}px`;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, size.width, size.height);
  return ctx;
}

export interface Scale {
  (v: number): number;
  invert(p: number): number;
  domain: [number, number];
  range: [number, number];
}

export function linear(domain: [number, number], range: [number, number]): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const k = d1 !== d0 ? (r1 - r0) / (d1 - d0) : 0;
  const f = ((v: number) => r0 + (v - d0) * k) as Scale;
  f.invert = (p: number) => (k ? d0 + (p - r0) / k : d0);
  f.domain = domain;
  f.range = range;
  return f;
}

/** "Nice" tick values for a domain. */
export function ticks(d0: number, d1: number, count = 6): number[] {
  const span = d1 - d0;
  if (!(span > 0)) return [d0];
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) ?? 10 * mag;
  const out = [];
  for (let v = Math.ceil(d0 / step) * step; v <= d1 + 1e-9; v += step) out.push(Math.round(v / step) * step);
  return out;
}

export interface Margins {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export function drawAxes(
  ctx: CanvasRenderingContext2D,
  x: Scale,
  y: Scale,
  opts: { xLabel?: string; yLabel?: string; xFmt?: (v: number) => string; yFmt?: (v: number) => string; grid?: boolean; noY?: boolean },
): void {
  const [x0, x1] = x.range;
  const [y0, y1] = y.range; // y0 is the bottom
  ctx.save();
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = INK.secondary;
  ctx.strokeStyle = INK.grid;
  ctx.lineWidth = 1;
  const xf = opts.xFmt ?? ((v: number) => String(v));
  const yf = opts.yFmt ?? ((v: number) => String(v));
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of ticks(Math.min(...x.domain), Math.max(...x.domain), Math.max(2, Math.floor((x1 - x0) / 90)))) {
    const p = Math.round(x(v)) + 0.5;
    if (opts.grid !== false) {
      ctx.beginPath();
      ctx.moveTo(p, y0);
      ctx.lineTo(p, y1);
      ctx.stroke();
    }
    ctx.fillText(xf(v), p, y0 + 4);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const yTicks = opts.noY ? [] : ticks(Math.min(...y.domain), Math.max(...y.domain), Math.max(2, Math.floor((y0 - y1) / 40)));
  for (const v of yTicks) {
    const p = Math.round(y(v)) + 0.5;
    if (opts.grid !== false) {
      ctx.beginPath();
      ctx.moveTo(x0, p);
      ctx.lineTo(x1, p);
      ctx.stroke();
    }
    ctx.fillText(yf(v), x0 - 4, p);
  }
  ctx.strokeStyle = INK.muted;
  ctx.beginPath();
  ctx.moveTo(x0, y0 + 0.5);
  ctx.lineTo(x1, y0 + 0.5);
  ctx.stroke();
  if (opts.xLabel) {
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText(opts.xLabel, x1, y0 + 18);
  }
  if (opts.yLabel) {
    ctx.translate(12, (y0 + y1) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(opts.yLabel, 0, 0);
  }
  ctx.restore();
}

export function fmtFt(v: number): string {
  return Math.abs(v) >= 10000 ? `${(v / 1000).toFixed(0)}k` : Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k` : `${v}`;
}

export function fmtDuration(s: number): string {
  const neg = s < 0;
  s = Math.abs(Math.round(s));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${neg ? "−" : ""}${m}:${String(r).padStart(2, "0")}`;
}

export function fmtClock(epoch: number, tz: string): string {
  return new Intl.DateTimeFormat("en-US", {
    timeZone: tz,
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  }).format(new Date(epoch * 1000));
}
