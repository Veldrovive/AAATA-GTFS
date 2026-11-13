// The simulation's summary: position quantiles against time, the probability
// of having left chosen stops by each time (arrival-time distributions), and
// the share of buses in each mode.

import { useMemo } from "react";
import { LineChart, type Series } from "../components/LineChart";
import { fmtFt } from "../lib/canvas";
import { INK, MODE_COLORS, MODE_LABELS } from "../lib/colors";
import { set, useStore } from "../store/store";
import type { ViewDef, ViewProps } from "./registry";

// Categorical slots in fixed order, for up to four chosen stops.
const STOP_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"];
const NO_MODES: string[] = [];
const pct = (v: number) => `${Math.round(v * 100)}%`;

function SummaryView({ model }: ViewProps) {
  const r = useStore((s) => s.simResult);
  const t = useStore((s) => s.t);
  const chosen = useStore((s) => s.selectedStops);
  const modes = useStore((s) => s.meta?.display_modes ?? NO_MODES);
  const stops = useMemo(() => model.elements.filter((e) => e.kind === "stop"), [model]);

  const quantSeries = useMemo((): Series[] => {
    if (!r) return [];
    const q = r.quantiles;
    const k = q.levels.length;
    return q.levels.map((lv, j) => ({
      label: `${Math.round(lv * 100)}%`,
      color: lv === 0.5 ? INK.primary : INK.secondary,
      dash: lv === 0.5 ? undefined : lv < 0.1 || lv > 0.9 ? [2, 3] : [5, 3],
      width: lv === 0.5 ? 2 : 1,
      values: Array.from({ length: q.rows }, (_, i) => q.data[i * k + j]),
    }));
  }, [r]);

  const stopSeries = useMemo((): Series[] => {
    if (!r) return [];
    const len = r.departed.shape[1];
    return chosen.slice(0, 4).map((j, c) => ({
      label: `stop ${j + 1}${stops[j]?.name ? ` ${stops[j].name}` : ""}`,
      color: STOP_COLORS[c],
      values: Array.from({ length: len }, (_, i) => r.departed.data[j * len + i] / 255),
    }));
  }, [r, chosen, stops]);

  const modeSeries = useMemo((): Series[] => {
    if (!r) return [];
    const { n, n_frames } = r.meta;
    const counts = modes.map(() => new Float32Array(n_frames));
    for (let f = 0; f < n_frames; f++) {
      for (let i = 0; i < n; i++) counts[r.mode.data[f * n + i]][f] += 1 / n;
    }
    return modes.map((m, i) => ({ label: MODE_LABELS[m] ?? m, color: MODE_COLORS[m] ?? INK.muted, values: counts[i] }));
  }, [r, modes]);

  if (!r) return <div className="empty">Pick a start on the strip or map and run a simulation.</div>;
  const dur = r.meta.horizon_s;
  const toggle = (j: number) =>
    set((s) => ({
      selectedStops: s.selectedStops.includes(j) ? s.selectedStops.filter((x) => x !== j) : [...s.selectedStops, j].slice(-4),
    }));
  return (
    <div className="summary">
      <div className="summary-col">
        <h4>Position quantiles</h4>
        <LineChart series={quantSeries} xMax={dur} yDomain={[0, model.length_ft]} yFmt={fmtFt} cursor={t} />
      </div>
      <div className="summary-col">
        <h4>P(left the stop by t)</h4>
        <LineChart series={stopSeries} xMax={dur} yDomain={[0, 1]} yFmt={pct} cursor={t} />
        <div className="chips">
          {stops.map((e) => (
            <button
              key={e.index}
              className={chosen.includes(e.index) ? "chip on" : "chip"}
              title={`${e.name ?? "stop"} · ${Math.round(e.dist_ft)} ft`}
              onClick={() => toggle(e.index)}
            >
              {e.index + 1}
            </button>
          ))}
        </div>
      </div>
      <div className="summary-col">
        <h4>Mode share</h4>
        <LineChart series={modeSeries} dt={r.meta.stride} xMax={dur} yDomain={[0, 1]} yFmt={pct} cursor={t} stacked />
      </div>
    </div>
  );
}

export const summaryView: ViewDef = {
  id: "summary",
  title: "Simulation summary",
  hint: "Quantiles of position, P(left stop k by t) for the chosen stops (up to four), and the share of buses in each mode.",
  size: "full",
  height: 300,
  applies: ({ feature }) => feature === "simulate",
  component: SummaryView,
};
