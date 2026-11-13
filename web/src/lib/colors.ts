// Colours: one categorical slot per display mode (fixed order, never cycled),
// one sequential blue ramp for density, and reference-line inks.

export const MODE_COLORS: Record<string, string> = {
  moving: "#2a78d6",
  queued: "#eda100",
  light: "#e34948",
  dwell: "#1baf7a",
  hold: "#6250d6",
  done: "#8a8984",
};

export const MODE_LABELS: Record<string, string> = {
  moving: "moving",
  queued: "queued in traffic",
  light: "waiting at a light",
  dwell: "dwelling at a stop",
  hold: "holding for the schedule",
  done: "finished",
};

export const INK = {
  primary: "#0b0b0b",
  secondary: "#52514e",
  muted: "#8a8984",
  grid: "#e6e5e1",
  surface: "#fcfcfb",
  stop: "#52514e",
  light: "#e34948",
  ping: "#0b0b0b",
  truth: "#eb6834",
  forecast: "#6250d6",
  accent: "#2a78d6",
};

/** Sequential single-hue ramp (light → dark blue), 256 RGBA entries; 0 is transparent. */
export const DENSITY_RAMP: Uint8ClampedArray = (() => {
  const stops = [
    [232, 241, 252],
    [170, 203, 240],
    [96, 157, 222],
    [42, 120, 214],
    [21, 74, 145],
    [12, 40, 82],
  ];
  const out = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const f = (i / 255) * (stops.length - 1);
    const k = Math.min(stops.length - 2, Math.floor(f));
    const u = f - k;
    for (let c = 0; c < 3; c++) out[i * 4 + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * u;
    // Fade in from transparent so empty space stays the surface.
    out[i * 4 + 3] = i === 0 ? 0 : Math.min(255, 60 + i * 2);
  }
  return out;
})();

export function rampCss(v: number): string {
  const i = Math.max(0, Math.min(255, Math.round(v))) * 4;
  return `rgba(${DENSITY_RAMP[i]},${DENSITY_RAMP[i + 1]},${DENSITY_RAMP[i + 2]},${DENSITY_RAMP[i + 3] / 255})`;
}

export function modeColor(modes: string[], code: number): string {
  return MODE_COLORS[modes[code]] ?? INK.muted;
}
