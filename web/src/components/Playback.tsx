// Playback: play/pause, a time slider, speed, stepping by seconds and pings.

import { useEffect } from "react";
import { fmtClock, fmtDuration } from "../lib/canvas";
import { pingIndexAt } from "../lib/frames";
import { clockOrigin, duration, get, set, setTime, useStore } from "../store/store";

const SPEEDS = [1, 2, 5, 10, 30, 60];

export function usePlaybackLoop(): void {
  const playing = useStore((s) => s.playing);
  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const s = get();
      const dt = ((now - last) / 1000) * s.speed;
      last = now;
      const d = duration(s);
      const t = s.t + dt;
      if (t >= d) set({ t: d, playing: false });
      else set({ t });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing]);
}

function stepPing(dir: 1 | -1): void {
  const s = get();
  const pings = s.filterResult?.meta.pings ?? s.trip?.steps.map((step) => ({ step }));
  if (!pings || !pings.length) return;
  const t = Math.round(s.t);
  if (dir > 0) {
    const next = pings.find((p) => p.step > t);
    if (next) setTime(next.step);
  } else {
    const prev = [...pings].reverse().find((p) => p.step < t);
    if (prev) setTime(prev.step);
  }
  set({ playing: false });
}

export function Playback() {
  const s = useStore();
  const d = duration(s);
  const origin = clockOrigin(s);
  const tz = s.meta?.local_tz ?? "America/Detroit";
  const ping = s.feature === "replay" ? pingIndexAt(s, s.t) : null;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT" || (e.target as HTMLElement).tagName === "SELECT") return;
      if (e.key === " ") {
        e.preventDefault();
        set((st) => ({ playing: !st.playing }));
      } else if (e.key === "ArrowRight") setTime(get().t + (e.shiftKey ? 10 : 1));
      else if (e.key === "ArrowLeft") setTime(get().t - (e.shiftKey ? 10 : 1));
      else if (e.key === "]") stepPing(1);
      else if (e.key === "[") stepPing(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return (
    <div className="playback">
      <button className="play" disabled={d <= 0} onClick={() => set((st) => ({ playing: !st.playing, t: st.t >= d ? 0 : st.t }))}>
        {s.playing ? "❚❚ Pause" : "▶ Play"}
      </button>
      <button onClick={() => setTime(s.t - 10)} title="Back 10 s (shift ←)">−10 s</button>
      <button onClick={() => setTime(s.t - 1)} title="Back 1 s (←)">−1 s</button>
      <button onClick={() => setTime(s.t + 1)} title="Forward 1 s (→)">+1 s</button>
      <button onClick={() => setTime(s.t + 10)} title="Forward 10 s (shift →)">+10 s</button>
      {s.feature === "replay" && (
        <>
          <button onClick={() => stepPing(-1)} title="Previous ping ([)">◀ ping</button>
          <button onClick={() => stepPing(1)} title="Next ping (])">ping ▶</button>
        </>
      )}
      <input
        className="slider"
        type="range"
        min={0}
        max={Math.max(d, 1)}
        step={1}
        value={Math.round(s.t)}
        onChange={(e) => {
          set({ playing: false });
          setTime(Number(e.target.value));
        }}
      />
      <span className="time">
        {fmtDuration(s.t)} / {fmtDuration(d)}
        {origin !== null && <> · {fmtClock(origin + s.t, tz)}</>}
        {ping !== null && <> · ping {ping + 1}</>}
      </span>
      <label className="speed">
        speed
        <select value={s.speed} onChange={(e) => set({ speed: Number(e.target.value) })}>
          {SPEEDS.map((v) => (
            <option key={v} value={v}>
              {v}×
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}
