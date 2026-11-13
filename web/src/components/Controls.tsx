// The sidebar: model, feature, the feature's form, display toggles and layers.

import type { ModelDetail } from "../api/types";
import { fmtClock, fmtDuration } from "../lib/canvas";
import { MODE_COLORS, MODE_LABELS } from "../lib/colors";
import {
  loadRealTrips,
  loadScheduledTrips,
  loadSimulatedTrips,
  runFilter,
  selectModel,
  selectTrip,
  simulate,
  smoothPaths,
} from "../store/actions";
import { set, setReplay, setSim, toggleLayer, useStore, type Display, type Feature } from "../store/store";
import { MAP_LAYERS, SPACETIME_LAYERS, STRIP_LAYERS } from "../views";
import type { LayerBase } from "../views/registry";

function Num(props: { label: string; value: number; min?: number; max?: number; step?: number; onChange: (v: number) => void }) {
  return (
    <label className="field">
      <span>{props.label}</span>
      <input
        type="number"
        value={props.value}
        min={props.min}
        max={props.max}
        step={props.step ?? 1}
        onChange={(e) => {
          const v = Number(e.target.value);
          if (Number.isFinite(v)) props.onChange(v);
        }}
      />
    </label>
  );
}

function SimulateForm({ model }: { model: ModelDetail }) {
  const f = useStore((s) => s.sim);
  const lim = useStore((s) => s.meta?.limits);
  const busy = useStore((s) => s.busy);
  const tz = useStore((s) => s.meta?.local_tz ?? "America/Detroit");
  const real = model.shape_id !== null;
  return (
    <div className="form">
      <Num label="Start (ft)" value={f.startFt} min={0} max={Math.floor(model.length_ft)} step={50} onChange={(v) => setSim({ startFt: v })} />
      <p className="note">Or click the route on the strip{real ? " or the map" : ""}.</p>
      <label className="field">
        <span>Starting mode</span>
        <select value={f.startMode} onChange={(e) => setSim({ startMode: e.target.value as typeof f.startMode })}>
          <option value="moving">moving</option>
          <option value="light">waiting at the nearest light</option>
          <option value="dwell">dwelling at the nearest stop</option>
          <option value="hold">holding at the nearest stop (until scheduled)</option>
        </select>
      </label>
      <label className="field">
        <span>Schedule (for holds)</span>
        <select value={f.scheduleKind} onChange={(e) => setSim({ scheduleKind: e.target.value as typeof f.scheduleKind })}>
          <option value="none">none (no holds)</option>
          <option value="nominal">nominal (model's no-hold times × slack)</option>
          {real && <option value="trip">a scheduled trip</option>}
        </select>
      </label>
      {f.scheduleKind === "nominal" && (
        <Num label="Slack ×" value={f.slack} min={0.5} max={3} step={0.05} onChange={(v) => setSim({ slack: v })} />
      )}
      {f.scheduleKind === "trip" && (
        <>
          <label className="field">
            <span>Service date</span>
            <input type="date" value={f.serviceDate} onChange={(e) => setSim({ serviceDate: e.target.value })} />
          </label>
          <button onClick={loadScheduledTrips} disabled={!!busy}>
            Load scheduled trips
          </button>
          {f.scheduledTrips.length > 0 && (
            <label className="field">
              <span>Trip</span>
              <select value={f.tripId ?? ""} onChange={(e) => setSim({ tripId: e.target.value })}>
                {f.scheduledTrips.map((t) => {
                  const first = t.departures_ts.find((x) => x !== null);
                  return (
                    <option key={t.trip_id} value={t.trip_id}>
                      {first ? fmtClock(first, tz) : "?"} · {t.trip_id}
                      {t.headsign ? ` · ${t.headsign}` : ""}
                    </option>
                  );
                })}
              </select>
            </label>
          )}
        </>
      )}
      {f.scheduleKind !== "none" && (
        <Num label="Late by (s)" value={f.latenessS} step={30} onChange={(v) => setSim({ latenessS: v })} />
      )}
      <div className="row">
        <Num label="Buses N" value={f.n} min={1} max={lim?.max_particles} step={100} onChange={(v) => setSim({ n: v })} />
        <Num label="Horizon (s)" value={f.horizonS} min={10} max={lim?.max_horizon_s} step={60} onChange={(v) => setSim({ horizonS: v })} />
      </div>
      <div className="row">
        <label className="field">
          <span>Engine</span>
          <select value={f.engine} onChange={(e) => setSim({ engine: e.target.value as typeof f.engine })}>
            <option value="auto">auto</option>
            <option value="exact">exact simulator</option>
            <option value="vectorised">vectorised (filter's)</option>
          </select>
        </label>
        <Num label="Seed" value={f.seed} onChange={(v) => setSim({ seed: v })} />
      </div>
      <button className="primary" onClick={simulate} disabled={!!busy}>
        Simulate
      </button>
    </div>
  );
}

function ReplayForm({ model }: { model: ModelDetail }) {
  const r = useStore((s) => s.replay);
  const trips = useStore((s) => s.trips);
  const counts = useStore((s) => s.tripCounts);
  const tripKey = useStore((s) => s.tripKey);
  const busy = useStore((s) => s.busy);
  const fr = useStore((s) => s.filterResult);
  const lim = useStore((s) => s.meta?.limits);
  const tz = useStore((s) => s.meta?.local_tz ?? "America/Detroit");
  const real = model.shape_id !== null;
  return (
    <div className="form">
      <label className="field">
        <span>Trips</span>
        <select
          value={r.source}
          onChange={(e) => {
            const source = e.target.value as typeof r.source;
            setReplay({ source });
            set({ trips: [], tripKey: null, trip: null, filterResult: null });
            if (source === "simulated") loadSimulatedTrips();
          }}
        >
          <option value="simulated">simulated from the model (truth known)</option>
          {real && <option value="real">real, from the database</option>}
        </select>
      </label>
      {r.source === "real" && (
        <>
          <div className="row">
            <label className="field">
              <span>From</span>
              <input type="date" value={r.realStart} onChange={(e) => setReplay({ realStart: e.target.value })} />
            </label>
            <Num label="Days" value={r.realDays} min={0.25} max={lim?.max_real_days} step={0.5} onChange={(v) => setReplay({ realDays: v })} />
          </div>
          <button onClick={loadRealTrips} disabled={!!busy}>
            Load real trips
          </button>
          {Object.keys(counts).length > 0 && (
            <p className="note">
              {counts.trajectories ?? 0} trajectories on the shape; {counts.other_stop_list ?? 0} with another stop list,{" "}
              {counts.trimmed_away ?? 0} trimmed away.
            </p>
          )}
        </>
      )}
      <div className="trip-list">
        {trips.map((t) => (
          <button key={t.key} className={t.key === tripKey ? "trip on" : "trip"} onClick={() => selectTrip(t.key)}>
            {t.source === "simulated" ? `Simulated #${t.key.slice(4)}` : `${t.start_ts ? fmtClock(t.start_ts, tz) : ""} · ${t.trip_id} · bus ${t.vehicle_id}`}
            <small>
              {t.n_pings} pings · {fmtDuration(t.duration_s)}
            </small>
          </button>
        ))}
        {!trips.length && <p className="note">No trips loaded.</p>}
      </div>
      <div className="row">
        <Num label="Particles" value={r.n} min={10} max={lim?.max_filter_particles} step={100} onChange={(v) => setReplay({ n: v })} />
        <Num label="Seed" value={r.seed} onChange={(v) => setReplay({ seed: v })} />
      </div>
      <button className="primary" onClick={runFilter} disabled={!!busy || !tripKey}>
        Run the filter
      </button>
      {fr && (
        <>
          <Num
            label="Forecast horizon (s)"
            value={r.forecastHorizonS}
            min={30}
            max={lim?.max_forecast_s}
            step={60}
            onChange={(v) => setReplay({ forecastHorizonS: v })}
          />
          <p className="note">Forecast from the current ping with the button in “Filter at the ping”.</p>
          <div className="row">
            <Num label="Smoothed paths" value={r.smoothM} min={1} max={lim?.max_smooth_paths} onChange={(v) => setReplay({ smoothM: v })} />
            <Num label="CPF particles" value={r.smoothN} min={10} max={lim?.max_smooth_particles} step={10} onChange={(v) => setReplay({ smoothN: v })} />
          </div>
          <button onClick={smoothPaths} disabled={!!busy}>
            Sample smoothed paths
          </button>
        </>
      )}
    </div>
  );
}

function LayerToggles({ title, layers }: { title: string; layers: LayerBase[] }) {
  const s = useStore();
  const shown = layers.filter((l) => !l.applies || l.applies(s));
  if (!shown.length) return null;
  return (
    <details className="layers">
      <summary>{title}</summary>
      {shown.map((l) => (
        <label key={l.id} className="check">
          <input type="checkbox" checked={s.layers[l.id] ?? l.defaultOn} onChange={(e) => toggleLayer(l.id, e.target.checked)} />
          {l.title}
        </label>
      ))}
    </details>
  );
}

export function Controls() {
  const models = useStore((s) => s.models);
  const modelId = useStore((s) => s.modelId);
  const model = useStore((s) => s.model);
  const feature = useStore((s) => s.feature);
  const display = useStore((s) => s.display);
  const modes = useStore((s) => s.meta?.display_modes);
  return (
    <aside className="sidebar">
      <h1>Bus position model</h1>
      <label className="field">
        <span>Model</span>
        <select value={modelId ?? ""} onChange={(e) => selectModel(e.target.value)}>
          {(["real", "synthetic"] as const).map((kind) => (
            <optgroup key={kind} label={kind === "real" ? "Real shapes" : "Synthetic routes"}>
              {models
                .filter((m) => m.kind === kind)
                .map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
            </optgroup>
          ))}
        </select>
      </label>
      {model && (
        <p className="note">
          {model.description}; {(model.length_ft / 5280).toFixed(2)} mi, {model.elements.filter((e) => e.kind === "stop").length} stops,{" "}
          {model.elements.filter((e) => e.kind === "light").length} lights; σ {model.sigma_ft.toFixed(0)} ft.
        </p>
      )}
      <div className="tabs" role="tablist">
        {(["simulate", "replay"] as Feature[]).map((f) => (
          <button key={f} role="tab" className={feature === f ? "tab on" : "tab"} onClick={() => set({ feature: f, t: 0, playing: false })}>
            {f === "simulate" ? "Simulate" : "Replay a trip"}
          </button>
        ))}
      </div>
      {model && (feature === "simulate" ? <SimulateForm model={model} /> : <ReplayForm model={model} />)}
      <h3>Display</h3>
      <div className="seg">
        {(["particles", "heatmap", "both"] as Display[]).map((d) => (
          <button key={d} className={display === d ? "on" : ""} onClick={() => set({ display: d })}>
            {d}
          </button>
        ))}
      </div>
      <div className="legend vertical">
        {(modes ?? []).map((m) => (
          <span key={m} className="legend-item">
            <i style={{ background: MODE_COLORS[m] }} />
            {MODE_LABELS[m] ?? m}
          </span>
        ))}
      </div>
      <LayerToggles title="Space-time layers" layers={SPACETIME_LAYERS} />
      <LayerToggles title="Strip layers" layers={STRIP_LAYERS} />
      {model?.geometry && <LayerToggles title="Map layers" layers={MAP_LAYERS} />}
    </aside>
  );
}
