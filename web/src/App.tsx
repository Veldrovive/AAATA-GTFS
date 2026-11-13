// The app shell: sidebar, the registered views that apply, playback and credits.

import { useEffect } from "react";
import { Controls } from "./components/Controls";
import { Playback, usePlaybackLoop } from "./components/Playback";
import { init } from "./store/actions";
import { set, useStore } from "./store/store";
import { VIEWS } from "./views";
import { TILE_CREDIT } from "./views/map/MapView";

function Views() {
  const model = useStore((s) => s.model);
  const feature = useStore((s) => s.feature);
  const hidden = useStore((s) => s.hiddenViews);
  if (!model) return <div className="empty">Loading the model…</div>;
  const views = VIEWS.filter((v) => v.applies({ model, feature }));
  return (
    <div className="views">
      {views.map((v) => {
        const Comp = v.component;
        const isHidden = hidden[v.id];
        return (
          <section key={`${v.id}:${model.id}`} className={`panel ${v.size}`} data-view={v.id}>
            <header>
              <h2>{v.title}</h2>
              {v.hint && <p>{v.hint}</p>}
              <button
                className="hide"
                title={isHidden ? "Show" : "Hide"}
                onClick={() => set((s) => ({ hiddenViews: { ...s.hiddenViews, [v.id]: !isHidden } }))}
              >
                {isHidden ? "show" : "hide"}
              </button>
            </header>
            {!isHidden && (
              <div className="panel-body" style={{ height: v.height }}>
                <Comp model={model} />
              </div>
            )}
          </section>
        );
      })}
    </div>
  );
}

function StatusLine() {
  const busy = useStore((s) => s.busy);
  const error = useStore((s) => s.error);
  const status = useStore((s) => s.status);
  return (
    <div className="status" role="status">
      {busy && <span className="busy">{busy}…</span>}
      {error && <span className="error">{error}</span>}
      {!busy && !error && status && <span>{status}</span>}
    </div>
  );
}

function Credits() {
  const credits = useStore((s) => s.meta?.credits ?? null);
  return (
    <footer className="credits">
      {(credits ?? []).map((c) => (
        <span key={c}>{c}</span>
      ))}
      <span>{TILE_CREDIT}</span>
    </footer>
  );
}

export function App() {
  useEffect(() => {
    init();
  }, []);
  usePlaybackLoop();
  return (
    <div className="app">
      <Controls />
      <main>
        <StatusLine />
        <Playback />
        <Views />
        <Credits />
      </main>
    </div>
  );
}
