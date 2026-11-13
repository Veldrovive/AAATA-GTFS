// Layers of the map (real shapes only). To add one: write a `MapLayer` that
// adds its MapLibre sources and style layers in `add` (returning the style
// layer ids it owns, which the view shows and hides) and refreshes its data
// in `update`, then put it in `MAP_LAYERS` (added bottom to top).

import type { GeoJSONSource, Map as MlMap } from "maplibre-gl";
import type { Geometry, ModelDetail } from "../../api/types";
import { DENSITY_RAMP, INK, MODE_COLORS } from "../../lib/colors";
import { densityGrid, densityRow, particlesAt, pingIndexAt, truthAt } from "../../lib/frames";
import { pathBetween, pointAt } from "../../lib/route";
import type { State } from "../../store/store";
import type { LayerBase } from "../registry";

export interface MapLayer extends LayerBase {
  add(map: MlMap, model: ModelDetail, geometry: Geometry): string[];
  update?(map: MlMap, s: State, t: number, model: ModelDetail, geometry: Geometry): void;
}

type Fc = GeoJSON.FeatureCollection;
const empty: Fc = { type: "FeatureCollection", features: [] };

function setData(map: MlMap, source: string, data: Fc): void {
  (map.getSource(source) as GeoJSONSource | undefined)?.setData(data);
}

function point(coords: [number, number], props: Record<string, unknown> = {}): GeoJSON.Feature {
  return { type: "Feature", geometry: { type: "Point", coordinates: coords }, properties: props };
}

function rampColor(i: number): string {
  const o = i * 4;
  return `rgb(${DENSITY_RAMP[o]},${DENSITY_RAMP[o + 1]},${DENSITY_RAMP[o + 2]})`;
}

// Bin outlines along the shape, cached per bin edges.
const binLines = new WeakMap<number[], GeoJSON.Feature[]>();
function binFeatures(geometry: Geometry, edges: number[]): GeoJSON.Feature[] {
  let f = binLines.get(edges);
  if (!f) {
    f = edges.slice(0, -1).map((a, b) => ({
      type: "Feature",
      geometry: { type: "LineString", coordinates: pathBetween(geometry, a, edges[b + 1]) },
      properties: { v: 0 },
    }));
    binLines.set(edges, f);
  }
  return f;
}

export const MAP_LAYERS: MapLayer[] = [
  {
    id: "map-route",
    title: "Route",
    defaultOn: true,
    add(map, _model, g) {
      map.addSource("route", {
        type: "geojson",
        data: { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: g.lon.map((lon, i) => [lon, g.lat[i]]) } },
      });
      map.addLayer({ id: "route", type: "line", source: "route", paint: { "line-color": INK.muted, "line-width": 4, "line-opacity": 0.6 } });
      return ["route"];
    },
  },
  {
    id: "map-density",
    title: "Density along the route",
    defaultOn: true,
    display: "heatmap",
    add(map) {
      map.addSource("density", { type: "geojson", data: empty });
      const stops: (number | string)[] = [];
      for (const v of [1, 64, 128, 192, 255]) stops.push(v, rampColor(v));
      map.addLayer({
        id: "density",
        type: "line",
        source: "density",
        layout: { "line-cap": "round" },
        paint: {
          "line-color": ["interpolate", ["linear"], ["get", "v"], ...stops] as never,
          "line-width": ["interpolate", ["linear"], ["get", "v"], 0, 3, 255, 9] as never,
          "line-opacity": ["case", [">", ["get", "v"], 0], 0.9, 0] as never,
        },
      });
      return ["density"];
    },
    update(map, s, t, _model, g) {
      const grid = densityGrid(s);
      const row = grid && densityRow(grid, t);
      if (!grid || !row) return setData(map, "density", empty);
      const max = Math.max(...row) || 1;
      const feats = binFeatures(g, grid.binsFt).map((f, b) => ({ ...f, properties: { v: Math.round((row[b] / max) * 255) } }));
      setData(map, "density", { type: "FeatureCollection", features: feats.filter((f) => f.properties.v > 0) });
    },
  },
  {
    id: "map-stops",
    title: "Stops and lights",
    defaultOn: true,
    add(map, model) {
      const feats = model.elements
        .filter((e) => e.lat !== null && e.lon !== null)
        .map((e) => point([e.lon!, e.lat!], { kind: e.kind, name: e.name ?? "", idx: e.index }));
      map.addSource("elements", { type: "geojson", data: { type: "FeatureCollection", features: feats } });
      map.addLayer({
        id: "elements",
        type: "circle",
        source: "elements",
        paint: {
          "circle-radius": ["case", ["==", ["get", "kind"], "stop"], 4, 3] as never,
          "circle-color": ["case", ["==", ["get", "kind"], "stop"], INK.surface, INK.light] as never,
          "circle-stroke-color": ["case", ["==", ["get", "kind"], "stop"], INK.stop, INK.surface] as never,
          "circle-stroke-width": 1.5,
        },
      });
      return ["elements"];
    },
  },
  {
    id: "map-particles",
    title: "Particles (coloured by mode)",
    defaultOn: true,
    display: "particles",
    add(map) {
      map.addSource("particles", { type: "geojson", data: empty });
      const modes = ["moving", "queued", "light", "dwell", "hold", "done"];
      const match: (number | string)[] = [];
      modes.forEach((m, i) => match.push(i, MODE_COLORS[m]));
      map.addLayer({
        id: "particles",
        type: "circle",
        source: "particles",
        paint: {
          "circle-radius": 3,
          "circle-color": ["match", ["get", "m"], ...match, INK.muted] as never,
          "circle-opacity": 0.75,
          "circle-stroke-color": INK.surface,
          "circle-stroke-width": 0.5,
        },
      });
      return ["particles"];
    },
    update(map, s, t, _model, g) {
      const p = particlesAt(s, t);
      if (!p) return setData(map, "particles", empty);
      const n = Math.min(p.x.length, 1500);
      const feats: GeoJSON.Feature[] = [];
      for (let i = 0; i < n; i++) feats.push(point(pointAt(g, p.x[i]), { m: p.mode[i] }));
      setData(map, "particles", { type: "FeatureCollection", features: feats });
    },
  },
  {
    id: "map-ping",
    title: "Ping and truth",
    defaultOn: true,
    applies: (s) => s.feature === "replay",
    add(map) {
      map.addSource("ping", { type: "geojson", data: empty });
      map.addLayer({
        id: "ping",
        type: "circle",
        source: "ping",
        paint: {
          "circle-radius": 6,
          "circle-color": ["case", ["==", ["get", "what"], "truth"], INK.truth, INK.ping] as never,
          "circle-opacity": ["case", ["get", "fresh"], 1, 0.4] as never,
          "circle-stroke-color": INK.surface,
          "circle-stroke-width": 2,
        },
      });
      return ["ping"];
    },
    update(map, s, t, _model, g) {
      const feats: GeoJSON.Feature[] = [];
      const i = pingIndexAt(s, t);
      if (i !== null && s.filterResult) {
        const p = s.filterResult.meta.pings[i];
        feats.push(point(pointAt(g, p.y_ft), { what: "ping", fresh: p.step === Math.round(t) }));
      }
      const truth = truthAt(s, t);
      if (truth !== null) feats.push(point(pointAt(g, truth), { what: "truth", fresh: true }));
      setData(map, "ping", { type: "FeatureCollection", features: feats });
    },
  },
  {
    id: "map-start",
    title: "Simulation start",
    defaultOn: true,
    applies: (s) => s.feature === "simulate",
    add(map) {
      map.addSource("start", { type: "geojson", data: empty });
      map.addLayer({
        id: "start",
        type: "circle",
        source: "start",
        paint: { "circle-radius": 7, "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": INK.accent, "circle-stroke-width": 3 },
      });
      return ["start"];
    },
    update(map, s, _t, _model, g) {
      setData(map, "start", { type: "FeatureCollection", features: [point(pointAt(g, s.sim.startFt))] });
    },
  },
];
