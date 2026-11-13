// The map (MapLibre GL, keyless CARTO tiles), for models on a real shape.
// Click near the route to set the simulation's start.

import maplibregl, { type Map as MlMap } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import { useEffect, useRef, useState } from "react";
import { nearestDist } from "../../lib/route";
import { get, setSim, useStore } from "../../store/store";
import { layerOn, type ViewDef, type ViewProps } from "../registry";
import { MAP_LAYERS } from "./layers";

export const TILE_CREDIT = "Map tiles © Esri — Esri, HERE, Garmin, © OpenStreetMap contributors, and the GIS user community";

function MapView({ model }: ViewProps) {
  const el = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MlMap | null>(null);
  const owned = useRef<Record<string, string[]>>({});
  const [ready, setReady] = useState(false);
  const s = useStore();
  const g = model.geometry;

  useEffect(() => {
    if (!el.current || !g) return;
    const map = new maplibregl.Map({
      container: el.current,
      style: {
        version: 8,
        sources: {
          // Keyless Esri World Gray Canvas, as the folium route map uses.
          basemap: {
            type: "raster",
            tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"],
            tileSize: 256,
            attribution: TILE_CREDIT,
            maxzoom: 16,
          },
        },
        layers: [{ id: "basemap", type: "raster", source: "basemap" }],
      },
      attributionControl: { compact: false },
      bounds: [
        [Math.min(...g.lon), Math.min(...g.lat)],
        [Math.max(...g.lon), Math.max(...g.lat)],
      ],
      fitBoundsOptions: { padding: 30 },
    });
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    map.on("load", () => {
      for (const layer of MAP_LAYERS) owned.current[layer.id] = layer.add(map, model, g);
      setReady(true);
    });
    map.on("click", (e) => {
      if (get().feature !== "simulate") return;
      const { distFt, offsetFt } = nearestDist(g, e.lngLat.lng, e.lngLat.lat);
      if (offsetFt < 600) setSim({ startFt: Math.round(distFt) });
    });
    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
      setReady(false);
    };
  }, [model, g]);

  // Data and visibility follow the store (the time cursor included).
  useEffect(() => {
    const map = mapRef.current;
    if (!ready || !map || !g) return;
    const st = get();
    const t = Math.round(st.t);
    for (const layer of MAP_LAYERS) {
      const on = layerOn(st, layer);
      for (const id of owned.current[layer.id] ?? []) map.setLayoutProperty(id, "visibility", on ? "visible" : "none");
      if (on) layer.update?.(map, st, t, model, g);
    }
  }, [ready, model, g, Math.round(s.t), s.simResult, s.filterResult, s.trip, s.display, s.layers, s.sim.startFt, s.feature]);

  if (!g) return <div className="empty">No map for this model (a synthetic route).</div>;
  return <div ref={el} className="map" />;
}

export const mapView: ViewDef = {
  id: "map",
  title: "Map",
  hint: "Density along the route and particles by mode at the time cursor. Click near the route to set the start.",
  size: "half",
  height: 420,
  applies: ({ model }) => model.geometry !== null,
  component: MapView,
};
