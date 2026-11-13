// The extension points. A view is a panel in the main grid; a layer is
// something drawn inside a view that has layers (the space-time diagram, the
// strip, the map). Each is a self-contained module; register views in
// views/index.ts and layers in the owning view's layers.ts.

import type { ComponentType } from "react";
import type { ModelDetail } from "../api/types";
import type { Feature, State } from "../store/store";

export interface ViewContext {
  model: ModelDetail;
  feature: Feature;
}

export interface ViewProps {
  model: ModelDetail;
}

export interface ViewDef {
  id: string;
  title: string;
  /** A one-line description shown under the title. */
  hint?: string;
  /** "full": the whole width of the grid; "half": half of it. */
  size: "full" | "half";
  /** CSS height of the panel body. */
  height: number;
  applies(ctx: ViewContext): boolean;
  component: ComponentType<ViewProps>;
}

/** What every layer declares. Layers of a kind share a draw signature (below). */
export interface LayerBase {
  id: string;
  title: string;
  defaultOn: boolean;
  /** Which display toggle it belongs to, if any (hidden when that display is off). */
  display?: "particles" | "heatmap";
  /** Whether it applies at all (to the feature, the model, what's loaded). */
  applies?(s: State): boolean;
}

export function layerOn(s: State, layer: LayerBase): boolean {
  if (layer.applies && !layer.applies(s)) return false;
  if (layer.display === "particles" && s.display === "heatmap") return false;
  if (layer.display === "heatmap" && s.display === "particles") return false;
  return s.layers[layer.id] ?? layer.defaultOn;
}
