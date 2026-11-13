// The view registry: every panel the app can show, in display order. To add a
// view, write a module exporting a `ViewDef` (see registry.ts) and add it here.
// Its `applies` decides for which models and features it appears.

import { mapView } from "./map/MapView";
import { paramsView } from "./ParamsView";
import { pingView } from "./PingView";
import type { ViewDef } from "./registry";
import { spaceTimeView } from "./spacetime/SpaceTimeView";
import { stripView } from "./strip/StripView";
import { summaryView } from "./SummaryView";

export const VIEWS: ViewDef[] = [stripView, mapView, pingView, paramsView, spaceTimeView, summaryView];

export { MAP_LAYERS } from "./map/layers";
export { SPACETIME_LAYERS } from "./spacetime/layers";
export { STRIP_LAYERS } from "./strip/layers";
