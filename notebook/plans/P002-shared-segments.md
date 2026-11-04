# P002: Segments shared between routes (a street network)

- **Status:** next (decided 2026-11-03: before P001). Design settled with the user
  2026-11-03; one question below (parameter tying) still needs confirming.
- **Goal:** the base ability to model every route at once, with parameters on a network
  of streets rather than on each shape.

## Why

- Every fit so far is one shape on its own: its segments, stops and lights have their own
  parameters, learned only from that shape's trips. But many streets carry several routes
  (Washtenaw, downtown Ann Arbor around Blake Transit Center, State St), so the same stretch
  of road is learned separately, from a fraction of the buses that drive it.
- **E014:** 2.3× the trips on one shape gave the same model and the same forecasts. More
  trips per *shape* doesn't help; more trips per *stretch of road* in each period (time of
  day, P001) might, because it's the rush-hour traffic per stretch that the model lacks.
- Shapes with few trips (most routes have 20–35 per shape per weekday, short-turn shapes
  far fewer; routes 34, 63, 64 have ~100 trips a week) borrow strength from the routes
  they share streets with.
- It generalises to detours and new patterns made of streets the network already has:
  route 22's `shp-22-01` (Nixon detour, E015) and the ~1,200 detoured trajectories
  reconstruction drops each week could be fitted as paths through the network.

## Decided (with the user)

- **P002 before P001.** Time of day comes later, on top of the network (more trips per
  segment per period makes P001's estimates steadier).
- **The network is built from the GTFS shapes** (not OSM ways).
- **A directed graph.** Nodes are segment boundaries, placed relatively evenly, plus
  traffic lights and bus stops. Edges go between consecutive nodes and record which routes
  traverse them. Each direction of a street is its own edge.
- **Stop parameters are per route** (dwell depends on the route's riders).
- **Node spacing ~25 ft, configurable** (`--node-ft`): the network's nodes are the model's
  cells, shared by every shape on a street.
- **Matching tolerance** (merging shapes) is set by inspection on the map, and
  configurable.
- **Fully shared edges** to start (no per-route offsets; those are a later experiment).
- **First fit is a test on Washtenaw only:** the shapes of the routes that drive it
  (4, 104, and whichever others share it), compared with E014's per-shape route 4 fit.
- **Held-out split stays random by trip** for now; split by day once there are weeks of
  data (P001).

## Nodes every 25 ft: grid vs parameters (proposed; confirm with the user)

With nodes every ~25 ft, the network *is* the cell grid: each shape's cells are its path's
nodes, so shapes on a shared street use the same cells (today each shape has its own grid,
offset by its own drawing). Cells then vary a little in length around 25 ft (the mph →
advance-probability mapping and observation centres use each node's distance, not a fixed
`cell_ft`).

But a bus crosses a 25 ft edge in about a second, and pings are ~30 s apart, so speed and
queue parameters per 25 ft edge are barely identified (route 4 alone would have ~1,600
sets). **Proposed: two configurable levels.**

- **Nodes** (the grid): every ~25 ft (`--node-ft`), plus stops and lights.
- **Parameter groups:** runs of consecutive edges that share movement and queue-entry
  parameters. Default: between consecutive stops and lights (and junctions where routes
  join or part), as segments are today, with a maximum length (`--group-ft`) splitting long
  ones. `--group-ft 25` gives per-edge parameters; then add a smoothness penalty between
  neighbouring edges.

Groups are only an index from edges to parameter rows (the same gather as below), so
changing them needs no change to the model.
## How per-route stops are represented (proposed; confirm with the user)

The user's first sketch: each physical stop becomes several stop nodes, one per route,
and the edges into each per-route stop node carry only that route. That branches the graph
at every shared stop, so the edges on either side of each stop become single-route and
aren't shared. Downtown and on Washtenaw, where pooling matters most, stops are a few
hundred to a thousand feet apart, so little road would be shared.

**Proposed instead: one node per physical place, with per-route stop parameters keyed by
(node, route).** The model is the same (each route has its own P(stop) and dwell at
each stop), but edges stay shared. A route that passes a stop it doesn't serve (the 104
express on Washtenaw) treats that node as a plain segment boundary, so every route's
segments line up with the network's edges. In general: edges and lights carry shared
parameters; per-route behaviour lives on (node, route) pairs.

## How it fits the code

The model already has this structure inside one shape, so the change is mostly in what
the parameters are indexed by:

- A `Layout` is a line of cells whose **segments run between consecutive elements (stops,
  lights) and plain `boundaries`**: the network's nodes *are* elements and boundaries, and
  its edges *are* segments. A shape's layout becomes its path through the network: a
  boundary at every network node it passes, an element at each light and each stop it
  serves.
- `ForwardModel` only reads parameters through `Parameters.constrained()`: arrays with one
  row per segment, light and stop of its layout (`_kernel`). With a network, a single
  `NetworkParameters` module holds one row per edge, light node and (stop node, route),
  and each layout gets its rows by **gathering with index arrays** (segment → edge, light
  element → light node, stop element → (node, route) row). The chain, the forward pass,
  `ReferenceChain` and its agreement test are untouched: they still see one layout.
- `ForwardModel` stays one per shape (batched over that shape's trips); the objective is
  the sum over shapes. Minibatch Adam samples (shape, trips) batches; L-BFGS accumulates the
  gradient over chunks as `fit_lbfgs(chunk=...)` already does. Memory per trip is
  unchanged (~0.6 GB at route 4's length), so the GPU budget is set by the chunk size, not
  by the number of routes.
- What stays per shape / per route: holds (P(hold | early) per (route, timepoint), since
  schedules differ), and the trips' observations. σ, outliers and queue exit stay global
  as today.
- Movement speeds are per-cell advance probabilities, so an edge's parameters mean the
  same thing on every shape that drives it, whatever its cell grid.

## Building the network (from the shapes)

1. Take the static shapes in effect (one static version), with stop spurs cut
   (`ShapeGeometry`); for the first fit, only the shapes that drive Washtenaw.
2. Merge overlapping stretches: walk each shape and match it to existing edges within a
   distance tolerance **and** the same heading (so the two directions of a street, and a
   street a shape drives twice, stay apart); unmatched stretches become new edges. Where
   shapes join or part, add a node.
3. Add nodes at every stop (one per physical stop, by GTFS `stop_id`) and every OSM light
   (`lights_on_shape`, snapped once to the network), then fill in nodes so they're evenly
   spaced at ~`--node-ft` (25 ft) between them.
4. Merge nodes closer than a minimum spacing (a stop at a light; two nodes in one cell),
   *once on the network*, so every shape agrees on them; each grid node can be at most one
   stop or light. Today `build_layout` drops
   colliding elements per shape, which would differ between shapes.
5. Record on each edge the routes (and shapes) that traverse it; each shape's path is its
   sequence of edges with the distance of each node along the shape.
6. Save the network as a versioned artifact (nodes, edges, route sets, per-shape paths),
   keyed by static version and signals blob, so fits name the network they used.

## Progress

- 2026-11-03, branch `shared-segments`: step 1 is written (`model/network.py`,
  `visualization/network_map.py`, `scripts/plot_network.py`, `tests/test_network.py`).
  All 87 shapes of the current static version build in ~17 s: 59k nodes, 595 junctions,
  280 mi of edges (80 mi driven by 2+ routes); every path stays within ~30–56 ft of its
  shape. Route 4 shares most with 104 (then 66, 67, 65). Waiting on the user's check
  of the map (`--routes 4,104`): short forks where shapes loop or turn tightly
  (Arborland, Golfside, Blake Transit Center, Ypsilanti), 150–500 ft distance jumps on a
  few shapes, and stops placed on two nodes (38 system-wide, 1 on 4/104).
- 2026-11-03: the problems' causes (shapes driving a stretch twice, kinks one shape has,
  shapes drawn up to ~50 ft apart, stops approached from several directions) and fixes:
  a shape now reuses its own nodes on a revisit, node distances are projected locally
  and by heading, and only same-direction duplicate stops are flagged. At 30 / 40 / 50 ft
  tolerance: 535 / 520 / 502 junctions, 24–27 jumps over 75 ft (1 over 200), 17 / 12 / 10
  duplicate stops, but 256 / 641 / 1,245 nodes over 30 ft from their shape. Maps at each
  tolerance for the user to choose from.
- 2026-11-03: the user accepted the network (30 ft). Steps 2–5 are written: each shape
  keeps its own cells (no change to the chain: the network only says which parameters
  are the same), `network_layouts`, `NetworkParameters` / `LayoutView`,
  `scripts/fit_network.py`. First fit: E016 (routes 4 and 104).
- E016 result: the network fit works and route 4 looks like its per-shape fits, but
  fully shared parameters fail for the express 104 (forecasts ~1,200 ft behind at 10 min):
  route 4's stop waits go into the shared queue. Next to discuss: a per-shape baseline on
  the same split, and per-route offsets on movement and queue entry.
- E017 (all routes, user's call: "more data could fix the stop attribution"): it largely
  does. P(stop) on route 4 0.05 → 0.4, 104's bias halves, forecasts improve on all three
  compared shapes; σ 31.5 ft and likelihood worse; 12.5 h on one GPU, not converged.
  Fitting all routes needed shape-grouped Adam minibatches and batches bounded by cells ×
  seconds (`--adam-shapes`, `--max-cell-seconds`).

## Steps

1. `model/network.py`: build the graph from a static version's shapes and the signals;
   a check script drawing it on the folium map (edges coloured by number of routes; nodes
   by kind) to inspect the merges by eye, especially downtown and at two-way streets.
2. Layouts from the network: a shape's path gives its cells (one per edge), elements at its
   lights and served stops, segments from the parameter groups, plus the index arrays
   into network rows. `Layout` gains per-cell lengths (today `cell_ft` is constant).
3. `NetworkParameters` and the gather into per-layout `constrained()` dicts.
   Test: a network of one shape gives exactly today's likelihood; two shapes on a shared
   edge get the same edge rows.
4. Starting values pooled per edge (`observed_segment_speeds` over every shape's trips).
5. `scripts/fit_network.py`: fit chosen routes (first: the Washtenaw routes) on one GPU,
   `--max-gpu-gb`, chunked, random held-out split by trip; save network + parameters +
   split. First experiment: Washtenaw network against E014's route 4 fit on the same
   held-out trips.
6. Summaries and maps per edge and node (`summary.py`, `plot_model_runs.py`).
7. Later: detour RT shapes as network paths (new edges where they leave the static
   streets), so detoured trips stop being dropped.

## Open questions (for the user)

- **Parameter tying** (above): confirm parameter groups between stops and lights (with a
  maximum length) over a 25 ft grid, rather than per-edge parameters.
- Which routes count as "Washtenaw" for the first fit: every route with a shape on
  Washtenaw Ave, or only those running a long stretch of it (4, 104)?

## Evaluation (when built)

- A one-shape network must reproduce today's per-shape fit (sanity check).
- Per-shape fits (today's) against the pooled fit, on the same held-out trips per shape:
  especially shapes with few trips, and stretches shared by many routes.
- Do pooled segments' parameters agree across routes (fit per route first, compare)?
