# P002: Segments shared between routes

- **Status:** idea (written 2026-10-28, after E014; the user's suggestion)
- **Not started.** It changes what the model's parameters are: settle the open questions
  below with the user before building anything.

## Why

- Every fit so far is one shape on its own: its segments, stops and lights have their own
  parameters, learned only from that shape's trips. But many streets carry several routes
  (Washtenaw, downtown Ann Arbor around Blake Transit Center, State St), so the same stretch
  of road is learned separately, from a fraction of the buses that drive it.
- **E014:** 2.3× the trips on one shape gave the same model and the same forecasts. More
  trips per *shape* doesn't help; more trips per *stretch of road* in each period (time of
  day, P001) might, because it's the rush-hour traffic per stretch that the model lacks.
- Shapes with few trips (most routes have 20–35 per shape per weekday, and short-turn
  shapes far fewer) could borrow strength from the routes they share streets with.
- It also lets a model generalise to a detour or a new pattern made of streets it
  already knows.

## Sketch

Parameters live on a **network of street segments** (directed: each direction of a street
is its own), not on a shape. A shape becomes a path through the network: the sequence of
network segments it drives, plus its own stops and timepoints. A trip's likelihood is the
same chain as today, with each cell's parameters looked up from the network segment it's
on. Fitting pools all routes' trips.

## Open questions (for the user)

- **Building the network:** from the GTFS shapes themselves (split where shapes join or
  part, matching overlapping stretches within a tolerance), or from OpenStreetMap ways
  (which we already query for signals)? Shapes are simpler; OSM gives real intersections.
- **What's shared:** movement and queue entry per network segment, surely. Stops: a stop
  served by several routes is one place, but dwell depends on the route's riders. Lights:
  shared (they're the same signal). Holds: per route and timepoint (schedules differ).
- **Fully shared or partially:** one parameter per segment, or a shared base with
  per-route offsets shrunk to 0 (like P001's option 2)? Routes differ (express or local,
  bus size, which lane they use).
- **Segment boundaries:** today they're at stops and lights on one shape. On a network,
  where do segments break: every element of every route, or at junctions only?
- **Order of work with P001:** time of day per segment first on route 4, then pooling;
  or pooling first (more trips per segment per period makes P001's estimates steadier)?
- **Scale:** all routes' trips in one fit are thousands per week: minibatch Adam over
  shapes, then a few L-BFGS steps (as in the notes in tasks/real-data-fits.md). The
  forward model batches trips sharing a layout; trips of different shapes would need
  batching over different paths.

## Evaluation (when built)

- Per-shape fits (today's) against the pooled fit, on the same held-out trips per shape,
  split by day; especially shapes with few trips, and stretches shared by many routes.
- Do pooled segments' parameters agree across routes (fit per route first, compare)?
