# AGENTS.md

Guidance for AI coding agents working in this repository. **Keep this file updated** as
the project changes: new modules, conventions, and anything learned about the feeds.

## Project overview

`aaata-gtfs` collects TheRide's (AAATA, Ann Arbor) public, keyless **GTFS-realtime**
feeds (vehicle positions, trip updates with trip modifications and shapes, alerts), the
static GTFS feed, and BusTime's `getroutebyid` (as a cross-reference) into **one SQLite
database plus a raw blob store**, never storing a duplicate when nothing changed. It also
has linear referencing on GTFS shapes, a folium route map, operational scripts, and (Phase
2, in progress) trip reconstruction and a statistical model of bus positions. It replaces the sibling project `../AAATA-Bus-API` (`aaata_bus`), which polls BusTime's
website proxy; the two run in parallel for a while (`scripts/compare_with_old.py`).

[SPEC.md](SPEC.md) is the full design. Phase 1 is the collector, storage, geometry and
map. Phase 2 (trip reconstruction, observed arrivals, prediction accuracy, models) is
outlined at the end of SPEC.md; trip reconstruction, observed stop crossings and the first
version of the bus position model
([tasks/bus-position-model.md](tasks/bus-position-model.md)) exist, and a particle
(PGAS-SAEM, JAX) version is being prototyped ([tasks/particle-model.md](tasks/particle-model.md);
notebook plan P003). **Discuss modelling
decisions with the user before implementing them**, and clean data in explicit filtering
stages rather than flags every consumer must check.

**Keep the lab notebook** ([notebook/README.md](notebook/README.md)) for every experiment
anyone runs (not only yours): before running, write the entry (question, hypothesis,
exact commands) and **commit it with the code**, so each run's commit is exactly what it
ran; after, record the results and conclusions, update the notebook's hypotheses and
index, and commit with the logs and fits. See "Experiments" under Workflow.

## Layout

- `src/aaata_gtfs/` — the package (uv build backend, `src` layout, `py.typed`).
  - `config.py` — feed URLs, `USER_AGENT` / `REQUEST_HEADERS`, `DATA_PATH` (from
    `AAATA_GTFS_DATA_PATH`, default `<repo>/data`), `db_path()` / `blob_path()` for a
    given data path, `ensure_data_dir()` (creates it), polling constants, `LOCAL_TZ`
    (America/Detroit), `THERIDE_CREDIT` (required attribution) and `OVERPASS_URL`.
  - `http.py` — `make_client()` (the one shared `httpx.AsyncClient`; takes a
    `transport` for tests), `get()` (sends `REQUEST_HEADERS` per request, raises on 4xx/5xx
    but not 304; `timeout_s` overrides the client's 20 s), `get_bytes()`,
    `backoff_delay(n)` (5, 10, 20 … 120 s).
  - `models.py` — the schema as SQLModel tables (`CollectorRun`, `FeedSnapshot`,
    `VehiclePosition`, `TripUpdate`, `StaticTrip`, …; names match SPEC.md §4.3), `TABLES`,
    and `table(Model)` / `columns(Model)`: typed access to a model's SQLAlchemy table and
    columns, which queries are built on (see Conventions). Some model names clash with
    read-side dataclasses (`static_gtfs.StaticTrip`, `queries.RtShapeVersion`, …), so import
    the module (`from aaata_gtfs import models as m`), not the names, where both are used.
  - `db.py` — `make_engine(path, read_only=False)` with the pragmas (WAL,
    `synchronous=NORMAL`, foreign keys, `busy_timeout`), `connect()` → a SQLModel `Session`,
    `open_db()` (migrated), `write(session)` (one transaction: commit, or roll back on an
    exception), `rows(session, select(...))`, `migrate(engine)`, `current_revision`,
    `head_revision`, and `TABLES` (names).
  - `migrations/` — Alembic: `env.py`, `versions/` (`0001_baseline.py` is the schema as
    shipped before Alembic), and `legacy.py`, the old `PRAGMA user_version` scripts. `migrate`
    brings a pre-Alembic database to the last legacy version, stamps it at `0001` (nothing
    rebuilt) and upgrades to head; a new one runs `0001`, so both have identical schemas.
    **Never edit a shipped revision or legacy script; add a revision.**
  - `filestore.py` — raw blobs under `<data>/blobs/`: `append_rt` / `iter_rt` for hourly
    RT files of appended gzip members (8-byte BE header_ts, 4-byte BE length, payload),
    `put_static`, `put_bustime` (gzipped, named by canonical hash), `read_blob`,
    `write_once` (atomic; never overwrites). Paths in the DB are relative to the data path.
  - `realtime.py` — pure protobuf → frozen dataclasses: `VehicleRecord`,
    `TripUpdateRecord` (+ `StopTimeRecord`s), `TripModificationsRecord`, `RtShapeRecord`,
    `AlertRecord`; `parse_feed`, `header_ts`, `content_sha256` (entities only, header
    timestamp zeroed; used to dedup alerts), `canonical_json`. Optional fields go through
    `_int`/`_float`/`_str`/`_enum` (`HasField`), so absent is `None`; enums are stored by
    name.
  - `static_gtfs.py` — `fetch_static` (conditional GET → `FetchResult | NotModified`),
    `load_static` (idempotent; one transaction; content id = sha256 over sorted
    `(member name, member sha256)` of the `.txt` files, ignoring `__MACOSX/`),
    `touch_static`, and `StaticGtfs`, a cached read side: `trip(trip_id, service_date)`
    (prefers the most recently fetched version whose feed dates cover the date),
    `stop_times`, `trip_span`, `shape_points`, `stops`, `routes`, `route_trips`,
    `route_stop_uses`, `stop_code_to_id`, `runs_on`, `version_for`, `latest_version`.
    Call `reload()` after loading a new version.
  - `service_dates.py` — `service_date_for(static, trip_id, ts)`: the feed sends no
    `start_date`, so a trip instance's service date is the day (yesterday or today, local)
    on which the trip runs and whose scheduled window ±2 h contains `ts`. Also
    `schedule_ts(service_date, seconds)` (local noon − 12 h + s, right across DST).
  - `bustime.py` — `fetch_route_payload`, `canonical_payload` / `payload_hash` (ported
    from the old `route_history.py`), `route_version_id`, and minimal `parse_patterns` →
    `BusTimePattern` (`path_stop_ids()`: the driven path; `regular_stop_ids()`: the
    bypassed regular path on a detoured pattern).
  - `store.py` — `Store`: dedup-aware writers with in-memory last-state caches rebuilt
    from the DB at construction (restart-safe). `store_feed(feed, payload, fetched_at) ->
    SnapshotResult` (raises `MalformedFeed` after archiving), `store_bustime`, `prune`,
    `stats`. Also `start_run` / `finish_run` for `collector_run`. The dedup rule per table
    is in SPEC.md §4.3; each snapshot is one transaction.
  - `collector.py` — `Collector` (owns the connection, `Store`, client) with
    `realtime_cycle`, `alerts_once`, `static_once`, `bustime_once` and their loops, run in
    an `asyncio.TaskGroup` by `run_collector` (SIGTERM/SIGINT → set `stopped_at`, close).
    `next_poll_delay(now, latest_header_ts, unchanged_polls, consecutive_errors)` is the
    pure scheduling function. Static loading runs in a thread on its own connection,
    under the same `asyncio.Lock` that serializes all writes.
  - `polyline.py` — `decode_polyline` (Google algorithm).
  - `geometry.py` — `ShapeGeometry(key, route_id, points, stops, stop_tolerance_ft,
    shape_id=None)`, ported from the old `PatternGeometry`: stops attach to the first
    vertex at or after the previous stop's within tolerance (1 ft static, 6 ft RT), stop
    spurs are cut, then `project` / `project_many` (chunked by 2,000 points) /
    `project_passes` (one projection per pass within a distance) / `point_at` /
    `path_between` / `stop_distances` / `agency_dist_ft`. With a `near_ft` hint, only
    passes within `PASS_OFFSET_SLACK_FT` (60 ft) of the closest compete. `snap_sightings`
    projects one vehicle's time-ordered positions near the previous on-route one on the
    same geometry `key`. `Sighting` and `GeometrySource` are the protocols it needs.
  - `shapes.py` — `GeometryResolver(session, static, data_path)`: `for_trip(trip_id,
    service_date, t)` (the detour's RT shape while a modification selecting the trip is in
    effect, else the static shape; cached per key + stop list), `static_geometry`,
    `rt_geometry`, `modification_for`, `modifications_between`, `rt_shapes_between`, and
    `changes_path` (whether a detour moves a trip off its static shape: more than 1,000 ft of
  either path over 100 ft from the other; reconstruction keeps trips whose detours don't), and
  `pattern_for_trip` (BusTime pid: the detour's `pattern_id`, else the undetoured
    pattern whose stop ids equal the static trip's stop codes). Loads all modification and
    RT shape versions at construction; `refresh()` to reload.
  - `queries.py` — read helpers: `positions`, `data_time_range`, `latest_vehicles_snapshot`,
    `active_positions` / `active_vehicles` (in the snapshot and fix ≤ 120 s old),
    `snapshot_near`, `all_trip_modifications` /
    `trip_modifications_at`, `all_rt_shapes` / `rt_shape_at`, `bustime_route_versions`.
    RT entities are in effect from their first snapshot − 60 s to their last + 60 s.
  - `trips.py` — trip reconstruction in filtering stages (see its docstring): `Sighting`s
    (`load_sightings`) and `TripAssignments` (the trips feed's current trip per vehicle,
    `load_assignments`) → `reconstruct` / `reconstruct_from_db` → `Reconstruction`
    (`Trajectory`s of `TripPing`s with the `removed` pings and reasons, plus counts of
    trajectories `dropped` whole). `stop_crossings` (arrival / passed / departure at each
    stop, from the isotonic fit) and `agency_stop_passed` (when the trip updates stopped
    listing each stop).
  - `osm.py` — traffic signals from OpenStreetMap: `fetch_signals` (one Overpass query),
    `put_signals` / `latest_signals_blob` / `load_signals` (dated blobs under
    `blobs/osm/signals/`), `parse_signals`, and `lights_on_shape` (snapped to every pass
    within 60 ft, merged within 150 ft) → `LightPosition`s. Streets for drawing maps:
    `roads_query` / `fetch_roads` / `put_roads` / `latest_roads_blob` / `load_roads` →
    `Road`s (blobs under `blobs/osm/roads/`; drivable classes and service roads, not
    parking aisles or driveways). Credit `OSM_CREDIT` on displays.
  - `model/` — the bus position model (see its `__init__` docstring and
    tasks/bus-position-model.md): `layout.py` (`Layout`, `build_layout`: cells and
    stop/light elements; `light_zone_of_cell`; `without_elements`: the same segments with
    no stops or lights, as plain `boundaries`; `keep_elements(kinds)`), `chain.py` (`ModelParams`, `default_params`,
    `advance_probs` (mph → advance probabilities), `State`, and `ReferenceChain`: the
    readable state-by-state definition, simulator and dense exact likelihood). Optional
    parts of the chain, each nesting the plain model (`None` in `ModelParams`, a flag on
    `Parameters`): a queued state (stopped in traffic: per-segment entry, shared exit),
    light approach zones (per-light queue entry upstream of the signal), crawling
    (queued buses creep) and probabilistic timepoint holds (`p_hold`). `data.py`
    (`TripObservations`, `make_batch`, `by_layout`, the filtering stage
    `trim_terminal_waits` (terminal layovers), `keep_elements` / `segments_only` (the
    layout with only some kinds of element, and the trips' timepoints to match), and
    `observed_segment_speeds` /
    `starting_params` for starting values), `forward.py`
    (torch `Parameters` and `parameters_for(layout, params)`, `ForwardModel.log_likelihood` batched over trips sharing a
    layout, and `ForwardModel.forecast`: position distributions h steps after every ping),
    `fit.py` (`fit_adam`, `fit_lbfgs` (`chunk`: accumulate the gradient over that many trips at a time), `mean_log_likelihood`, `observed_information`),
    `summary.py` (numpy only: `load_fit` / `saved_params` / `parse_fit_log` read back
    `fit_shape.py --out` files and logs; `segment_summary` / `element_summary` turn
    parameters into per-segment speeds and expected crossing times (queue included, holds
    not) and per-element delays; `observed_segments` measures the same crossing times
    from trips), `runs.py` (`FitData`: rebuilds a saved fit's layout, trips and split from
    the database, as `fit_shape.py` did; `fit_paths` / `run_name` for fits named by file,
    folder or notebook experiment id),
    `simulate.py` (`synthetic_layout`, `random_params`, `simulate_trips` (which keep the
    noise-free `true_dist_ft`), `study_setup` (a study seed's route and truth),
    `recovery_errors` in physical units, and `forecast_targets` / `score_forecasts`
    (`forecast_errors` per forecast, `ForecastErrors.summarise` over any subset);
    `forecast_targets(include_arrived=True)` also scores buses that have reached the end,
    since scoring only those still on the trip selects on the outcome; `ping_targets`
    does the same for real trips, against the later ping nearest each horizon;
    `combine_scores` merges chunks).
    `network.py` (P002: the street network shared by routes, built from the GTFS
    shapes: `static_shapes` (a version's shapes with their usual stop lists and trip
    counts), `build_network(shapes, signals, NetworkSettings(node_ft, match_ft,
    match_angle_deg))` → `Network` (directed: `Node`s ~25 ft apart per direction of
    travel, some a stop or a light; `Edge`s with the routes and shapes driving them;
    one `ShapePath` per shape with each node's distance along and offset from it),
    `runs()` (edges chained for drawing), `stats()`, `shared_fraction`). A shape reuses
    a node within `match_ft` heading within `match_angle_deg`; between matches at most
    `REUSE_GAP_FT` apart it follows the network, else it lays its own nodes (as it
    goes, once past `REUSE_GAP_FT`, so a shape that drives a stretch twice reuses its
    own); edges are added as a path grows. Node distances along a shape are projected
    within `PROJECT_WINDOW_FT` of the walk's estimate, preferring segments heading the
    node's way (shapes that pass a spot twice). `duplicate_stops`: stops on several
    nodes heading the same way (one node per approach direction is expected).
    `parameter_groups` (edges chained between stop, light and junction nodes, cut at
    `--group-ft`) and `network_layouts` → `NetworkRows` + per-shape `NetworkLayout`s: each
    shape keeps its own 25 ft cells along its geometry (so the chain is unchanged), with
    elements at its path's stop and light nodes, boundaries where its group changes, and
    each segment / light / stop's row. `network_params.py` (torch): `NetworkParameters`
    (rows per group, light node, (stop node, route); σ, outliers, queue exit global),
    `LayoutView` (a shape's rows gathered; a `forward.ParameterSource`, so `ForwardModel`
    runs on it), `set_from_layouts` (start from per-shape starting values),
    `fit_network_adam` (`shapes_per_batch`: minibatches of a few shapes, for many shapes; backward
    per shape) / `fit_network_lbfgs`, both batching each shape's trips by `cost_batches` (at most
    `max_cost` cells × seconds: ~80 bytes of GPU memory each), `network_log_likelihood`. `evaluate.py`:
    the scoring and summaries `fit_shape.py` and `fit_network.py` share (`code_version`,
    `model_scores`, `constant_speed_scores`, `summarise`, `print_forecast_table`).
    `forward` and `fit` need torch (the `model` extra); the rest only numpy. **`forward.py` must agree with
    `ReferenceChain`**: change both together; `test_model.py` checks they match.
  - `model/network_params.py` validation: with `fit_network.py --val-dates`, training trips
    on those service dates are held apart (the test split is untouched) and `Validator`
    scores a fixed sample of them for log-likelihood and forecast error, plus the
    log-likelihood of a fixed training sample (`train_check/log_lik`). Forecast CRPS at
    `--val-horizon` drives stopping (`PlateauTracker`): Adam halves its rate on a plateau and
    hands over to L-BFGS after `--lr-halvings`; L-BFGS stops at the next plateau; both end on
    the best parameters (`best.pt`); `--adam-iters` / `--max-iter` are budgets. L-BFGS runs one
    iteration per `step`, with a cache so the next step doesn't re-evaluate its closing point.
    `--init` warm-starts; don't warm-start from a fit trained on the validation days.
  - `model/trip_cache.py` — `fit_network.py` caches its prepared trips in
    `<data>/cache/trips/`, keyed by the database file's hash, the settings that decide them and
    the source of the modules in `SOURCES` (add a module there if prepared trips start to
    depend on it). `--no-trip-cache` rebuilds. Deleting the folder is always safe.
  - `model/particle/` — the particle model, a prototype (tasks/particle-model.md;
    `__init__` docstring): continuous positions, log-normal steps, a queued mode,
    per-cycle red times, a red waited for `Q` ft short of the light (log-normal per
    light, clipped at the previous element), log-normal dwells and a hold probability
    `p_hold_j` at every stop, fitted by PGAS-SAEM. **JAX filters, numpy for everything
    else; no torch.** Importing the package turns on `jax_enable_x64`. `layout.py`
    (`ParticleLayout`: elements at exact distances, none dropped; optional plain
    `boundaries` where the speed law changes between elements, which split element
    segments into **speed segments**: the per-segment parameters are per speed segment
    (`n_segments`), while `k`, `prev_pos`, Q clipping and "red served" stay per element
    segment (`n_element_segments`); `to_dict` / `from_dict`), `params.py`
    (`ParticleParams` + physical units, `uninformed_params` / `uninformed_sized`, `random_params`),
    `simulate.py` (the exact numpy simulator, the model's definition: `simulate_path` →
    `SimPath` with every latent choice; state codes `MOVE/QUEUE/AT/DONE` and episode
    kinds; `observe`, with E028's optional observation parts: **held fixes**, a ping
    repeating the previous one exactly with `held_still` / `held_moved` by whether the bus
    moved since, and **Student-t errors**, `obs_nu`; both off at 0), `data.py` (`ParticleTrip`: a scheduled departure at **every** stop plus
    timepoint flags; `TripBatch`; `real_trips` prepares a shape's trips as `fit_shape.py`
    does, keeping each trip's grid `TripObservations`, with the main line's
    `trim_terminal_waits` (`trim_terminals` for one trip); `split_trips` is
    `fit_shape.py` / `fit_network.py`'s split), `tables.py` (`ModelTables`: per-element
    arrays and the wait / dwell tables, numpy with `scipy.special`), `smc.py` (generic
    `run_filter`: bootstrap filter, or conditional filter with ancestor sampling and
    path traceback, over the `SmcModel` protocol, one `lax.scan`; `FilterBatch.repeat` marks
    held fixes, `log_obs(s, y, repeat)` and `after_ping` let the observation model depend on
    the previous ping, `log_lik_fresh` is the likelihood over pings that aren't repeats
    (comparable across observation models); `FilterBatch` with each
    step's pinging trips; `ShardedBatch` splits trips over devices; `keep_particles` for
    replays; `CrossingCapExceeded`), `model.py` (`ParticleModel.build(layout, params)`:
    the protocol for this model, per particle under `vmap`; waits integrated out as
    departure hazards, where a bus stops for a red as a lazy stopping hazard over the
    light's approach ("red served" is `x < x_{k-1}` with `k - 1` a light), element
    crossings as `crossing_cap` masked passes with the rare stages compacted, semi-Markov
    ancestor weights), `stats.py` (numpy `path_statistics` with Gibbs draws of what a
    path leaves open, `m_step`, `Prior` pseudo-counts, `queue_wait_correlation`),
    `saem.py` (`saem` over a `Family`, doubling the step cap on `CrossingCapExceeded`, `FitOptions` (shards, GPU settings),
    `ParticleFamily`, `start_values` for multi-start real fits, `observed_speed_start`), `forecast.py`
    (`propagate`; `forecast` at per-origin steps ahead, for the main line's
    `ping_targets`; `forecast_horizons`; `score_samples`; `trip_scores`: per-trip sums for paired comparisons), `discrete.py` (the grid
    model's chain under the protocol, dense, and its complete-data M-step: for exact
    checks), `study.py` (the grid study's route for a seed, particle truths,
    `recovery_errors`), `network.py` (P002 sharing, E025: `particle_network_layouts(net)`
    → `NetworkRows` + per-shape `SharedLayout`s (elements at the path's stop / light nodes,
    boundaries where its parameter group changes, `segment_row` / `light_row` /
    `stop_row`); shared parameters are a `ParticleParams` indexed by those rows (`gather`
    gives a shape its own, `scatter` adds a shape's statistics into the rows,
    `shared_from_shapes`); `NetworkFamily` + `network_saem`: one conditional filter per
    shape per iteration, statistics summed before the M-step, pseudo-counts per shared
    row; one shape with identity rows is `saem` exactly). **`model.py` (hazards, ancestor weights) must agree with
    `simulate.py`**: `test_particle.py` checks the simulator against the spec, the step
    against the simulator in distribution, departure probabilities and the red
    stopping hazard against Monte Carlo, `log_ancestor` against Monte Carlo one-step
    transitions of `step`, the filters against exact answers on the grid chain, PGAS by
    Geweke's joint test and calibration, and SAEM recovery; the ancestor tests run
    deliberately broken models too (power checks). `test_particle_network.py` checks
    boundaries (step and ancestor weights; they fail if the model ignores them) and the
    sharing (disjoint rows = per-shape M-steps, one-shape network = `saem`, summed
    statistics of two simulated shapes recover the shared truth).
    **Optional parts (E027–E030; each off by default and nesting the plain model draw for
    draw; any combination works):** acceleration from standstill (E029;
    `ParticleParams.accel_log_factor`, K global log speed factors for the first K steps after a
    dwell, hold, red or queue; a moving bus in that zone carries the step it started moving in
    as `entry`, else -1; weakly identified from 30 s pings, so real fits start at
    `params.accel_start_factors`' constant acceleration); early-aware stops (E029;
    `p_stop_early` …; `ParticleFamily(..., early_dwell=True)`); time-of-day offsets (E030;
    `tod_offset`, by each second's clock time; a trip's time code `data.tod_code` is
    `TripBatch.tod` and the trip data's last column); a free / slow regime per speed-segment
    visit (E030; `regime_p`, `regime_shift`, `State.regime`; ancestor terms in
    `ParticleModel._regime_terms`); empirical-Bayes shrinkage of the step laws (E030;
    `stats.SpeedPrior`, parts off only); persistent speed (E027; `speed_trip_tau`: a per-trip
    log speed factor `u`; `speed_ar_rho` / `speed_ar_tau`: an AR(1) deviation `z`, moved first
    every second; in the conditional filter `u` is fixed per trip (`condition_initial`) and
    redrawn by `Family.gibbs` (`stats.draw_trip_speed`), `z` sampled by the filter and redrawn
    by FFBS (`stats.draw_ar_speed`); `stats.ar1_mle`); and E028's observation parts (held
    fixes: `State.still`, `RefAux.next_x`; Student-t errors `obs_nu`). A step is log-normal
    around `seg_mu + accel[a] + tod[h] + c·regime_shift + u + z_t`; `stats.step_lengths` gives
    every step's parts, the step law's cells are `[segment, 1 + acceleration index, tod bin,
    regime]` (`SuffStats.step_cell_n` / `_sum`, totals in `seg_*` net of `u + z`) and
    `stats.step_law_mstep` solves the normal equations of all the parts' means together
    (they share steps), alternating with the spreads to a stationary point
    (`step_law_objective`; tested). `State`'s optional fields (`regime`, `still`, `u`, `z`) are
    None unless their part is on. `model.MODEL_META` lists `ParticleModel`'s static fields
    (`STATIC_FIELDS` is an alias; broken test subclasses register with
    `@pytree(*MODEL_META)`). `saem` and `network_saem` double the step cap on
    `CrossingCapExceeded`. Each part has its own test file (`test_particle_obs.py`,
    `_stops`, `_speedlaw`, `_speed`), and `test_particle_combined.py` checks E031's
    combination (acceleration, offsets, t errors, trip factor) to the same standard, power
    checks included. `layout.merge_close_lights` / `with_merged_lights` (and
    `particle_network_layouts(merge_lights_ft=)`) optionally fold a light into the light just
    before it (E031's segment 44; off by default).
  - `ride_planner.py` — planning loops of scheduled rides for collecting ground-truth
    phone GPS (README "Planning a ride to collect ground truth"; the search and scoring are
    in its docstring). `trip_runs` / `load_timetable` → `Timetable` (each date's trips from
    the static version in effect, absolute epoch times, so past-24:00 trips just work; the
    day before and after are loaded too; `neighbours` within `max_walk_ft`, `hubs` where one
    can change route, `goal_walk`); `resolve_stop` (id / code / name fragment, `id:` /
    `code:`, `AmbiguousStop` with candidates, a `route` tie-break); `plan_rides(tt, Origin,
    target, PlanOptions, end_by=None, ridden=())` → `SearchResult` (beam search over legs
    joined to precomputed 1–2 leg ways home, `latest_departures` / `earliest_arrival`
    connection scans, exact `_evaluate` costs, diagnosis when nothing fits). Replanning:
    `Origin` on a bus (`trip_index`, `stop_index`) or at a stop, `end_by` with
    `early_s` / `late_s` (late weighted more; the earliest returns when impossible),
    `current_trip`, `delay_trip`, `apply_live` + `fetch_trip_updates` (one GTFS-RT fetch),
    `saved_plan_json` / `load_saved_plan` / `ridden_legs`. Formatting: `format_plan`,
    `plan_json`, `detour_notes`, `RECORDING_REMINDER`.
  - `datasync.py` — copying the data between machines through an rclone remote (cloud
    drive folder): `push` (consistent snapshot via SQLite's backup API, gzipped, plus a
    `Manifest` and the blobs) and `pull` (replaces the local DB, deleting its stale
    `-wal`/`-shm`). Both refuse to replace newer data (newest `feed_snapshot.fetched_at`)
    with older unless `force`. `Remote` is the interface (`Rclone`; tests use a folder);
    `read_env_file` / `environment` read the gitignored `.env`, where the remote is
    configured as `RCLONE_CONFIG_<NAME>_<KEY>` variables plus `AAATA_GTFS_REMOTE`.
  - `visualization/` — `data.py`: `BusPath` (route None = not in service),
    `trace_bus_paths` (split on route change or gap), `latest_positions`
    (`LatestPosition` with `age_s`). `route_paths.py`: `route_drawings` (static shapes of
    the version in effect at the window end, RT detour shapes in effect during it,
    `detour-regular` when every trip of a static shape running in the window is
    detoured; stops once each) and `plot_route_paths` (port of the old map: same colors,
    CSS classes `route-shape`, `bus-ping`, `ping-raw`, `ping-snapped`, `bus-latest`,
    `detour-path`, `detour-regular`, `_OverlayToggle` template, TheRide credit in the
    attribution). `model_runs.py`: `plot_model_runs` (one layer per fitted run: segments
    colored by mean speed with waits, stops and lights sized by delay, hover for numbers;
    "observed" layers from the trips; a panel with each run's scores and a figure).
    `network_map.py`: `plot_network` (the P002 network: edges colored by number of
    routes, each direction offset to its right; junctions, stops, lights, optional grid
    nodes, a problems layer, each route's GTFS shapes, OSM streets under it all; a stats
    panel; zooms to 22).
    `serve.py`: localhost server for `--serve`.
  - `vizapp/` — the particle model visualiser (FastAPI; needs the `viz` extra, which has jax):
    `app.create_app`, one router per feature in `routers/` (listed in `ROUTERS`),
    `schemas` (pydantic), `limits` (every cap), `state` (caches, ≤ 2 computations at once),
    `registry` (models from `--models-dir` / `--model`; a `network` run gives one model
    per shape, built by `adapter.network_model` from its saved layout), `binpack` (JSON header + raw arrays
    for bulky responses). **`adapter.py` is the only module that imports the particle model**;
    when the model changes, change it there (display modes, start states, the replay from
    `smc.run_filter(keep_particles=True)`).
  - `__init__.py` — re-exports the public API; **keep `__all__` current**.
- `scripts/` — `collect.py`, `plot_route_paths.py`, `collector_status.py`,
  `compare_with_old.py`, `check_geometry.py`, `check_trips.py` (reconstruction summary and
  agency cross-check), `fetch_osm_signals.py` and `fetch_osm_roads.py` (run rarely, by hand; each writes a blob),
  `fit_network.py` (P002: fits `--routes` together with
  parameters shared through the network; same recipe flags, data preparation and split as
  `fit_shape.py`, so held-out trips match per shape; `--routes all`, `--group-ft`, `--adam-shapes`,
  `--max-cell-seconds` (bounds GPU memory on long routes; 1.5e8 ≈ 12 GB);
  saves `after_adam.pt` and `network_fit.npz`),
  `plot_network.py` (builds the P002 network for
  `--routes` and maps it; `--node-ft`, `--match-ft`, `--match-angle-deg`, `--grid-nodes`,
  `--serve`), `fit_shape.py` (fits the model to one shape's training trips and scores held-out
  log-likelihood and forecasts against later pings; `--device cuda:N`, `--trim-terminals`,
  `--queue`, `--soft-holds`, `--lbfgs-chunk` (for over ~100 training trips on one GPU), `--max-gpu-gb` (cap our memory on a shared GPU), `--light-queue-ft`, `--crawl`, `--init` to warm-start from a
  saved fit; `--elements {all,stops,lights,none}` / `--segments-only` / `--no-holds` to drop
  parts (the segments stay the same), `--fit-seed` to refit the same split with other Adam
  minibatches; it prints
  and saves its command, git commit and data range; results in tasks/real-data-fits.md
  and the notebook), `plot_model_runs.py` (map and speed / time profiles of fitted runs,
  given as fits, folders or notebook experiment ids like `E009`; compares runs with each
  other and with the pings), `score_fits.py` (rescores saved fits' held-out forecasts,
  broken down by origin position, timepoint ahead, and target at the end or not), `simulation_study.py` (parameter
  recovery on simulated trips), `fisher_information.py` (standard errors for a study run)
  and `prediction_study.py` (forecast error against horizon; `--score-arrived` to
  compare with the baseline fairly), all needing the `model`
  extra, and `run_simulation_study.sh` (the whole study, in parallel;
  tasks/simulation-study.md); `particle_study.py recovery|real|network` (the particle model:
  recovery, mixing, held-out likelihood and forecasts on simulated trips; `real` fits one
  shape with the trips, split (`--holdout`, `--seed`, `--val-dates`) and scoring of
  `fit_shape.py`, so its test scores compare with the notebook's grid fits, and
  `--starts K` chosen on the validation days (E028's observation parts: `--held-fixes`,
  `--obs-nu`, `--sigma-prior-ft` / `--sigma-prior-weight`; `--test-trips N`; `--start-sigmas` sets their initial σ; every
  start scored on training, validation and test, saved in `start<i>.npz` with θ traces and
  per-trip test scores; only validation chooses); `real`'s starting values `--init`,
  `--init-sigma-ft`, `--init-queue long`, `--init-speeds observed|perturbed`; `--fixed-sigma-ft`
  holds σ there instead of fitting it (E026: SAEM otherwise drives σ to ~1 ft, E024/E025);
  the model's optional parts (shared by `real` and `network`): `--accel-steps K` /
  `--accel-start-ftps2` / `--early-dwell` (E029), `--regimes`, `--tod-offsets`,
  `--shrink-steps eb` (E030; the last two not for `network`), `--speed-trip-tau T` /
  `--speed-ar-tau T --speed-ar-rho R` (E027), `--obs-nu`, `--held-fixes` (E028),
  `--merge-lights-ft X` (fold close lights); `--seed-starts K` (starts that differ only in the
  sampler seed), `--select-by {loglik,crps}` (choose starts by validation log-likelihood or
  mean validation CRPS over `--select-horizons`; both are computed and reported, with what
  each would pick), `--val-ll-particles`; `--test-trips N` scores the first N test trips, and
  `real`'s forecasts are also scored by origin (`at_stop`, `light_queue`, `moving`);
  `network --score-only --init FIT` rescores a saved shared fit, and each network shape saves
  per-trip test scores (`shapes/<id>/test_scores.npz`) for paired comparisons;
  `network` fits `--routes`' shapes with parameters shared through the network as
  `fit_network.py` (same per-shape trips, trimming and split, so test trips match E019's
  per shape), scores each shape as `real` does, and saves the shared `params.npz` plus
  `shapes/<id>/params.npz` + `layout.json` (the visualiser loads these per shape); all
  print and save their command, commit and data range; `--shards D` uses D host CPU devices, `--device gpu` one GPU) and
  `run_particle_study.sh` (its launcher: `sim` / `real` phases in CPU lanes, a GPU only
  with `DEVICE=gpu GPU=<id>`), `particle_bench.py` (`iteration` / `table`: seconds per
  SAEM iteration by size and devices),
  `viz_app.py` (the visualiser; README "Visualiser"; binds 127.0.0.1),
  `plan_ride.py [plan] | replan` (ride_planner; README "Planning a ride to collect ground
  truth"; `plan` writes `<data>/ride_plan.json` for `replan`, `replan --live` fetches the
  trips feed once; `--map` folium HTML, `--kml` for Google My Maps / phones); run with
  `uv run scripts/<name>.py`, and `sync_data.py push|pull` (datasync; README "Moving
  data between machines"). All take `--data-path`. Everything except `collect.py`,
  `fetch_osm_signals.py` (which only writes the blob) and `sync_data.py pull` (which
  replaces the DB) opens the DB read-only.
- `tests/` — offline pytest suite over real captures in `tests/fixtures/` (see SPEC.md
  §10) and synthetic positions along fixture shapes (`test_trips.py`); `conftest.py` has the shared fixtures (`session`, `static_session`, `store`,
  `loaded_store`, `with_header` to make a "next refresh" of a fixture, and `sql()` to check
  stored rows with raw SQL). `test_db.py` covers migrations, including from a legacy database. `test_live.py` is marked `live`
  and skipped by default (`uv run pytest -m live`).
- `tasks/` — design notes for planned work, referenced from SPEC.md.
  `bus-position-model.md` is the agreed Phase 2 model design, with the implementation
  choices made so far; keep it current as decisions change.
  `simulation-study.md` is how to run the parameter-recovery and forecast study on a
  big machine (it ran a 16 GB laptop out of memory), its full results and what's next
  (P(red) / P(stop) are identified but weakly; forecasts are as good as the truth's).
  `continuous-position-model.md` is the planned V1 of a continuous-position version of
  the model (log-normal speeds, a queued mode, computed on a fine numerical grid), with
  its open questions; settle those with the user before implementing it.
  `particle-model.md` is the particle (PGAS-SAEM) alternative being prototyped: its
  current state and decisions at the top, then the model, the JAX implementation and
  benchmarks, and the earlier (torch-era) results as history.
- `notebook/` — the lab notebook: `README.md` (current hypotheses, plans, and one row per
  experiment), `plans/P<NNN>-<name>.md` (planned work waiting on data or a decision) and `experiments/E<NNN>-<name>/` (`README.md` with question, hypothesis,
  commit, data, commands, results, conclusions; `runs/` with the logs and `--out` fits).
- `web/` — the visualiser's frontend (TypeScript, React 18, Vite 5, MapLibre, zustand; Node ≥ 18.19).
  Views register in `src/views/index.ts` (`ViewDef`), layers in each view's `layers.ts`; one
  shared store (`src/store/store.ts`) holds the time cursor. `npm run build` → `web/dist`
  (gitignored, served by `scripts/viz_app.py`); commit `package-lock.json`.
- `data/` — collected data (gitignored).
- `Dockerfile`, `docker-compose.yml`, `docker-entrypoint.sh`, `.dockerignore` — the
  containerized collector, running as the host user.

## Workflow

### Experiments

Every experiment (a model fit, a study, a diagnostic run whose result we'll rely on)
goes in the lab notebook, following [notebook/README.md](notebook/README.md):

1. Write `notebook/experiments/E<NNN>-<name>/README.md` (the next number) with the
   question, the hypothesis *before* seeing results, and the exact commands, and add a
   *planned* row to the index. Commit it together with the code it needs.
2. Run from that clean commit (`fit_shape.py` logs the commit, `-dirty` if not), with
   logs and `--out` files in the entry's `runs/` folder and the data range recorded.
3. Fill in results and conclusions, update the index and "Current hypotheses", and
   commit with `runs/`. Abandoned or failed runs are recorded too.

### Checks

Dependencies are managed with **uv** (Python ≥ 3.13). `uv sync --extra model` installs
everything: the dev group (pytest, pyrefly) and torch, jax, scipy and matplotlib for the
model (without torch the grid model's tests are skipped, without jax the particle model's). The model is an optional extra so the collector's Docker image
(`uv sync --frozen`, no extras) stays small; on Linux aarch64 (the Pi) torch comes from
PyTorch's CPU-only index, because PyPI's aarch64 wheels pull in CUDA.

`jax` (CPU) and `scipy` are in the `model` extra (the particle model needs them, not torch);
the `viz` extra (fastapi, uvicorn, jax, scipy) serves the visualiser. Run the tests with
`JAX_PLATFORMS=cpu` (`tests/conftest.py` defaults to it, and then hides the GPUs with
`CUDA_VISIBLE_DEVICES=""`). After frontend changes, run
`cd web && npx tsc --noEmit && npm run build`.

**GPUs (shared machine):** the `gpu` extra (`jax[cuda13]`, x86-64 Linux only; reuses
torch's CUDA 13 wheels) is **not** installed by default. With it installed, importing jax
preallocates memory on **every visible GPU**, other users' included. Only install it for
a GPU run (`uv sync --extra model --extra gpu --inexact`), check the GPU is free first,
set `CUDA_VISIBLE_DEVICES=<one gpu>`, `XLA_PYTHON_CLIENT_PREALLOCATE=false` and the plain
masked step (`FitOptions.for_device("gpu")`, which `particle_study.py --device gpu` uses),
and remove it again afterwards (`uv sync --extra model --extra viz`). The GPU pays off from
~1.5 × 10⁴ lanes (trips × particles); below that use CPU host devices
(tasks/particle-model.md, "Benchmarks").

After making changes, always run both and fix anything you introduced:

```bash
uv run pyrefly check   # type checking (config in pyrefly.toml; checks unannotated defs too)
uv run pytest          # offline tests
```

To change the schema: edit `models.py`, then generate a revision against a database at
head and read what it generated (SQLite needs batch mode for most changes; `env.py` turns it on):

```bash
uv run alembic revision --autogenerate -m "describe the change"   # uses AAATA_GTFS_DATA_PATH
uv run alembic check                                              # nothing left to generate
```

The collector applies new revisions at startup (`db.open_db`); `test_db.py` checks that a
migrated database matches the models.

Add or update tests when changing behavior. Tests build modified feed messages by editing
parsed `FeedMessage`s and re-serialising (`tests/conftest.py`), and fake the network with
`httpx.MockTransport` (see `tests/test_collector.py`); use `asyncio.run` inside a test
rather than pytest-asyncio.

**Starting a fit:** `scripts/fit_network.py` logs to Weights & Biases (project
`aaata-gtfs`) and prints `wandb run: <url>` near the top of its log. Whenever you start a
training run, **tell the user that link** as soon as it appears; don't just say it started.
Run every long fit in a **window of the `AAATA` tmux session**, named after the experiment
(`tmux new-window -t AAATA: -n E019 '...'`; create the session if it isn't there), so it
outlives this agent's session: a detached background process died when the session
restarted (E019).

## Conventions

- Type annotations everywhere; frozen dataclasses for records. The database goes through
  **SQLModel** (SQLAlchemy ORM) and **Alembic**; no raw SQL outside `migrations/legacy.py`
  and tests. No pandas. Stdlib `csv`, `zipfile`, `json`, `hashlib`, `zoneinfo`, `argparse`.
- **Queries:** SQLModel's `select` and `Session.exec` are only typed for up to four
  columns, and its class attributes are typed as values, not columns. So build reads with
  SQLAlchemy's `select` over `m.columns(Model)` and run them with `db.rows(session, ...)`;
  insert with `session.add` (+ `flush()` for the id) or a Core `insert(m.table(Model))` on
  `session.connection()` when you need `rowcount` or `on_conflict_do_nothing`; update with
  `session.exec(update(...))`. Wrap writes in `with db.write(session):`.
- Read-side lookups return frozen dataclasses (`PositionRow`, `StaticTrip`, …), not model
  instances: loading 150k positions as ORM objects is several times slower on the Pi.
- protobuf has stubs (`gtfs_realtime_pb2.pyi`); read optional fields through the small
  typed helpers in `realtime.py` instead of sprinkling ignores. pyrefly warns that
  `google.protobuf.*` has no stubs (`types-protobuf` isn't a dependency); that's expected.
- `xyzservices` providers are dynamic: use `providers.query_name("Esri.WorldGrayCanvas")`.
- **Times:** store UTC epoch seconds (INTEGER for feed times, REAL for our clock), never
  naive datetimes. Service dates are `YYYYMMDD` text. Display in `LOCAL_TZ`.
- **No duplicates:** every writer goes through `Store`, and anything cached in memory must
  be rebuildable from the DB in `Store.load_caches` (a restart must insert nothing).
- All HTTP goes through `http.get` / `get_bytes` on the shared client, so the `User-Agent`
  is always sent.
- Scripts that write call `ensure_data_dir()`; readers use `db.connect(..., read_only=True)`
  (a `Session`).

## Gotchas

- **JAX on CPU:** XLA doesn't spread the filter's step over threads; use host devices
  (`XLA_FLAGS=--xla_force_host_platform_device_count=D`, set before importing jax) and a
  `ShardedBatch` (`FitOptions.shards`, `--shards`). Use `rbg` keys (threefry costs ~2× as
  much). Each filter program compiles in ~3–5 s per batch shape; θ is a leaf, so SAEM
  iterations don't recompile. On the host, use numpy / `scipy.special`, not
  `jax.scipy` on numpy arrays: eager JAX compiles again for every new array shape
  (the statistics' shapes change every iteration; that made SAEM 5× slower).
- In the JAX filter, a lane whose step needs more crossing passes than `n_cross` raises
  `CrossingCapExceeded`; raise `max_step_ft` / `n_cross` for layouts with tightly packed
  elements, never ignore it. On real route 4 the fitted log-normal step laws get wide
  (log sd ~0.95 on some segments), so the default 300 ft overflowed within 20 SAEM
  iterations and 3,000 ft within 70 from a low-σ start (σ heading to ~1 ft); E024 uses
  `--max-step-ft 10000` (25 passes, ~2.2× the time per iteration). `particle_study.py`
  prints the widest segment's 1e-6 step quantile as it fits, and a fit that overflows saves
  its θ traces (`crashed_<i>.npz`).
- CARTO basemap tiles watermark without a key; the visualiser uses Esri World Gray Canvas
  (credit shown).

- **Be polite:** identify with the User-Agent on every request, no tight loops; keep the
  2–5 s courtesy wait between per-route `getroutebyid` calls.
- **Feed cadence:** vehicles and trips regenerate together every 27–33 s with the same
  `header.timestamp`, available 1–5 s after it. No `ETag`/`Last-Modified` (conditional
  requests return 200), so change is detected by header timestamp. The realtime loop polls
  at `H + 33 s`, then every 4 s until new, then every 15 s after 8 misses.
- **Alerts** carry the same regenerating header but rarely change, so they're deduped on
  content: `alerts_content_sha256` hashes the sorted per-alert canonical hashes.
  **TheRide shuffles each alert's translation order (en/es/pt) between fetches**, so
  `alert_records` sorts `translation`, `informed_entity` and `active_period` before
  hashing; hashing the serialized message would store a "new" version of every alert on
  every poll. `feed_snapshot.sha256` holds that content hash for alerts and the raw body
  hash for vehicles/trips.
- `FeedEntity.id` in vehicles/trips is `"1"`, `"2"`, … per message: **not a key**. Key on
  vehicle id + fix time, trip id + service date, modification/shape ids. For alerts the
  entity id is the title, which is stable.
- `VehiclePosition.timestamp` is the GPS fix time (3–34 s old at generation for live buses);
  a bus that stops reporting repeats its stale fix until it drops out. A stopped bus sends
  new fix times at the same position — real data, keep it.
- **Trip ids at trip boundaries can be stale:** a bus that just started trip B may still
  report trip A in its vehicle position while the trips feed shows it on B.
- Trip updates list upcoming trips too (no `vehicle`), drop passed stops (so the lowest
  `stop_sequence` shows progress), and send no `start_date` or `delay`. The first stop has
  only `departure`.
- **Detours** are `trip_modifications`: the id's trailing digits are the BusTime pattern id
  (`trip_modifications_501393` → `501393`); `selected_trips` give the trips and the RT
  `shape_id`; shapes are encoded polylines (1e-5°, ~3.6 ft) without stop spurs.
- **Detours are re-issued with date lists.** A long-running modification lists its service
  dates (route 4's from Sep 14); when the list runs out, the feed shows the route undetoured
  until a renewal appears (route 4: none on 10-26, renewed 00:32 on 10-27). Many only close
  stops, sometimes jogging a block around one (stop selectors with start = end, an RT shape
  matching the static one); `GeometryResolver.changes_path` tells those apart.
- **Upstream outages** return HTTP 200 with the text `ERROR: no connectivity to BusTime
  server!` instead of protobuf, for minutes at a time; they're archived as malformed and
  skipped, leaving gaps in the data.
- **Unannounced detours exist.** In the fixtures, bus 555 (route 22, trip 1511010, shape
  `shp-22-01`) is ~1,630 ft off its static shape but 14 ft from BusTime's Nixon detour
  path (pattern `501321`, in `getroutebyid_22.json`), which GTFS-RT carries no
  modification for. Expect a few in-service positions far off their shape.
- **Stop ids:** GTFS `stop_id` ≠ BusTime stop id. BusTime's `stpid` is GTFS `stop_code`
  (GTFS `551` = code `348` = BusTime `348`). GTFS-RT uses GTFS `stop_id`s.
- **Shapes:** every stop lies on a shape vertex; many are drawn as out-and-back spurs to
  the curb (15–121 ft). The agency's `shape_dist_traveled` (metres) doesn't count spurs;
  with them cut our lengths are within ~0.5% (`shp-22-04`: 1,247 → 1,191 vertices,
  43,219 → 41,635 ft; agency 41,450 ft).
- **Pattern ↔ shape matching** (`pattern_for_trip`) uses exact stop-code sequences against
  undetoured patterns only; while BusTime shows a detour, the regular shape has no exact
  match (its stops equal the detoured pattern's *bypassed* path). Matching is only for the
  parallel-run comparison.
- **Static GTFS** is replaced at each service change and can be published early, so look
  trips up by service date (`StaticGtfs.trip(trip_id, service_date)`), never "latest".
  The zip has a `__MACOSX/` directory; ignore it. Schedule times can exceed 24:00:00.
- `getroutebyid`: collections are wrapped (`{"pas": {"pa": [...]}}`), a single element is a
  bare object, empty collections/missing scalars are `[]`, and **pattern order varies
  between fetches** (hence `canonical_payload`). A detoured pattern lists the full detour
  path (`dtr: false`) then the full bypassed path (`dtr: true`); never join them. Unknown
  route ids return a nameless stub, not an error. It lists only the patterns currently
  in use, so a route can gain or lose one between hourly checks (route 46 added short-turn
  pattern 7659 one evening): those are real new versions, not hashing noise.
- Endpoints that don't work (don't retry): `ServiceData` methods off its whitelist return
  an empty 200; `rt.theride.org/bustime/api/v3/*` needs a key;
  `aaatarealtimebus.azurewebsites.us` is 403.
- Positions are already snapped to the street. Occasionally one jumps a few hundred feet
  backwards for one report and recovers (an AVL quirk).
- Where a shape runs both ways along a street, pings after the turnaround can snap to the
  outbound pass; the `near_ft` hint in `snap_sightings` mitigates this.
- Predictions run on into a bus's next trip: filter by trip id.
- **Primary keys and nullability:** the original schema declares single-column primary
  keys without `NOT NULL`, which SQLite reports as nullable; the models say NOT NULL
  (SQLAlchemy needs it to flush several new rows at once). `env.py` drops that difference
  from autogenerate rather than rebuilding the tables.
- SQLAlchemy wraps `sqlite3` errors: catch `sqlalchemy.exc.SQLAlchemyError` (or
  `OperationalError`), not `sqlite3.Error`.
- **Per-stop predictions aren't in the DB** (dropped in legacy migration 2): the agency moves
  every stop's time on every refresh, so they were ~60% of the database. Read them from
  the raw trips archive (`filestore.iter_rt`) when evaluating the agency's predictions.
  `trip_update` versions on trip-level fields only, ignoring `update_ts` (restamped every
  refresh; a version keeps its first). `n_stop_time_updates` alone still changes often (the
  agency's look-ahead window).
- Route-level data only changes between checks (hourly BusTime, 6-hourly static), so
  changes are timed to within that interval.
- **Docker:** the compose service runs as `${UID:-1000}:${GID:-1000}` (bash's `UID` is
  read-only and unexported; set both in `.env`), so `./data` stays owned by the host user.
  Create `./data` before the first `up`, or Docker creates it as root. The entrypoint runs
  the venv's python directly (not `uv run`, which needs a writable cache).
- **`.env`** holds both compose's `UID`/`GID` and the rclone remote's settings (including
  its OAuth token): append to it, never overwrite it. Compose only interpolates from it,
  and `.dockerignore` excludes it, so the token never reaches the image or container.
- **Copying the DB:** never copy `aaata_gtfs.sqlite3` with `cp`/`rsync` while the
  collector runs (recent writes are in the `-wal`); use `datasync.snapshot_db`.
- **Trip boundaries:** the trips feed often moves a bus to its next trip while it's still
  approaching the terminus of the last one (and drops the finished trip), while the vehicle
  feed keeps the old trip id for a few fixes after departure. `trips._label` only moves a
  position to the trips feed's trip once the bus has been at that trip's start, and never
  moves the arrival at the end of the reported trip.
- **Deadheading under a trip id:** buses sometimes report a trip while driving its route
  backwards to the start, or run part of it, turn back and run it again. The first is cut
  (`before_restart`); the second is ambiguous and dropped (`restart`). The agency's trip
  updates treat the first run as the trip.
- The trips feed stops listing a trip's **first stop** before the bus leaves it; other stops
  drop out a median ~15 s after our interpolated departure (the ~30 s feed cadence).
- **OSM signals:** a signalised intersection is ~3 nodes (per approach or carriageway, plus
  crossings), hence the merge in `lights_on_shape`. The Overpass main instance can 502 or
  take over 20 s; retry once, politely, with the longer timeout.
- **Ride planning:** route 22's downtown end (SB Fifth Av + Washington (3), where its trips
  start, and the Blake Transit Center "Temp BTC endpt" arrival stop 95 ft away) connects
  to little within a short wait at the *same* stop, so loops need walking transfers
  (`--max-walk-ft`, default 500) and may end across the street from the start. A myopic
  beam search found no loops at all; joining partial plans to precomputed ways home
  (`_suffixes`) fixed it. Routes 63 and 65 run on weekdays only (63 at peaks), and no stop
  is served by all of 22, 63 and 65 (Moore + Traver has 22 and 63, with 65 at Broadway +
  Maiden Ln, 184 ft away). Many trips continue as the next trip of their block at the
  terminal ("stay on"), which the planner allows with no minimum wait.
- **Hosted pages (claude.ai artifacts) load no outside images or stylesheets** (CSP), so
  folium's basemap tiles and CDN stylesheets don't load there: inline Leaflet's CSS, and
  rely on the OSM streets layer (`fetch_osm_roads.py`) as the basemap. Bundling Esri or
  OSM tiles isn't allowed by their terms. A blocked `leaflet.js.map` request in the
  console is only the browser's source map, and harmless.
- Displays of the data must credit: "Transit scheduling, geographic, and real-time data
  provided by permission of AAATA/TheRide" (`THERIDE_CREDIT`).
- **Fitting real trips** (tasks/real-data-fits.md): trajectories include terminal layovers
  (minutes at the start, often past the scheduled departure, and short of the shape's end),
  which the model can only explain as long queues: fit with `--trim-terminals`. Drivers
  often don't hold at timepoints when early (P(hold) 0.07–1 per stop), so a forced hold
  loses the bus: use `--soft-holds`. Buses wait 100–300 ft *before* an OSM signal node,
  not at it. The likelihood has several local optima (how waits split between queues
  and elements): warm-start a bigger model from a smaller one's fit (`--init`), and
  don't trust one small held-out set (8 trips) to rank models.
- **GPU:** `fit_shape.py --device cuda:N` runs float64 on an H100 ~4.5× faster than 8 CPU
  threads at 80 trips (8.7 vs 39 s per evaluation of route 4), with a ~4.5 s floor from
  the per-second time loop; autograd memory is ~0.6 GB per trip, so ~100 trips fit on
  80 GB. Check `nvidia-smi` first: the GPUs are shared.
- **Particle model (PGAS-SAEM):** a probability that reaches 0 or 1 is absorbing for EM
  (no sampled path has the other outcome), so keep the pseudo-counts (`stats.Prior`,
  weight 1). Tests of ancestor sampling must look at path *dynamics* (largest one-second
  advance, wait lengths): per-second marginals barely notice a wrong ancestor weight.
  Even Geweke's test can't see a wrong factor that only matters when several particles
  are within one step of the reference (dropping `1 / S(x)` of the red stopping hazard):
  test `log_ancestor` directly against Monte Carlo transitions of `step`
  (`test_ancestor_weights_match_step`), and check every such test fails on a broken model.
  **TheRide's AVL repeats a standing bus's fix exactly** (12% of consecutive pings on route
  4; almost none differ by a few feet): iid normal errors read each repeat as two draws that
  agree to the last digit, a strong pull of σ towards 0 (E024's collapse); `--held-fixes`
  models them (E028). With repeats, likelihoods mix masses and densities: compare models on
  `log_lik_fresh`.
  Keep forecast samples in float64: a bus waiting at an element sits exactly on it, and
  so do many particles. Where buses wait for reds (see "Fitting real trips" above) is the
  particle model's per-light queue position `Q`; its several local optima (the same
  lesson) are why real fits run `--starts` chosen on validation days. Real trips get the
  main line's `trim_terminal_waits` (by default; `--keep-layovers` not to).
  **σ free collapses on full-size fits** (E031: routes 4 and 104, 150 trips per shape, 400
  iterations): σ → 1 ft by iteration ~200 in every seed even with Student-t errors and the
  E029 / E030 parts; E028's non-collapsing σ-free fits were small and short. The collapsed fits
  win on likelihood and lose on CRPS. The visualiser doubles the step cap like the scripts
  (their step tails are huge). Ping density along a shape measures time spent there (pings are
  ~31 s apart): a stretch with few pings (the US-23 interchange on Washtenaw, E031) gets a fast
  step law from the data, not from the model.
  Single SAEM chains differ a lot: two sampler seeds of the same 100-iteration real fit differed
  by 0.27 per observation in held-out likelihood and ~30 ft of CRPS (E030), so compare variants
  over several chains. Empirical-Bayes hyperparameters estimated inside SAEM from imputed
  statistics inherit the start's homogeneity (E030: the step-law prior went to ν0 → ∞).
  **Persistent speed (E027):** real 30-s speeds vary far more than iid one-second steps
  allow, which is what widened the step laws in E024–E026. The AR(1) deviation's EM moves
  slowly (per-second complete-data information, per-ping observed): start ρ near 0.99.
  Geweke's test of `u`'s Gibbs step needs a summary pairing `u` with the path's own speed
  (`u` times the mean residual log step), and of `z` its innovations' size; a test of a
  continuous state's ancestor weights bins the reference in that state too. On real trips SAEM
  doesn't reach the AR(1)'s likelihood maximum (sampler too slow at ρ ≈ 0.998; E027): check a
  persistent-state fit by profiling the bootstrap likelihood around it. Bootstrap held-out
  likelihoods at N 1,000 are ~0.1 per observation low on real `shp-4-55` trips: compare at
  N ≥ 4,000 (`notebook/experiments/E027-persistent-speed/diag_ll.py`).
