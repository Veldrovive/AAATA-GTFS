# aaata-gtfs

A polite, always-on collector for TheRide's (AAATA, Ann Arbor) public **GTFS-realtime**
feeds, plus static GTFS and BusTime's `getroutebyid` as a cross-reference, stored in
**SQLite plus a raw file store**, with tools to map and check the data.

Compared with polling the website's BusTime proxy (the sibling `../AAATA-Bus-API`
project), GTFS-realtime gives every bus's **GPS fix time to the second** (plus speed and
bearing), the whole fleet in one ~2.3 KB request, per-stop predictions to the second, and
detours as `trip_modifications` with their own shapes. The collector stores nothing twice
when nothing changed between calls.

The full design is in [SPEC.md](SPEC.md); guidance for coding agents is in
[AGENTS.md](AGENTS.md).

> Transit scheduling, geographic, and real-time data provided by permission of AAATA/TheRide

## Running the collector

### Docker (recommended for always-on)

```bash
mkdir -p data                                       # so Docker doesn't create it owned by root
printf 'UID=%s\nGID=%s\n' "$(id -u)" "$(id -g)" >> .env  # only needed if you aren't 1000:1000
docker compose up -d --build
docker compose logs -f collector
```

The container runs as your user (`user: "${UID:-1000}:${GID:-1000}"`, read from the
gitignored `.env`; bash's `UID` is read-only and not exported, so it can't be set inline),
so everything in `./data` stays yours.
`docker compose stop` sends SIGTERM; the collector records its stop time and closes the DB.
Other scripts run in the same image by name, e.g.
`docker compose run --rm collector collector_status.py`.

### Locally

```bash
uv sync
uv run scripts/collect.py                         # data goes to ./data
uv run scripts/collect.py --data-path /tmp/x      # or anywhere else
```

Options: `--no-raw-archive` (don't keep raw realtime payloads), `--alerts-interval-s 300`,
`--static-interval-h 6`, `--bustime-interval-min 60`, `--no-bustime`, `--log-level INFO`.
The data directory can also be set with `AAATA_GTFS_DATA_PATH`.

What it polls:

| Feed | When |
|---|---|
| vehicles + trips (`rt.theride.org/gtfsrt/…`) | once per feed refresh (~30 s): the next poll is timed from the feed's header timestamp, about 2 requests per 30 s |
| alerts | every 5 min, stored only when the content changed |
| static GTFS zip | at startup and every 6 h, conditional GET |
| BusTime `getroutebyid` | after the first static load and hourly, every route, 2–5 s apart |

Every request carries `User-Agent: aaata-gtfs (research data collector; contact: …)`.

### Is it working?

```bash
uv run scripts/collector_status.py [--data-path PATH]
```

prints the latest snapshot per feed and its age, the current run, rows per table (total
and per day for a week), gaps between vehicles snapshots over 90 s in the last day, version
counts, active detours, and disk use.

## Making the map

```bash
uv run scripts/plot_route_paths.py                        # last 2 h of data
uv run scripts/plot_route_paths.py --routes 4 22 --start 2026-10-25T16:00 --end 2026-10-25T18:00
uv run scripts/plot_route_paths.py --serve                # then open the printed URL
```

It writes `data/route_paths.html` (or `--output`): one layer per route with its shapes
(detour shapes dashed) and stops, each bus's pings joined in fix-time order, a toggle to
show the pings snapped onto their trip's shape, and the latest position of each active bus
as a fleet-number pill. Times are local (America/Detroit) when no offset is given.
Other options: `--max-gap-minutes 15`, `--no-points`, `--no-latest`, `--no-route-shapes`,
`--no-stops`, `--pings raw|snapped`, `--max-offset-ft 150`.

`--serve [PORT]` serves the map on `127.0.0.1:8000` after writing it. On a remote machine,
forward the port (VS Code does this automatically, or `ssh -L 8000:localhost:8000 host`)
and open the printed URL.

## Other scripts

- `scripts/check_geometry.py`: how far in-service positions are from their trip's shape
  (p50/p90/p99 per route), and our stop distances along each shape in use (stop spurs cut)
  against the agency's `shape_dist_traveled`.
- `scripts/compare_with_old.py`: the parallel-run comparison with the old project's
  `route_prediction_data.jsonl` (fix-time matching, coverage, BusTime pattern ↔ GTFS shape
  mapping, trip ids, predictions). Reads the old file without changing it.

## Planning a ride to collect ground truth

`scripts/plan_ride.py` plans a loop of bus rides that starts and ends at one stop, for
recording your phone's GPS on board (ground truth for the trip reconstruction and the
model), and replans the way back mid-loop when buses run off schedule.

```bash
# Monday 9:00, about 3 h, from Moore + Traver (stop code 1672; routes 22 and 63, 65 across the street)
uv run scripts/plan_ride.py -d 2026-11-16 -t 09:00 -s 1672 -l 3h
uv run scripts/plan_ride.py -d 2026-11-16 -t 13:00 -s "pontiac taylor" -l 4h -p 4,104 --map ride.html
```

`--kml ride.kml` also writes the plans as KML (each leg along its route, a marker with the time at
every boarding and alighting stop, walks between stops; plan 1 shown, the others hidden). To see it in
Google Maps on a phone: open [Google My Maps](https://mymaps.google.com) → Create a new map → Import →
choose the file; the map then appears in the Google Maps app under **Saved → Maps**. Any KML viewer
(Google Earth, Organic Maps, OsmAnd) opens it directly.

- `-s/--stop` takes a GTFS stop_id, the stop code on the sign (BusTime's stop id), or a
  name fragment (`"nixon plymouth"`). If several stops match it lists them with ids, codes
  and routes; pick one with `id:N` or `code:N`.
- `-l/--duration` (`3h`, `150m`, `2h30m`) is first departure to the return, ±15%
  (`--tolerance`). The first bus leaves within `--max-initial-wait` (30 min) of `-t`.
- Transfers wait `--transfer-min` to `--transfer-max` minutes (2–12, aiming for
  `--transfer-target` 5); rides are at least `--min-ride` (10) minutes, except the ride
  home. `-w/--max-walk-ft` (500) allows changing to a stop across the intersection, and
  ending within that distance of the start (Blake Transit Center's arrival stop is 95 ft
  from the 22's departure stop); `-w 0` keeps to the same stop. Staying on a bus that
  continues as its block's next trip is allowed with no minimum wait ("check with the
  driver").
- By default no stretch between two stops is ridden twice before the ride home
  (`--allow-repeat` to allow it), and road ridden again in either direction costs extra.
  `-p/--prefer-routes 4,104` favours routes (`--prefer-weight`, default 0.5 min per
  minute ridden; 2 to insist); `--routes` restricts to some. `-k/--alternatives` (3).
- Output: each leg's route, headsign and trip, board and alight stop (name and code) and
  scheduled times (local, to the minute), ride time and miles, then the wait (and any
  walk); totals; detours the stored RT feed lists for those trips that day; and what to
  record. `--json` prints it as JSON, `--map FILE` draws the legs (folium, TheRide
  credited). If no loop fits, it says why (no service, service ends, transfer window)
  and which lengths do work.

`plan` saves its plans to `data/ride_plan.json` (`--save PATH`, `--no-save`). On the
ride, `replan` reads it for the stop to return to, the planned end time, and the road
already ridden:

```bash
uv run scripts/plan_ride.py replan -a "nixon plymouth"          # waiting at a stop, now
uv run scripts/plan_ride.py replan -r 65 -a 1350 --live         # on a route 65 bus; next stop code 1350
uv run scripts/plan_ride.py replan -a 2276 -n 10:20 --by 12:05 --to 1672   # without a saved plan
```

- `-a/--at` is where you are (or, with `-r/--on-route R`, the bus's current or next stop;
  `--trip-id` / `--headsign` pick the trip if needed, otherwise the trip of that route due
  there nearest now, the plan's first). On a bus running late, the rest of its trip is
  shifted by the lateness you see; `--live` instead applies one fetch of TheRide's
  real-time trip updates (predicted times; the schedule if the fetch fails).
- It aims to be back between `--early` (20) minutes before and `--late` (10) after the
  target (`--by`, default the saved plan's end) while still riding as much as possible;
  waiting counts against a plan. If that's impossible it says so, gives the earliest
  possible return and plans the earliest returns. `-c/--choice N` if you followed
  alternative N.

Plans are against the timetable: buses run late, detours move stops, and a planned
2-minute transfer can be missed. Note the bus's fleet number at each boarding (to match
the feed's vehicle) and keep the phone logging at 1 Hz throughout.

## Trips and the bus position model (Phase 2, in progress)

- `scripts/check_trips.py`: rebuilds clean trip trajectories (distance along the shape
  against GPS fix time) and reports what each filtering stage dropped, and how our
  interpolated stop departures compare with the agency's trip updates.
- `scripts/fetch_osm_signals.py`: fetches traffic signals from OpenStreetMap (one Overpass
  query) into `data/blobs/osm/signals/`. Run it rarely, by hand.
- `scripts/fit_shape.py`: fits the bus position model (tasks/bus-position-model.md) to one
  shape's trajectories by maximum likelihood. Needs `uv sync --extra model` (PyTorch).
- `scripts/simulation_study.py`: simulates trips from known parameters, fits them, and
  reports how well each parameter is recovered. See tasks/simulation-study.md for the full
  study (best run on a fast machine).

Signal data © OpenStreetMap contributors (ODbL).

### Looking at fitted runs

Each experiment in the lab notebook ([notebook/README.md](notebook/README.md)) keeps its
fits (`fit_shape.py --out` files, `.npz`) and logs in
`notebook/experiments/E<NNN>-<name>/runs/`. `scripts/plot_model_runs.py` maps what those
fits learned, so runs can be compared with each other and with the pings:

```bash
uv sync --extra model                                       # once: matplotlib for the profiles
uv run scripts/plot_model_runs.py E009 --serve              # every fit in E009, then open the URL
uv run scripts/plot_model_runs.py E009 E010 --shape-id shp-4-55 --serve   # compare experiments on one shape
uv run scripts/plot_model_runs.py E010 --match queue        # only runs whose name contains "queue"
uv run scripts/plot_model_runs.py notebook/experiments/E009-route-4-best-recipe/runs/shp-4-55-best.npz
```

Runs can be given as experiment ids (`E009` = every fit in `E009-*/runs`), folders or
single `.npz` files. It writes `data/model_runs.html` (or `--output`): one layer per run,
with segments colored by mean speed (waits included) and stops and lights sized by their
mean delay (hover for the numbers), plus an "observed" layer per route measured the same
way from the trips; a panel lists each run's scores from its log and plots speed and
cumulative time along the route, every run against the observed. `--start-values` shows
each run's starting values instead of its fit. As with the route map, `--serve [PORT]`
serves it on `127.0.0.1:8000`; forward the port on a remote machine.

The observed layer and each run's trips are rebuilt from the local database, so on
another machine pull the data first (`sync_data.py pull`, below).

To rescore saved fits' held-out forecasts, broken down by where along the route they
start, which timepoint is ahead, and whether the target is at the end:

```bash
uv run scripts/score_fits.py E009 --device cuda:0 --out scores.json   # --horizons 60,300,600,900
```

## Where the data lives

Everything is under `data/` (gitignored; override with `--data-path` or
`AAATA_GTFS_DATA_PATH`):

```
data/
  aaata_gtfs.sqlite3                               # all parsed data (WAL mode)
  blobs/
    rt/<feed>/<YYYY>/<MM>/<DD>/<HH>.pbs.gz         # raw realtime payloads, one gzip member each
    static/<content_id>.zip                        # every static GTFS version
    bustime/getroutebyid/<route_id>/<sha12>.json.gz
    osm/signals/<YYYYMMDDTHHMMSSZ>.json.gz         # OSM traffic signals (Overpass responses)
  route_paths.html                                 # the map, when made
```

The database is the source of truth; the blobs let everything be re-parsed if a parser
bug turns up. Expect roughly 35 MB/day of blobs and 40 MB/day in the DB (about half
positions, half trip updates).

The schema is SQLModel tables (`src/aaata_gtfs/models.py`) migrated with Alembic; the
collector brings the database up to date when it starts, including one from before
Alembic, which is kept as it is. To change the schema, see AGENTS.md (Workflow).

Storage in brief (details in SPEC.md §4):

- **Times** are UTC epoch seconds (feed times INTEGER, our clock REAL); service dates are
  `YYYYMMDD`; static schedule times are seconds after the service day's local noon − 12 h.
- `feed_snapshot`: one row per *new* feed message (new header timestamp); repeats aren't stored.
- `vehicle_position`: one row per `(vehicle_id, fix_ts)` — the GPS fix time, so a stale fix
  repeated across refreshes is stored once. `vehicle_seen` records contiguous presence in the feed.
- `trip_update`: a trip instance `(trip_id, service_date)` gets a row only when a
  trip-level field changed. Per-stop predictions aren't stored in the database (the agency
  re-estimates every stop on every refresh); the raw trips archive (`blobs/rt/trips/`) keeps
  them for evaluating the agency's predictions.
- `trip_modifications_version`, `rt_shape_version`, `alert_version`,
  `bustime_route_version`, `static_version`: content-versioned, with the first and last
  snapshot (or check) each version was seen in.
- `static_*` tables: every static GTFS version, so trips are looked up by service date.

Scripts open the DB read-only, so they can run while the collector writes.

## Moving data between machines

`scripts/sync_data.py` copies the data through a cloud drive folder with
[rclone](https://rclone.org), for machines that can't reach each other (the Pi and a
campus computer):

```bash
uv run scripts/sync_data.py push               # on the collector's machine
uv run scripts/sync_data.py pull --skip-rt     # where you analyse
```

`push` uploads a consistent snapshot of the database (taken with SQLite's backup API, so
the collector keeps running; gzipped, about a fifth of the size), a `manifest.json`, and
any new blobs. `pull` downloads them and replaces the local database. Each refuses to
replace newer data with older (pulling on the Pi, or pushing from a copy) unless
`--force`. Options: `--db-only`, `--skip-rt` (leave out `blobs/rt`, the raw realtime
archives: most of the blobs, and only needed to evaluate the agency's predictions),
`--remote`, `--data-path`, `--verbose` (each file copied, and the rclone commands). Each
step is logged with how long it took, and transfers log rclone's progress every 15 s.
Don't pull while something has the database open.

**Setup.** Install rclone on both machines: on the Pi `sudo apt install rclone` (or
rclone.org's install script); without root, download the zip from
rclone.org/downloads and put the `rclone` binary on your `PATH`. Then, on any machine
with a browser and rclone, make a Google Drive remote and print its settings:

```bash
rclone config        # n (new), name: aaata, storage: drive, scope: drive.file, auto config: y
rclone config show aaata
```

`drive.file` lets rclone see only the files it creates. Put the printed settings in the
gitignored `.env` at the repo root on **both** machines, as `RCLONE_CONFIG_<NAME>_<KEY>`
(rclone reads remotes from the environment, so no rclone config file is needed), plus the
folder to use:

```bash
AAATA_GTFS_REMOTE=aaata:aaata-gtfs
RCLONE_CONFIG_AAATA_TYPE=drive
RCLONE_CONFIG_AAATA_SCOPE=drive.file
RCLONE_CONFIG_AAATA_TOKEN='{"access_token":"…","token_type":"Bearer","refresh_token":"…","expiry":"…"}'
```

Single-quote the token (it's JSON). Other drives work the same way: copy every line of
`rclone config show` (OneDrive also needs `drive_id` and `drive_type`). The token is a
login to that drive; keep `.env` out of git (it is gitignored) and out of shared folders.
Variables already set in the environment override `.env`, which can also set
`AAATA_GTFS_DATA_PATH`. University Google accounts sometimes block rclone's app; a
personal Google account or OneDrive avoids that.

To push from the Pi every six hours (cron; `crontab -e`):

```
0 */6 * * * cd $HOME/projects/AAATA-GTFS && $HOME/.local/bin/uv run scripts/sync_data.py push >> data/sync.log 2>&1
```

## Visualiser

An interactive web app for the particle bus position model (`src/aaata_gtfs/vizapp/`, a
FastAPI backend; `web/`, a TypeScript + React + Vite frontend). It does three things:

- **simulate from anywhere:** pick a start on the route, a starting mode, a schedule, N
  and a horizon, then play back the buses as particles, a heatmap or both;
- **heatmaps:** the position density along the route on the map, and as a space-time
  diagram;
- **trip replay with filtering:** run the bootstrap filter over a simulated or real
  trip (real trips are trimmed of terminal layovers, as the fits are), then step through
  the pings (prior against posterior, ESS, log-likelihood increments). You can also show
  forecast fans from a ping and smoothed paths (sweeps of the conditional filter).

The computations are the particle model's own JAX code (`vizapp/adapter.py`), on the CPU.
Each new particle count or trip length (in steps of 5 minutes) compiles once, which takes
a few seconds; requests of the same size reuse it.

Install the extra (fastapi, uvicorn and jax; not torch) and build the frontend once
(Node ≥ 18.19):

```bash
uv sync --extra viz          # or with --extra model as well, to fit too
cd web && npm ci && npm run build && cd ..
```

Run it with the models to offer. `--models-dir` scans run directories written by
`scripts/particle_study.py` (a `params.npz` and a `summary.json`). `--model NAME=PATH[,KEY=VALUE...]`
adds one run directory or `params.npz`; the keys are `shape=` (a real shape id),
`seed=`, `length_mi=` and `sigma_ft=`.

```bash
JAX_PLATFORMS=cpu uv run scripts/viz_app.py --data-path data --models-dir path/to/particle_study \
    --model shp-4-55=path/to/runs/real_shp-4-55
```

A **network fit** (`scripts/particle_study.py network`, several shapes sharing parameters
through the street network) is offered shape by shape: point `--models-dir` at the
folder holding the run (or `--model NAME=<run dir>`), and the model list shows one entry
per shape, named `<run> · route <r> · <shape id>`, each with the layout it was fitted on
and its own parameters. For example, experiment E025 (routes 4 and 104):

```bash
JAX_PLATFORMS=cpu uv run scripts/viz_app.py --data-path data \
    --models-dir notebook/experiments/E025-particle-network-washtenaw/runs
```

It serves on `http://127.0.0.1:8050` (`--host` / `--port` to change that). The database is
opened read-only. From another machine, forward the port over SSH and open
`http://localhost:8050`:

```bash
ssh -N -L 8050:localhost:8050 user@server
```

For frontend development, run the backend as above and `cd web && npm run dev`. Vite
serves on port 5173 and proxies `/api` to port 8050 (`VIZ_BACKEND` overrides that).

**Adding a view or layer:**

- **A panel:** write a module that exports a `ViewDef` (`web/src/views/registry.ts`: id,
  title, size, `applies(model, feature)`, a React component), and add it to `VIEWS` in
  `web/src/views/index.ts`.
- **Something drawn inside the space-time diagram, the strip or the map:** add a layer
  object to that view's `layers.ts`.
- **Data you need everywhere:** the shared store (`web/src/store/store.ts`) holds the
  selected model, trip, results, the time cursor `t` and display toggles.
- **A new backend computation:** add a router in `src/aaata_gtfs/vizapp/routers/` (listed
  in `ROUTERS`). Only `vizapp/adapter.py` may import the particle model. Bulky arrays go
  out in the `binpack` format.

## Development

```bash
uv sync --extra model      # torch (grid model) and jax (particle model), for the models and their tests
uv run pyrefly check
JAX_PLATFORMS=cpu uv run pytest   # offline, against real captures in tests/fixtures/
uv run pytest -m live      # also hits the real feeds
```
