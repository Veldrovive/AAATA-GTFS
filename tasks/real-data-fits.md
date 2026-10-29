# First fits to real data (2026-10-26/27)

The first fits of the bus position model ([bus-position-model.md](bus-position-model.md))
to collected trips, on branch `real-data-fit`, run overnight without the user. The
model changes made here (a queued state, light approach zones, crawling, probabilistic
holds) and the terminal filtering stage were **experiments chosen without discussion**;
review them before building on them. Everything nests the original model (each part is
optional and off by default), so nothing earlier changed behaviour.

These runs are recorded run by run, with their logs and fits, as E001–E009 in the lab
notebook ([notebook/README.md](../notebook/README.md)); later experiments are only there.

## Data and setup

- One collection run: 2026-10-25 19:16 to 2026-10-26 23:13 (about 28 h: a Sunday
  evening and a Monday). Trip reconstruction keeps 1,746 trajectories on 78 shapes.
- Shapes fitted: route 4 (`shp-4-55`, 82 trips, 1,816 cells, 34 stops, 38 lights;
  `shp-4-06`, 80 trips), and `shp-25-52`, `shp-30-05`, `shp-28-10`, `shp-6-51`
  (32–38 trips each).
- `scripts/fit_shape.py`: a random 25% of trips held out (`--seed`), segment speeds
  started from the pings (`model.data.starting_params`), full-batch L-BFGS (100–300
  iterations; most fits stop at the cap still improving slowly). Scores on the held-out
  trips: log-likelihood per observation, and position forecasts from every ping against
  the observed later ping nearest each horizon (`simulate.ping_targets`; a trip that
  reached the end is scored there), compared with a constant-speed baseline (last ping +
  the median training-trip speed). Observed pings include outliers, so every method's
  error includes them.
- Hardware: the shared 8 × H100 machine. One evaluation of route 4 with 80 trips is
  8.7 s on a GPU against 39 s on 8 CPU threads; ~0.6 GB of GPU memory per trip.

## What the data showed

1. **The original model can't follow buses at the starting speeds.** About 10% of
   30 s ping intervals are faster than 33 mph and 10% slower than 3 mph: buses alternate
   between free flow and standing. The model's per-second advances are independent
   within a segment, so over 30 s its spread is narrow, and starting from the mean
   observed speed (~15 mph) it loses the bus and explains pings as outliers. The fit
   recovers by moving segment speeds to free flow (median 34 mph) and the waits onto
   lights and stops, but then needs σ = 145–210 ft of "observation noise" (positions
   are snapped to the street; real noise is ~10 ft), its 80% intervals cover only
   55–70%, and successive residuals correlate at 0.63. 41 of route 4's 73 segments end
   up advancing exactly 2 or 3 cells every second (34.1 or 51.1 mph, no variance).
2. **Speed has little memory between pings.** After removing the mean speed by position,
   successive 30 s speed residuals correlate at 0.12 (0.03–0.05 at lags 2–5), and the
   per-trip mean residual has an SD of 1.9 ft/s against 11.4 ft/s per interval. The
   variance is within intervals (stopped or moving), not a persistent per-trip speed.
3. **Buses wait 100–300 ft before a signal's OSM node, not at it.** Of stationary
   pings near a light, 300 are 100–300 ft upstream and 27 within 50 ft. Only 8% of all
   stationary pings are within 50 ft of any element (a random position: 16%). Dwells at
   stops are where the model puts them (a peak 0–25 ft past the stop).
4. **Terminal layovers are in the trajectories.** On `shp-30-05` and `shp-25-52`,
   41–47% of trajectory time is stationary: buses wait 5–6 min (median) at the start,
   often past the scheduled departure (so the timepoint hold has released), and 6–12 min
   at the last stop or a bay 20–260 ft short of the shape's end, drifting > 25 ft.
5. **Drivers often don't hold at timepoints.** At `shp-25-52`'s stop 739, most buses
   wait until ~30 s before the scheduled departure (as the model's hold says), but 5 of
   26 leave 90–370 s early. A forced hold makes their later pings impossible.
6. **The likelihood has several local optima**, mainly in how waits are split between
   queues and elements. A model that contains another (4 cells/s vs 3; light approach
   zones vs none) ended *worse* on training likelihood from the default start; started
   from the smaller model's fit (`--init`), it ends better.

## Changes tried

All optional, each tested against `ReferenceChain` (torch to 1e-9) in `test_model.py`:

- **Queued state** (`--queue`): stopped in traffic, entered with probability a per step
  (per segment), left with r per step (shared): geometric queue times anywhere on a
  segment. a = 0 is the original model.
- **Light approach zones** (`--light-queue-ft`): the cells within that distance upstream
  of a light have that light's own queue entry, and a shared exit.
- **Crawling** (`--crawl`): a queued bus that stays creeps forward by a shared
  advance distribution.
- **Probabilistic holds** (`--soft-holds`): an early bus holds at a timepoint with
  probability `p_hold` (per stop), else leaves.
- **`model.data.trim_terminal_waits`** (`--trim-terminals`), a filtering stage: drop the
  stationary pings before departure (keeping the last) and after the bus comes to rest
  at the end, and everything after the first ping within 250 ft of the shape's end.
- Starting speeds from the pings (`--start-min-mph 8`: only intervals at ≥ 8 mph, i.e.
  moving freely, since waits are modelled separately), and `--max-advance`, `--cell-ft`.

## Results

Held-out log-likelihood per observation (higher is better). "Trimmed" rows use
`--trim-terminals`, which changes the held-out pings, so compare within a block only.

| shape | original | + queue | + queue, soft holds | notes |
|---|---|---|---|---|
| `shp-4-55` | −7.598 | −6.853 | | σ 204 → 9.7 ft; coverage 0.62–0.72 → 0.76–0.80 |
| `shp-4-06` | −7.377 | −6.670 | | |
| `shp-25-52` | −7.283 | −6.251 | | |
| `shp-28-10` | −6.946 | −6.643 | | |
| `shp-30-05` | −7.207 | −6.305 | | |
| `shp-4-55` trimmed | −7.621 | | **−6.868** | |
| `shp-4-06` trimmed | −7.511 | | **−6.938** | |
| `shp-25-52` trimmed, seeds 0–3 | −7.753, −7.502, −7.019, −7.488 | −7.507 (seed 0) | **−6.963, −7.257, −6.978, −7.060** | P(hold \| early) 0.34 at the mid-route timepoint |
| `shp-30-05` trimmed, seeds 0–3 | −7.439, −7.518, −7.257, −9.512 | −7.492 (seed 0) | **−7.168, −6.993, −7.094, −7.081** | |

Queue with soft holds beats the original on all 10 trimmed splits. Light approach
zones (warm-started) gain a little on `shp-4-55` (−6.826 vs −6.853, untrimmed);
crawling fits to "almost never creeps" and changes nothing (`shp-25-52`: −6.971 vs
−6.963); 4 cells/s instead of 3 didn't help (and found a worse optimum from cold).

Forecast CRPS (ft, lower is better) at 60 / 300 / 600 / 900 s, trimmed, original →
queue with soft holds:

| shape (training trips) | 60 s | 300 s | 600 s | 900 s |
|---|---|---|---|---|
| `shp-4-55` (62) | 491 → **294** | 888 → **738** | 1,214 → **1,126** | 1,393 → **1,343** |
| `shp-4-06` (60) | 360 → **323** | 780 → **775** | 1,075 → **1,063** | 1,253 → **1,245** |
| `shp-25-52` seeds 0–3 (25) | better in 4 of 4 | better in 3 | better in 2 | better in 2 |
| `shp-30-05` seeds 0–3 (25) | better in 2 of 4 | worse in 3 | worse in 2 | worse in 3 |

All the fitted models beat constant speed by a wide margin beyond a minute (route 4 at
600 s: ~1,550 vs ~2,800–3,000 ft mean error).

**Reading.** The queued state (with trimmed layovers and soft holds) is clearly the
better model of the pings: realistic noise, calibrated intervals, much better
one-step likelihood. For long-horizon forecasts it's better where there are 60 training
trips and mixed with 25, where its per-segment queue parameters are probably
under-determined. On `shp-30-05` (seed 0) the held-out lag is a training/held-out
difference (the same fit is nearly unbiased on its training trips: −249 ft at 600 s,
against the original's +403 ft), so 8 held-out trips are too few to rank models on;
weeks of data will settle it.

**The queue absorbs the lights and stops.** With a queue anywhere on a segment, P(red)
goes to ~0 and P(stop) to 0.05–0.5: a wait anywhere in the segment before a light fits
better than a wait at the OSM node (finding 3). Segments are short (~600 ft on route
4), so a per-segment queue is already roughly "the delay at this light / stop", but the
element parameters stop being interpretable. Approach zones are meant to fix that but
also put P(red) at 0.

## Cell size

Route 4, 40 training trips, trimmed, queue + soft holds, 200 L-BFGS iterations: 25 ft
cells with ≤ 3 cells/s against 12.5 ft with ≤ 6 (the same top speed, ~4× the cost).

| | `shp-4-55` held out | `shp-4-06` held out | σ | CRPS 60 / 600 s (`shp-4-55`) |
|---|---|---|---|---|
| 25 ft | **−6.896** | **−6.992** | 33 ft | 298 / 1,170 |
| 12.5 ft | −7.048 | −7.168 | 49–67 ft | 309 / 1,168 |

Finer cells were worse on likelihood and the same on forecasts, but probably
unconverged: twice the movement parameters, a top fitted speed of 42.6 mph, and
starting movement distributions half as wide in feet (`advance_probs` uses a 0.7-cell
spread). Inconclusive; a finer grid belongs with the continuous model anyway.

## Optimiser: Adam first, then L-BFGS

`shp-4-55`, 40 training trips, trimmed, queue + soft holds, the same start
(`--adam-iters`, `--batch-size`, `--lr`):

| | training | held out | wall time (H100) |
|---|---|---|---|
| L-BFGS only, 208 evaluations | −6.870 | −6.896 | 1,914 s |
| Adam 200 × 8 trips (lr 0.05), then 50 L-BFGS | −6.811 | −6.822 | 1,720 s |
| Adam 200 × 8 trips (lr 0.02), then 50 L-BFGS | −6.839 | −6.856 | 1,747 s |
| Adam 300 × 16 trips (lr 0.05), then 50 L-BFGS | **−6.765** | **−6.796** | 2,903 s |

Minibatch Adam first finds better optima than L-BFGS alone (its noise gets past the poor
local optima of finding 6), so the planned recipe for large data (minibatch Adam, then a
few L-BFGS iterations) is already the better one at this size. On a GPU a minibatch
step costs nearly as much as a full-batch evaluation here (the per-second time loop
has a ~4.5 s floor), so the time saving only comes with many more trips. Forecasts
change little (CRPS ~307 ft at 60 s and ~1,160 ft at 600 s for all four).

## Best recipe on route 4

All training trips, `--trim-terminals --queue --soft-holds --start-min-mph 8
--adam-iters 300 --batch-size 16 --max-iter 100` (~55 min per shape on one H100):

| | held out: trimmed original → best | CRPS 60 / 300 / 600 / 900 s: original → best | σ | 80% coverage |
|---|---|---|---|---|
| `shp-4-55` | −7.621 → **−6.766** | 491 / 888 / 1,214 / 1,393 → **304 / 754 / 1,130 / 1,326** | 9 ft | 0.82–0.84 |
| `shp-4-06` | −7.511 → **−6.929** | 360 / 780 / 1,075 / 1,253 → **323 / 775 / 1,065 / 1,248** | 31 ft | 0.68–0.77 |

Constant speed at the same horizons: 630 / 2,002 / 2,789 / 2,753 ft (`shp-4-55`).
P(hold | early) is 1.0 at the first stop but 0.0–0.52 at the mid-route timepoints.
Adding 300 ft light approach zones is mixed (`shp-4-06` −6.880, better; `shp-4-55`
−6.779, slightly worse), with P(red) still ~0.

## Three weekdays (E014)

With route 4's stop-closure detours kept (`GeometryResolver.changes_path`), 10-25 to 10-28
gives 196 / 177 trips on `shp-4-55` / `shp-4-06`. The same recipe (with `--lbfgs-chunk 40`)
learns the same model as on one Monday: on the same 49 / 44 held-out trips, held-out
log-likelihood −6.758 / −7.022 against E009's parameters' −6.767 / −7.044, and CRPS at
600 s 1,204 / 881 against 1,170 / 886 ft. More trips per shape don't help; see
[notebook E014](../notebook/experiments/E014-three-weekdays/README.md).

## Next (for discussion)

1. Collect a few weeks of data and redo the comparison with a held-out split by day.
2. Decide what the lights should be: elements at the node (unsupported by the data),
   approach-zone queues, or simply per-segment queues. And whether stops should keep a
   dwell element alongside the queue.
3. The continuous-position model ([continuous-position-model.md](continuous-position-model.md)):
   the data support its design: steady movement with low per-second variance (the
   discrete fits collapse segments onto whole-cell speeds) plus a queued mode with
   geometric times (which won here), and little speed memory between pings (so V1's
   "no persistent speed" is reasonable). Make its timepoint holds probabilistic and
   fit it on trimmed trips.
4. Optimisation: multiple optima. Fit nested models in order, each warm-started from
   the last, or use several starts; for thousands of trips, minibatch Adam then a few
   L-BFGS iterations (the user's plan).
5. Forecast evaluation against the agency's predictions (SPEC.md §14 item 3).
