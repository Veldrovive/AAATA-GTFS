# Particle bus position model (PGAS-SAEM)

A version of the bus position model in which the latent path is **simulated** rather than
computed on a grid, and the parameters are fitted by **stochastic approximation EM with
particle Gibbs with ancestor sampling** (PGAS-SAEM). Background: [bus-position-model.md](bus-position-model.md)
(the grid model, `aaata_gtfs.model`) and [continuous-position-model.md](continuous-position-model.md)
(the planned grid-based continuous V1, which this is an alternative to). Notebook plan:
[P003](../notebook/plans/P003-particle-model.md).

## Current state (2026-11-14)

- **E031 (2026-11-14):** the four overnight branches (E027 persistent speed, E028 observation
  model, E029 stops / acceleration, E030 speed law) are merged; every part stays optional, off by
  default, nests the plain model draw for draw, and any combination runs (one joint step-law
  M-step over the cells `[segment, acceleration index, tod bin, regime]`; the trip factor's Gibbs
  draw uses the other parts' residuals; `tests/test_particle_combined.py` checks E031's combination
  against the spec, the simulator, Monte Carlo ancestor weights and Geweke, with power checks, and
  the M-step's stationarity). On the network fit of routes 4 and 104 with σ free, the combination
  (acceleration K 8, time-of-day offsets, t errors ν 4) **collapsed σ to 1 ft in every seed**: test
  likelihood above E026's, CRPS worse on 3 of 4 shapes; adding the per-trip speed factor was worse
  everywhere. Segment 44 of `shp-4-55` (412 ft between the US-23 interchange's signals) is a hole
  in the pings (their density implies ~70 mph), so its fast step law follows the data;
  `--merge-lights-ft` can fold close lights but isn't a fix. Next, pending the user: σ held or
  floored, then the combination again with seeds chosen by validation CRPS.

## State on 2026-11-12

- **The model** (below): continuous position along the shape; log-normal one-second steps
  per segment; a queued mode (stopped in traffic); per light P(red), a per-cycle red time
  and a uniform wait, waited for at a log-normal queue position `Q` short of the light;
  per stop P(dwell), log-normal dwells and a hold probability `p_hold` at every stop;
  normal observations with outliers.
- **The code** is `aaata_gtfs.model.particle`: the filters (bootstrap, and conditional with
  ancestor sampling) and the forecasts in **JAX**, the simulator, statistics and M-step in
  numpy. The torch implementation and the JAX backend's dependence on it were removed on
  2026-11-12 (the package imports without torch). Scripts: `particle_study.py
  recovery|real`, `run_particle_study.sh` (the study's launcher), `particle_bench.py`;
  the visualiser (`scripts/viz_app.py`) runs on the same code.
- **Validated** (`tests/test_particle.py`, "Tests" below): the simulator against the spec;
  the filters' step, departure hazards, red stopping hazard and ancestor weights against
  the simulator and Monte Carlo; the filters against exact answers on the grid chain;
  PGAS by Geweke's joint test and simulation-based calibration; SAEM recovery; forecasts
  calibrated at the truth. Each ancestor-sampling test is shown to fail on a broken
  model.
- **Results so far** (all "History" below: run with the torch implementation or the JAX
  port while it still used it, before this branch was rebased onto the main model line,
  none from a clean commit, so none is a notebook experiment):
  - *Simulated*: parameters are recovered as well as the grid model recovers its own
    (effective speed to ~2 mph, `p_hold` to 0.08 RMSE, `Q` per light, `s_Q`, τ); the
    moving speed vs queueing split is identified only through the effective speed.
    Forecasts are within 1–8% of the truth's from 1 min ahead. The grid model fitted to
    the particle model's trips forecasts as well only to ~1 min (but that favours the
    particle model by construction).
  - *Real (route 4, `shp-4-55`, 150 trips of 2026-10-31 – 11-10)*: the best fit (warm
    started at σ 25 ft) has σ 32 ft, ε 0.005, held-out −6.98 per ping on 30 trips; forecasts
    35–40% better than constant speed, but 80% intervals cover only 0.71–0.77. Drivers hold
    at timepoints about half to three quarters of the times they're early, almost never
    elsewhere. Fitted `Q` medians ~110 ft track where stationary pings sit before lights;
    no within-light correlation of `Q` and the wait. These used a particle-specific split,
    trimming and scoring (later pings with observation noise added), so they **can't be
    compared with the notebook's E0xx fits**; `particle_study.py real` now uses the main
    line's.
- **Decided with the user (2026-11-12):**
  1. Real fits run **several starts** and keep the best by **validation** likelihood; the
     test split stays untouched for reporting. Implemented: `real --starts K`
     (`saem.start_values`), compared on `--val-dates` days.
  2. `Q` and `W` stay **independent**.
  3. **Deferred until after the next study**: a persistent per-trip speed factor (for the
     under-coverage), a per-stop stop position (dwell pings sit ~40 ft off the stop), and a
     dwell that depends on being early (the hold vs long-dwell confusion).
  4. **Sharing parameters across shapes, P002-style** (speed and queue entry per network
     group, lights per light node, stops per (stop node, route), the rest global):
     implemented 2026-11-12 (`particle.network`, `particle_study.py network`; "Parameters
     shared through the street network" below); first fit E025 (routes 4 and 104).
- **E028 (2026-11-14, observation model):** σ-free fits don't collapse within 100 iterations at
  N 200 / 60 trips (σ 80–140 ft from a 45 ft start); held fixes (the AVL repeating a standing
  bus's fix exactly, 12% of pings) and a σ prior at 30 ft make forecasts worse, Student-t errors
  (ν 4) help likelihood slightly; best CRPS ≈ E019's from 5 min. Recommendation: σ free, t
  optional, starts chosen by validation CRPS ("Observation model" below).
- **Open questions:** moving speed against queueing (only the effective speed is
  identified); hold vs long-dwell modes at some stops (separate modes the sampler rarely
  crosses); with 40 trips SAEM only matches the truth's training likelihood (pseudo-counts,
  the modes); SAEM's fixed point depends on the start on real data (hence the starts);
  on a GPU the host-side statistics become a third of an iteration at 320 trips.
- **E024 (2026-11-12, stopped after 2 of 8 starts):** on E019's data and split, starts at
  σ 10 and 25 ft both converge to σ → 1 ft (the M-step floor): paths thread the pings,
  step-law tails reach thousands of feet per second (so `--max-step-ft` had to go to
  10,000), ESS/N ~0.1. Test log-lik −6.86 / −6.89 (E019 −6.98) but CRPS 497 / 927 / 1,250 /
  1,401 ft at 60 / 300 / 600 / 900 s against E019's 309 / 774 / 1,126 / 1,312; coverage at
  60 s 0.71. The uninformed start (σ 50) rose to 130 ft, then fell through 26 ft by
  iteration 140 when stopped. **To decide with the user** before more real fits: how to
  stop the σ → 0 degeneracy (σ floor or prior, bounded steps), and whether to choose starts
  on forecast CRPS rather than likelihood.
- **E029 (2026-11-14, CPU):** literature-driven stop and signal parts. **Acceleration from
  standstill** (K slower steps after any standstill) fits ~2–3 ft/s² and gains a little at 1–5 min
  (keep it). **Early-aware dwells** find a timepoint effect but no score gain. The per-stop stop
  offset is not needed, and signal coordination is not tractable exactly. Sampler-seed variation is
  as large as the variants' effects. Section "Stops, dwells, holds and signals".
- **E030 (2026-11-14, the speed law; "The speed law" below):** three optional parts, exact and
  tested (regimes per segment visit, time-of-day offsets, empirical-Bayes shrinkage of the
  step laws), on `shp-4-55` with σ held at 45 ft (CPU, 60 trips, N 200, 100 iterations). None
  stops the step spreads widening (p90 of σ_s 0.73–0.83 in every variant); the worst tail is a
  pair of signals 412 ft apart that the fits jump through (median step 60–100 mph). Time-of-day
  offsets cut CRPS at 600 / 900 s by 3.5–6.5% / 6–8% in two chains; regimes (fitted as rare
  crawls) and shrinkage (EB pools σ_s: ν0 → ∞ inside SAEM) are within chain noise. Two sampler
  seeds of the same model differ by 0.27 per observation in held-out likelihood: compare
  variants over several chains.
- **E027 (2026-11-13/14, CPU): persistent speed** ("Persistent speed" below). A per-trip log
  speed factor and an AR(1) log speed deviation, optional and exact (simulator, step, ancestor
  weights, Gibbs blocks, M-step; tested with power checks). Simulated persistent-speed data make
  the plain model's step spread drift and a matching variant holds it and recovers τ_u, ρ, τ_z.
  On `shp-4-55` the trip factor gains +0.04 per observation held out but forecasts slow at
  10–15 min (CRPS +80 / +150 ft); the AR(1) fits are *not* likelihood maxima (profile check:
  lower ρ and larger τ_z are better at the fitted θ): PGAS (and an added FFBS block for `z`)
  mixes too slowly at ρ ≈ 0.998, so SAEM stops short. **To decide with the user:** hold ρ, or
  choose (ρ, τ_z) by bootstrap likelihood, or a non-centred parameterisation. Also: bootstrap
  held-out likelihoods at N 1,000 are ~0.1 per observation low on real trips (−7.147 → −7.038
  at N 16,000 for the plain fit).
- **Next (before E024):** P003's first experiment: the particle model against E019 / E023 on the same
  test trips (`particle_study.py real` with E019's data range, seed and validation days,
  from a clean commit).

## Why

The grid forces the model to be Markov on a small state: integer cell advances, and
phase-type chains for every duration. A particle is just a simulated bus, so any model we
can simulate is allowed: continuous position, log-normal speeds, waits and dwells drawn
from whatever distribution fits the physics, and (later) persistent per-trip or per-bus
state, which would be prohibitively expensive on a grid.

## The model

Time steps of 1 s, as now. Position `x` is continuous in [0, L] ft along the shape.
Elements (lights, stops) sit at their **exact** distances (no cell rounding or collisions).
**Segments** are the stretches between consecutive elements, as in the discrete model.

- **Moving.** Each step the bus advances `D` ft with `log D ~ Normal(μ_s, σ_s)` for the
  segment `s` it starts the step in. Fresh draw each second (no persistent speed yet).
- **Queued** (stopped in traffic away from an element). From moving, a step enters the
  queue with probability `a_s` (no movement that step). From queued, each step it
  resumes with probability `r`, else stays. `r` is shared per layout at first. Without
  this mode, a bus stopped mid-segment can only be explained by the outlier term.
- **Crossing an element within a step.** If `[x, x + D]` contains element `e`, the bus
  reaches it and decides (below) whether to wait. If it waits, it stops at `e` for the rest
  of that second. Otherwise it carries on, checking further elements in order.
- **Traffic light `i`:** red with probability `p_red_i`. The wait given red is **uniform
  within the cycle's red time**: `W | R ~ Uniform(0, R)`. The user's default is a plain
  uniform `Uniform(0, R_i)`. The model lets the red time vary from cycle to cycle,
  `log R ~ Normal(log R̄_i, τ)`, with `τ` shared per layout. Two reasons:
  1. Actuated signals vary their red time.
  2. EM cannot fit a plain uniform's upper limit. Sampled waits never exceed the current
     `R_i`, so the M-step `R_i = max(waits)` can only shrink.
  With the per-cycle `R` part of the sampled path, every M-step is closed-form. As
  `τ → 0` this becomes the plain uniform. Report the fitted `τ`. If it's small, the plain
  uniform is fine for prediction.
- **Where the bus waits for a red: queue position per light (added 2026-11-12, user's
  choice).** On real data, stationary pings before a light sit a median 216 ft short of
  the OSM signal node (quartiles 115–352 ft), not at it (E5). So when light `i` is red,
  the bus stops at `s = x_i − Q`, with **`Q ~ LogNormal(μ_Q,i, s_Q)`**:
  - `μ_Q,i` is per light. It also absorbs the gap between the OSM node (often the
    intersection centre) and the stop line.
  - `s_Q` is shared per layout at first.
  - If `Q` reaches back past the previous element, the bus waits at that element's
    position. Treat the clipped `Q` as censored in the statistics.

  It waits `W` there, as above, then moves on at the segment's speed law through the
  remaining `Q` ft and passes the light without a second check. On green, nothing
  changes. `Q` and `W` are independent in this version, although physically a bus that
  arrives late in the red joins a longer queue and waits less (`Q` grows with `R − W`).
  Report the posterior correlation of `Q` and `W` over sampled reds as a diagnostic for
  whether to couple them next.

  **Recommended implementation** (the same model, kept Markov without carrying `Q`):
  - Reveal the red/queue outcome lazily, as a stopping hazard over the approach. Before
    stopping for light `i`, the bus survives to position `x` with probability
    `S(x) = 1 − p_red,i · P(x_i − Q ≤ x)`, and a step `[x, x + D]` stops at the first
    point where the stopping event falls.
  - After the wait, a per-light "red served" flag skips the light's check.
  - With `Q` in the particle state instead, a reference path's stop point would be
    incompatible with almost every particle, which would break ancestor sampling in
    every segment that ends at a light.
  - The M-step is closed-form: `p_red` = reds / passes, and `μ_Q,i`, `s_Q` from the
    sampled `log Q`, with censored values drawn from the truncated tail in the Gibbs
    step after the path.
- **Stop `j`:** dwells with probability `p_stop_j`. The dwell is `LogNormal(μ_j, ς_j)`.
- **Holding for the schedule — `p_hold_j` per stop (new).** At every non-final stop with a
  scheduled departure time, the bus holds until that time with probability `p_hold_j`. It
  makes this choice independently on each pass. If it holds:
  `departure = max(arrival + dwell, scheduled departure)`.
  The discrete model instead holds at exactly the `timepoint = 1` stops. But drivers hold
  at only some stops. If they use the same ones consistently, the fitted `p_hold_j`
  should be near 0 or 1 at most stops. Values in between mean inconsistent practice (or
  weak identification). The hold only matters when the bus is early, so `p_hold_j` is
  learnt only from early arrivals. Report its fitted distribution and, per stop, how many
  passes were early enough to be informative. Compare it with `timepoint` and check whether
  holds also happen at non-timepoints.
- **End of trip:** reaching L ends the trip (absorbing).
- **Observations:** `y ~ (1 − ε) Normal(x, σ) + ε Uniform(0, L)`.
- **Initial state:** conditional on the first observation, as now. Start uniform over
  positions, so after the first ping the position is the observation posterior. The
  initial mode is moving, or holding at an early stop.

All per-element parameters may later depend on covariates through link functions. Then
the M-step becomes a small GLM fit on the sampled paths. That's not part of the prototype.

## Fitting: PGAS-SAEM

1. **Complete-data MLE is closed-form.** If we knew the full path, the estimates would be
   the summaries below. The sufficient statistics are the counts and sums of logs and
   squares behind them.
   - **Light `i`:** `p_red` = reds / passes. `log R̄_i` and `τ` from the sampled cycle
     red times.
   - **Stop `j`:** `p_stop` = dwells / passes. `μ, ς` from the mean and SD of the log
     dwells.
   - **Holds:** `p_hold` = holds / passes.
   - **Segment `s`:** `μ_s, σ_s` from the log step lengths. `a_s` = queue entries / moving
     steps.
   - **Layout-wide:** `r` = queue exits / queued steps.
   - **Observations:** `ε` = outlier-labelled pings / pings. `σ²` = mean squared
     residual of the non-outliers.
   - The latent choices are part of the sampled path: red or green, stop or not, hold or
     not, the cycle's R, and the outlier label.
2. **E-step by sampling.** For each trip, draw one path from the posterior given the pings
   and the current θ, using a **conditional particle filter**: the previous iteration's
   path is kept as the reference particle, plus N − 1 fresh ones. Particles are
   propagated by the simulator and weighted at pings. Resampling happens at pings. At the
   end, one path is drawn by weight.
3. **Ancestor sampling** (Lindsten, Jordan & Schön 2014, JMLR, "Particle Gibbs with
   ancestor sampling"). At each resampling, the reference's ancestor is resampled with
   weights `w_i · p(x_ref_{t+1:T} | x_i_{1:t})`, normalised by the reference's own
   history term. This stops the early part of each trip from freezing.
   - The waits are semi-Markov (a sampled duration, not a memoryless state), so this
     ratio involves only the episode in progress. Example: both at light 7 since
     different entry times; the reference leaves at time t_exit. The ratio is then a
     ratio of wait densities and survival functions.
   - For moving states the ratio is the one-step log-normal density.
   - Incompatible states have weight 0.
   - This is the fiddly part: derive it carefully and test it (below).
4. **SAEM.** Keep running averages of the sufficient statistics, `S_k = (1 − γ_k) S_{k−1}
   + γ_k s(paths_k)`. Use `γ_k = 1` for a burn-in, then `γ_k ∝ k^−α` with α ∈ (0.5, 1].
   Set `θ_k` = the closed-form MLE from `S_k`, with small pseudo-counts so that unvisited
   elements stay defined.
5. **After the fit:**
   - **Held-out log-likelihood:** an unbiased-likelihood bootstrap particle filter at
     the fitted θ with large N. Report its Monte Carlo SD by repeating it.
   - **Forecasts:** simulate particles forward from the filtered state at each ping.
   - **Standard errors:** a bootstrap over trips if cheap, else later.

## Known risk

σ is a few feet, but 30 s between pings spreads the predicted position over ~50–150 ft.
So few fresh particles land near each ping, and the conditional filter may often just
return the reference path, which makes the chain mix slowly. Measure this and report:
- the fraction of each path's seconds that change per iteration;
- the ESS at pings;
- the autocorrelation of θ traces.

If mixing is poor, the first fix is a better proposal (steer particles towards the next
ping, with correct weights) or resampling more often between pings.

It didn't materialise (E2 in "History"): a third to a half of each path changes per
iteration and the ESS at pings is 35–45% of N, even with σ = 5 ft and N = 20–50; ancestor
sampling at waits does most of the work.

## Persistent speed (E027; added 2026-11-13)

**Why.** In every real fit the step spread `σ_s` widened without bound (E024–E026). Diagnosis
(2026-11-13, scratch): real 30-s mean speeds between pings have a CV of ~0.25 within
2,000 ft stretches (0.46 overall), but iid log-normal one-second steps at `σ_s` 0.4 give
~0.08; the plain model can only fit that dispersion with `σ_s` ≈ 1.2 (Monte Carlo
log-likelihood of the displacements peaks there), whose 1e-6 step quantile is 4,000–12,000 ft.
A persistent speed factor (log sd ≈ 0.3) with `σ_s` 0.4 fits the same displacements as well
or better (−5,918 vs −5,947), and simulated trips with a per-trip factor drift under SAEM as
real ones do, while iid ones don't. So speed variation has to persist over time.

### How the literature represents persistent speed

DOIs checked against Crossref / OpenAlex (Perplexity was unavailable; the descriptions are of
the papers' models as published, summarised from memory of the papers and their abstracts,
so check the details before citing):

- **Per-trip random effect + Markov congestion state along the route.** Woodard, Nogin, Koch,
  Racz, Goldszmidt & Horvitz (2017), "Predicting travel time reliability using mobile phone GPS
  data", *Transportation Research C* 75, [10.1016/j.trc.2016.10.011](https://doi.org/10.1016/j.trc.2016.10.011)
  (the "TRIP" model behind Bing Maps' travel-time distributions): log travel time on each road
  link = a **trip-level effect** shared by all of a trip's links (driver / conditions) + a
  link-level effect from a **hidden congestion state that is a Markov chain along the trip's
  links** + noise. Both parts are needed for calibrated intervals; the trip effect carries much
  of the variance.
- **Correlated link travel times within a trip.** Jenelius & Koutsopoulos (2013), "Travel time
  estimation for urban road networks using low frequency probe vehicle data", *Transportation
  Research B* 53, [10.1016/j.trb.2013.03.008](https://doi.org/10.1016/j.trb.2013.03.008):
  link travel times (log) regressed on link and time-of-day covariates, with **trip-specific
  correlation between consecutive links** (a spatially autocorrelated within-trip error).
  Westgate, Woodard, Matteson & Henderson (2013), "Travel time estimation for ambulances using
  Bayesian data augmentation", *Annals of Applied Statistics* 7(2),
  [10.1214/13-AOAS626](https://doi.org/10.1214/13-AOAS626): log-normal link travel times with
  the paths and link times augmented between sparse GPS points (independent links given the
  path, the starting point for Woodard et al.'s trip effect).
- **Hidden congestion states (HMM / DBN).** Ramezani & Geroliminis (2012), "On the estimation of
  arterial route travel time distribution with Markov chains", *Transportation Research B* 46,
  [10.1016/j.trb.2012.08.004](https://doi.org/10.1016/j.trb.2012.08.004): link speed states
  form a Markov chain from link to link (correlation along the route). Hofleitner, Herring,
  Abbeel & Bayen (2012), "Learning the dynamics of arterial traffic from probe data using a
  dynamic Bayesian network", *IEEE T-ITS* 13(4),
  [10.1109/TITS.2012.2200474](https://doi.org/10.1109/TITS.2012.2200474): a hidden
  under-/over-saturated state per link evolving in time, learnt by EM from sparse probes.
- **Speed in a filter's state (random walk / AR).** Cathey & Dailey (2003), "A prescription for
  transit arrival/departure prediction using automatic vehicle location data", *Transportation
  Research C* 11, [10.1016/S0968-090X(03)00023-8](https://doi.org/10.1016/S0968-090X(03)00023-8):
  a Kalman filter on the bus's position and **speed**, the speed a slowly varying state.
  Elliott & Lumley (2020), "Modelling the travel time of transit vehicles in real-time through a
  GTFS-based road network using GPS vehicle locations", *ANZ Journal of Statistics* 62(2),
  [10.1111/anzs.12294](https://doi.org/10.1111/anzs.12294): a **particle filter per bus with its
  speed in the state**, speeds evolving by a random walk between steps, the resulting segment
  travel times feeding a Kalman filter of network road speeds. Hans, Chiabaut, Leclercq &
  Bertini (2015), "Real-time bus route state forecasting using particle filter and mesoscopic
  modeling", *Transportation Research C* 61,
  [10.1016/j.trc.2015.10.017](https://doi.org/10.1016/j.trc.2015.10.017): a particle filter on a
  mesoscopic traffic model, so the bus's speed persists through the (shared) traffic state.
- Background on the size of the effect: Mazloumi, Currie & Rose (2010), "Using GPS data to gain
  insight into public transport travel time variability", *Journal of Transportation Engineering*
  136(7), [10.1061/(ASCE)TE.1943-5436.0000126](https://doi.org/10.1061/(ASCE)TE.1943-5436.0000126).

**What we take from it** (the simplest forms consistent with it): (a) a **per-trip log speed
factor** (Woodard et al.'s trip effect), and (b) a **latent log speed deviation that persists in
time**: an AR(1) per second, the discrete-time Ornstein–Uhlenbeck process (the continuous
analogue of Elliott & Lumley's and Cathey & Dailey's random-walk speed, but stationary, so it
can't wander off over a long trip; Woodard et al.'s Markov congestion chain along the route is
the discrete-state version); (c) both. Per-link-per-trip effects (Jenelius & Koutsopoulos) and
congestion shared between buses (Hans et al., Hofleitner et al.) are left for later: a link
effect needs many parameters per trip, and sharing between buses couples the trips, which the
filters treat as independent.

### The variants (implemented 2026-11-13; E027)

Both are optional parts of the model, off at 0 (`ParticleParams.speed_trip_tau`,
`speed_ar_rho`, `speed_ar_tau`; the plain model draws exactly as before):

- **Moving step:** `log D ~ Normal(mu_s + u + z_t, sigma_s)`. `u ~ N(0, τ_u²)` once per trip;
  `z_0 ~ N(0, τ_z²)`, `z_t = ρ z_{t-1} + sqrt(1 − ρ²) τ_z ε_t` at the start of **every** second
  (whatever the bus is doing: waits, queues and the end included; no reset at stops — the
  simplest choice), before the step moves.
- **Filters:** the state carries `u` and / or `z` (`State.u`, `State.z`, None when off). The
  step moves `z` first, then draws the step around `mu + u + z_t`. Departure hazards and the
  light stopping hazard are unchanged (waits don't depend on speed).
- **Ancestor weights** gain the AR(1) density `N(z_ref; ρ z_i, (1 − ρ²) τ_z²)` in every case
  (whatever the position does), and the move's log-normal density / survival use
  `mu_s + u_i + z_ref,t+1` (the reference's new deviation). `u` is static, so a particle is
  compatible only with the reference's `u`.
- **`u` in the conditional filter** is fixed per trip (`condition_initial` gives every lane
  the reference's), and redrawn between sweeps by an exact Gibbs step given the path
  (`Family.gibbs` → `stats.draw_trip_speed`: censored log steps drawn at the current `u`, then
  `u` from its normal conditional, conjugate to the log steps). In the particle state with
  ancestor sampling a continuous static value would leave only the reference's own line
  compatible. The bootstrap filter (likelihood, forecasts) draws `u` per particle from its
  prior and keeps it.
- **Statistics / M-step:** segment laws from the residuals `log D − u − z_t` (censored steps
  drawn around the shifted mean); `τ_u² = (Σu² + w τ_0²) / (B + w)`; (ρ, τ_z) of the stationary
  AR(1) from `Σz_0²`, `Σz_{t-1}²`, `Σz_t²`, `Σz_{t-1}z_t`: τ_z² closed form given ρ, ρ by a
  bounded scalar search of the profile likelihood on [0, 0.9999] (`stats.ar1_mle`).
- **`z`'s path is also redrawn whole between sweeps** (`stats.draw_ar_speed`: forward
  filtering, backward sampling of the linear Gaussian model `log D_t − seg_mu − u = z_t +
  seg_sigma ε` at the steps that drew one, the censored ones imputed first;
  `ParticleFamily.ar_gibbs`, on by default), an extra exact Gibbs block. It didn't change the
  real fits (E027): given the path, `z` is pinned by its ~10³ one-second log steps.
- **Real data: SAEM doesn't reach the AR(1)'s MLE** (E027): at the fitted θ (ρ 0.9985, τ_z
  0.65) the bootstrap likelihood rises for larger τ_z and for ρ 0.99 (by 0.08 per observation),
  so the fixed point isn't stationary: the sampler doesn't move the slow part of `z` (and the
  positions with it) enough per sweep at such ρ, and EM's ρ drifts up.
- **EM is slow for (ρ, τ_z):** the complete data have per-second information, the pings one
  ping's worth per 30 s, so the fraction of missing information is near 1. On a simulated
  mile (truth ρ 0.98, τ_z 0.25) SAEM from ρ 0.95 / τ 0.15 reached the truth's neighbourhood
  within ~40 iterations, but from ρ 0.9 / τ 0.1 (memory shorter than a ping interval) it
  stayed at ρ ≈ 0.88 for 100 iterations: start ρ near 0.99 (`--speed-ar-rho`'s default).
  With both parts on, a slow AR(1) and the trip factor trade off (on ~4-min trips; less so on
  hour-long real trips).

`aaata_gtfs.model.particle` (its `__init__` docstring and AGENTS.md list the modules).

### Choices beyond the spec

- **Discrete-time semantics.** A wait costs the rest of the arrival second plus
  `floor(W)` whole seconds (`floor(dwell)` at stops): the bus is at the element from the
  arrival step `a` to its departure step `d`, and moves again in step `d + 1`. With a
  hold, `d = max(a + floor(dwell), scheduled)`; without a dwell, it holds only if early
  (`a < scheduled`). A queued bus that resumes moves in that same step.
- **Waits are integrated out in the filters.** The filter propagates departure *hazards*
  `P(d = t | d >= t)` from closed-form tables (`tables.py`; for a light, `P(floor(W) = n)`
  with `W ~ U(0, R)`, `log R ~ N(m, τ)` has a closed form), so a particle's state is just
  `(x, k, mode, kind, entry)` and is Markov. The red time `R`, the continuous wait and
  dwell, the length of a step that ended at an element, the hold choice at a late pass
  and the outlier labels don't change a path's likelihood given those, so they are drawn
  from their exact conditionals after the path (`stats.py`), before the M-step (an exact
  Gibbs step, equivalent to sampling them in the path).
- **Ancestor sampling** follows from that: a reference still waiting at element e at
  `t + 1` can descend from any particle waiting at e, with weight
  `P(d = d_ref | d >= t; kind_i, entry_i)` (or the survival ratio if it's still there at
  the trip's end): the ratio of wait densities and survival functions of the spec; other
  cases are one-step densities (queue entry / exit, log-normal density or survival to
  reach an element or the end, times the pass probabilities of elements in between).
  Episode kinds: light, dwell, dwell + hold, hold only, and `START` (held at an early
  stop at the first ping, excluded from the statistics).
- Resampling (and ancestor sampling) only at pings, multinomial.
- Initial state: uniform over the route, plus 25 ft of prior mass held at each stop
  whose scheduled departure is after step 0 (the grid model's one cell).
- **Pseudo-counts are needed** (`stats.Prior`, one pseudo-observation per parameter):
  with almost none, a probability that reaches 0 or 1 is absorbing for EM (no sampled
  path then has the other outcome).
- The first observation's `p(y_0 | x_0)` enters the σ/ε statistics (the exact
  conditional likelihood would need the normaliser of `p(x_0 | y_0)`; a 1-in-30 effect).
- `ParticleTrip` carries a scheduled departure for every stop and the timepoint flags.

### Where a bus waits for a red

As specified in "The model"; choices made beyond it:

- **Simulator** (`simulate.py`): red and `Q` for light `i` are drawn when first needed on
  its approach (equivalent to drawing them on entering the segment). A trip started
  part-way along an approach (`start=(x, None)`, the filters' prior) draws them given
  that the bus hasn't stopped before `x`. The bus stops in the first step whose reach
  `[x, x + D]` contains `s = max(x_i − Q, x_{i−1})`; with a clipped queue, `s` is the
  previous element, which can be where the step starts (the bus then stops without
  moving).
- **"Red served" needs no extra state.** After the wait the bus has dealt with the light
  (`k = i + 1`) but is short of it (`x < x_i`); that pair *is* the flag
  (`simulate.served`). While it holds, the speed law and queue entry are segment `i`'s,
  and the light is crossed without a check (further elements in the same step are
  checked as usual).
- **Filter** (`model.py`): the lazy stopping hazard. With `F(y) = P(Q ≥ x_i − y)` and
  `S(y) = 1 − p_red F(y)`, a step from `x` that would reach `y` stops with probability
  `(S(x) − S(min(y, x_i))) / S(x)`, at a point drawn by inverting `F` on that stretch
  (`_light_point`). A bus exactly at its segment's start (the previous element's
  position, so it got there by waiting or passing there: nothing decided yet) has
  `S = 1` and the clipped atom included.
- **Ancestor weights:** a light passed contributes `1 − p_red` (from its approach's
  start), and a particle part-way along a light's approach is divided by `S(x)`. A
  reference ending the step on an approach would contribute `S(x')`, and one stopping
  for a red the stop point's density, but both are common to every compatible particle,
  so they drop out. A reference still waiting for a red is only compatible with
  particles waiting at **the same point** (this loses ancestor-sampling moves during
  red waits, as the spec anticipated for a carried `Q`).
- **Statistics:** each approach is red / green; reds give `log Q` exactly, or, when
  clipped, a draw from the normal's tail above `log(x_i − x_{i−1})`. A trip that starts
  part-way along an approach has that approach's outcome conditioned on not having
  stopped earlier, so its red / green and `Q` are **left out** (dropping that factor
  keeps the M-step's estimating equations unbiased; counting it would bias `p_red` down
  and `Q` short); its red time still counts. `μ_Q,i` per light and `s_Q` pooled, with one
  pseudo-observation at `log 100 ft` / 0.7 (`Prior`).
- **Q–W diagnostic** (`stats.queue_wait_correlation`): SAEM-averaged moments of `log Q`
  and the wait `W` (drawn `W | N, R ~ Uniform(N, min(N + 1, R))`), giving the
  correlation within lights (each light's means removed) and pooled.
- Initial values `μ_Q = log 100 ft`, `s_Q = 0.7`; study truths (`random_params`): medians
  log-uniform on 30–300 ft, `s_Q = 0.5`, drawn from their own stream in `study_setup`.
  Old `params.npz` files without `Q` load with `Q ≈ 0.01 ft` (buses wait at the light).

### JAX

- **One pure step, time in `lax.scan`.** A whole filter pass (initial draw, every step,
  every ping, the traceback) is one compiled program. The model is a pytree whose arrays
  are leaves (θ, the hazard tables), so a new θ in SAEM doesn't recompile; the layout's
  size, `nmax` and the crossing cap are static. Compiling takes ~3–5 s per program
  (bootstrap and conditional are two), once per batch shape.
- **Per-particle code under `vmap`.** The step is written for one particle in stages
  (`_begin`: departure hazard, queue entry / exit, the step's target, a served red's
  crossing; `_cross`: one crossing pass; `_finish`), vectorised over trips × particles.
- **Element crossings: a fixed number of masked passes.** Element arrays carry a sentinel
  (+inf) so "the next element" always exists. The number of passes is
  `crossing_cap(positions, max_step_ft = 300)`: the most elements a 300 ft step (~200 mph)
  can reach from any element, plus one for the trailing light approach (3 on the study
  routes; 7 on the packed test layout). A lane that still has an element to deal with
  after the last pass is **flagged**; the filter counts the flags and `run_filter` raises
  `CrossingCapExceeded` (or, with `check_overflow=False`, reports the count). Nothing is
  cut short silently.
- **Compaction of the rare stages (CPU).** Masking makes every lane pay for every stage;
  the light hazard's `ndtr` / `ndtri` and the extra passes made a plain masked step
  ~600 ns per lane-step. So the first pass runs on all lanes but without `ndtri`; the
  stop point of a red found in the first pass, and passes 2 … cap for lanes that passed
  an element, run on a gathered subset of `ceil(lanes / 8)` lanes
  (`jnp.nonzero(size=…)`); if more lanes need them, a `lax.cond` on a scalar runs the same
  code on all lanes, so the result is the same either way. `F(start of approach)` is
  precomputed per light. This is 2–4× cheaper per lane (110–180 ns).
  `FitOptions(compact=False)` gives the plain masked version (for a GPU).
- **Masked resampling at pings.** `FilterBatch` lists, for every step, the trips that
  ping then, padded to the most at any step after the first (`P`; 8 for 40 trips at the
  study cadence). Only those `P` rows are weighted and resampled (multinomial by inverse
  CDF: O(N log N)), and the reference's ancestor is drawn. Step 0, where every trip
  pings, is done densely before the scan. With `skip_idle`, steps where no trip pings
  skip the stage (`lax.cond`).
- **Paths.** Every lane's state at every step (before resampling) and the pinging rows'
  ancestors are kept; a reverse `scan` traces one path per trip back from a lane drawn by
  the final weights. (A bug once applied step 0's ancestors twice; Geweke's test and
  `test_paths_and_reference_departures` catch that.)
- **PRNG.** Explicit keys: step `t` uses `fold_in(key, t)`. SAEM uses `rbg` keys (~2×
  cheaper than threefry on CPU), and a numpy generator for the statistics' Gibbs draws.
- **float64** throughout (`jax_enable_x64`, set when the package is imported). float32
  would probably be safe for the filter (not tried: `LOG_FLOOR = 1e-300` and the
  `1 - 1e-16` clamps would need care; exact ties compare stored values); the statistics
  and forecasts must stay float64 (a waiting bus never ties with the particles there).
- **Sharding over devices.** Trips are independent, so `ShardedBatch` splits them over
  devices (`pmap`): host CPU devices from `--xla_force_host_platform_device_count=D` (one
  thread each), or GPUs. XLA:CPU does not split the step's fusions over threads.
- **Host side.** The statistics and M-step are numpy with `scipy.special`: eager
  `jax.scipy` on host arrays compiles again for every new shape, which made SAEM ~5×
  slower. The reference's episode departures come from JAX (`reference_aux`, a reverse
  scan).
- **The queue hazard** is local: `_red_cdf`, `_light_point`, `_log_approach_survival`,
  `_served` / `_segment` and the light branch of `_cross` (and `f_start_e`).

### Real data

`particle.data.real_trips` chooses the layout as `fit_shape.py` does (the stop list with
the most trajectories, or `--shape-id`), builds each trip's grid `TripObservations` and
particle `ParticleTrip` from the same trajectory, and applies the main line's filtering
stage `trim_terminal_waits` (as `fit_shape.py --trim-terminals`) to the grid observations,
keeping the same pings for the particle trip. `split_trips` is `fit_shape.py` /
`fit_network.py`'s split (a seeded `--holdout` test set; then the `--val-dates` trips for
validation). So for the same data range, seed and shape, the particle test trips are the
grid model's, and `particle_study.py real` scores them as `fit_shape.py` does: the
held-out log-likelihood per observation (both conditional on the first ping, both
densities in feet), and forecasts of the position (no observation noise) against the
observed ping nearest each horizon (`simulate.ping_targets`; beyond the grid's last cell
centre counts as there), with `evaluate.constant_speed_scores` and
`print_forecast_table`. Training trips observed longer than `--max-steps` (2 h) are left
out, since the filters pad to the longest trip. Prepared trips are cached with
`trip_cache` (key: database, settings and the particle data code).

### Parameters shared through the street network (P002; added 2026-11-12, E025)

As the grid model's network fit (`fit_network.py`), decided with the user: **speed and queue
entry per network parameter group** (`network.parameter_groups`), **light parameters per
light node**, **stop parameters (P(stop), dwell, P(hold)) per (stop node, route)**, and σ, ε,
queue exit `r`, τ and `s_Q` global. `aaata_gtfs.model.particle.network`:

- **Speed segments.** A shape's element segments can span several groups (a junction, or a
  stop of another route, ends a group but isn't this shape's element), so
  `ParticleLayout.boundaries` cuts them where the shape's path changes group, as
  `network_layouts` cuts the grid layouts. A boundary is a change of speed law with nothing to
  wait for: the step's law (and queue entry) is the **speed segment** it starts in, the
  element segment plus the boundaries at or before `x` (`ModelTables.law`, `ParticleModel._law`,
  the simulator); a step that crosses a boundary isn't affected; `k`, "red served", the light
  approach and `Q`'s clipping stay per element. Boundaries within 25 ft of an element, an end or
  the previous boundary are dropped; each speed segment takes the group covering most of it.
- **Layouts:** each shape keeps its own `ParticleLayout` along its own geometry, with its stops
  and lights at its path's stop and light node distances (exact; nothing dropped), and
  `SharedLayout` row maps (`segment_row`, `light_row`, `stop_row`).
- **Shared parameters** are a `ParticleParams` whose arrays have one entry per row; `gather`
  gives a shape its own. The M-step is closed form in sums over trips, so sharing is: each
  shape's conditional filter at its gathered θ, its statistics from its own tables (its `Q`
  clipping at its own previous element, its trips' schedules for holds), `scatter`ed (added)
  into the rows, and `m_step` on the sum. The pseudo-counts are per shared row. `network_saem`
  runs one filter per shape per iteration (each layout is its own compiled program); with one
  shape and identity rows it is `saem` exactly (tested).
- **Starts:** `observed_group_speeds` (each group's mean speed between pings over every shape
  that drives it, as the grid fits start) and `saem.start_values` (`--start-sigmas`).
- **Step cap:** fitted step laws on some groups widen until a draw crosses more elements than
  `--max-step-ft`'s passes allow (E024); `network_saem` and the script's scoring double the
  shape's cap and retry on `CrossingCapExceeded` (the cap only bounds the passes).
- `particle_study.py network --routes ...` prepares, trims and splits each shape's trips
  exactly as `fit_network.py` (the same test trips per shape as E019), scores each shape as
  `real` does, and saves `params.npz` (shared rows, row maps, split) and
  `shapes/<id>/params.npz` + `layout.json`, which the visualiser offers shape by shape.

## Observation model (E028; added 2026-11-14)

Why σ falls to its floor with σ free (E024, E025), what the GPS / AVL and statistics literature
says about it, and three optional observation parts (each off by default; the model above
exactly when off). Notebook experiment E028.

### What the pings show

On `shp-4-55`'s 60 E027 / E028 training trips (raw distances along the shape;
`notebook/experiments/E028-observation-model/pings.py`):

- **12.2% of consecutive pings report exactly the same position** (559 of 4,581 pairs; 21% of
  the test trips' pings), in runs of median 1 and 90th percentile 4 repeats, and almost none
  differ by a little (0 < |Δy| ≤ 10 ft: 1.2%). A standing bus's AVL reports its fix again
  exactly; it isn't fresh noise around the bus. (Positions are keyed by the GPS fix time, so
  these are new fix times; repeats of a stale fix time are deduplicated at collection, and
  runs of repeats followed by an implausible jump are removed by `trips`' stale-repeat stage.)
- 0.6% of pairs jump back 30–730 ft (median 79 ft) and mostly recover: heavy tails, which only
  the uniform outlier covers now (`trips` removes single jumps over 100 ft behind both
  neighbours).
- The time between pings is a median 30 s (5–95%: 11–50 s). The feed's 3–34 s latency
  doesn't matter here: the model is fed the fix's own time stamp.

Under iid normal errors, two pings that agree to the last digit are two independent draws that
happen to coincide: each such pair is worth ~3 nats more at σ 1 ft than at 45 ft, and the
continuous latent position can stand exactly at the reported point (queued, or waiting for a
red at `x_i − Q`, both continuous). The grid model can't (25 ft cells, stops at fixed
positions), nor can the particle model at a stop (a dwell is at the stop's exact position), so
on the tiny test layout, where most standing is at stops, the plain fit's σ isn't pulled down
(`test_saem_recovers_observation_parts` found that out). That, and step laws that widen to let
paths reach each next ping exactly (E027's diagnosis), is the σ → 0 basin.

### Literature (references checked against OpenAlex)

- **Map matching** models a GPS fix as the true position plus zero-mean normal noise:
  Newson & Krumm (2009, *Hidden Markov map matching through noise and sparseness*, ACM
  SIGSPATIAL, doi:10.1145/1653771.1653818) estimate its σ robustly (median absolute
  deviation, 4.07 m on their drive) and drop fixes within 2σ of the previous one, because a
  slow or standing vehicle's fixes otherwise look like movement; Lou et al. (2009,
  *Map-matching for low-sampling-rate GPS trajectories*, doi:10.1145/1653771.1653820) also
  use a normal observation probability. On a road map, the error reduces to its component
  along the road (Ulmke & Koch 2006, *Road-map assisted ground moving target tracking*,
  IEEE TAES, doi:10.1109/taes.2006.314571), as here (positions arrive snapped).
- **GPS error size:** assisted GPS has median horizontal errors of ~8 m outdoors, more in
  urban canyons (Zandbergen 2009, *Accuracy of iPhone locations*, Transactions in GIS,
  doi:10.1111/j.1467-9671.2009.01152.x). Random error inflates distances and speeds
  computed from second-by-second fixes, so it must be smoothed (Jun, Guensler & Ogle 2006,
  TRR, doi:10.1177/0361198106197200117). So σ of 10–30 m (30–100 ft) along the route is
  plausible for a transit AVL fix after snapping; 1 ft is not.
- **Errors are correlated in time.** GNSS positions taken seconds to minutes apart share
  most of their error (multipath and atmosphere change slowly): Howind, Kutterer & Heck
  (1999, J. Geodesy, doi:10.1007/s001900050241), Miller, O'Keefe & Gao (2011, J. Surveying
  Engineering, doi:10.1061/(asce)su.1943-5428.0000057); in long series, ignoring the
  correlation understates uncertainties (Santamaría-Gómez et al. 2011, JGR,
  doi:10.1029/2010jb007701). Receivers also freeze the reported position when the speed is
  low (e.g. u-blox's "static hold" setting; receiver documentation, not peer reviewed): the
  extreme case, an error that doesn't change at all while the bus stands, which is what the
  repeats look like.
- **Heavy tails:** robust filters replace the normal with a Student-t (Roth, Özkan &
  Gustafsson 2013, *A Student's t filter for heavy tailed process and measurement noise*,
  ICASSP, doi:10.1109/icassp.2013.6638770; Agamennoni, Nieto & Nebot 2012, IEEE TSP,
  doi:10.1109/tsp.2012.2208106). As a scale mixture of normals the t keeps EM closed form
  (Lange, Little & Taylor 1989, *Robust statistical modeling using the t distribution*,
  JASA, doi:10.1080/01621459.1989.10478852, who found a fixed ν ≈ 4 worked well in their examples).
- **Bus arrival prediction** filters: Kalman (Cathey & Dailey 2003, TR-C,
  doi:10.1016/s0968-090x(03)00023-8), particle filters on a mesoscopic model (Hans,
  Chiabaut, Leclercq & Bertini 2015, TR-C, doi:10.1016/j.trc.2015.10.017) and on a GTFS road
  network from GPS vehicle positions (Elliott & Lumley 2020, ANZJS, doi:10.1111/anzs.12294).
  We found none that models repeated fixes; the filters we looked at use a fixed-variance
  normal error.
- **Degenerate variance estimates.** Likelihoods can be unbounded or maximised at a zero
  variance when a latent quantity can sit on an observation: mixtures (Kiefer & Wolfowitz
  1956, doi:10.1214/aoms/1177728066; Hathaway 1985, doi:10.1214/aos/1176349557, who
  constrains variance ratios), and in state-space models the split between process and
  observation noise is weakly identified, with ML piling up at the boundary (Shephard &
  Harvey 1990, J. Time Series Analysis, doi:10.1111/j.1467-9892.1990.tb00062.x). Remedies:
  a prior or penalty that keeps the variance off zero — conjugate (inverse-gamma) priors and
  MAP EM for mixtures (Fraley & Raftery 2007, J. Classification,
  doi:10.1007/s00357-007-0004-5; Chen, Tan & Zhang 2008, Statistica Sinica), a gamma-type
  penalty for variance components (Chung, Rabe-Hesketh, Dorie, Gelman & Liu 2013,
  Psychometrika, doi:10.1007/s11336-013-9328-2; Gelman 2006, Bayesian Analysis,
  doi:10.1214/06-ba117a), or a constraint (a floor from the sensor's spec). These work
  with SAEM (Delyon, Lavielle & Moulines 1999, Ann. Statist., doi:10.1214/aos/1018031103;
  with conditional particle filters: Lindsten 2013, ICASSP, doi:10.1109/icassp.2013.6638872)
  by adding the prior's pseudo-statistics in the M-step. But a prior only hides a
  misspecified model; the better fix is the observation model the data have.
- **Choosing fits by forecasts:** proper scoring rules such as the CRPS reward calibration
  and sharpness of the forecast distribution itself (Gneiting & Raftery 2007, JASA,
  doi:10.1198/016214506000001437; Gneiting, Balabdaoui & Raftery 2007, JRSS B,
  doi:10.1111/j.1467-9868.2007.00587.x). The log score is proper too, but a one-step
  log score is dominated by the observation density at the next ping, which is exactly what
  a misspecified observation model gets wrong; for forecasts minutes ahead, validation CRPS
  at the horizons we care about is the better criterion (as E019 stopped on).

### The optional parts

- **Held fixes** (`ParticleParams.held_still`, `held_moved`; `--held-fixes`): each ping after
  a trip's first repeats the previous ping's reported position exactly with probability
  `π_s` if the bus hasn't moved since that ping, `π_m` if it has; otherwise it is a fresh draw
  from the error model. Exact everywhere: the simulator (`observe`); the filter carries
  `State.still` (`x` unchanged since the last ping: positions never decrease, so equality
  suffices), reset by `after_ping` once a particle is weighed, and continued for the
  reference from its new ancestor; a repeat weighs `π` (a probability mass, not a density),
  a fresh ping `(1 − π)` times the density. The ancestor weights get the reference's next
  ping's factor, `P(repeat or not | x_ref at that ping == x_i)` (`RefAux.next_x`,
  `next_obs`); it is common to every particle compatible with the reference's next state
  except at the trip's end (a reference at the end descends from particles there already
  and ones arriving), so it rarely matters, but it is exact. Statistics: each ping after the
  first counts towards `π_s` or `π_m` by whether the path moved; repeats carry no residual
  or outlier label. Likelihoods with repeats mix masses and densities, so the filters also
  return the part over **fresh** pings (`log_lik_fresh`), densities in feet under every
  model: the comparable held-out score.
- **Student-t errors** (`obs_nu`, fixed; `--obs-nu`): the non-outlier error is
  `σ · t_ν`, with the uniform outlier kept. Filter: the t density; the initial draw from
  `p(x_0 | y_0)` by the t's inverse CDF on `[0, L]` (bisection on `betainc`, by tails).
  Statistics: an exact Gibbs draw of each fresh ping's scale `λ ~ Gamma((ν + 1)/2,
  (ν + r²/σ²)/2)` given its residual, so σ² = Σ λ r² / n.
- **A prior on σ** (`Prior.sigma_weight`; `--sigma-prior-ft`, `--sigma-prior-weight`):
  `w` pseudo-pings with residual `σ₀` (an inverse-gamma prior on σ², a MAP-SAEM); the default
  is the old single pseudo-ping at 20 ft.

### E028's results (2026-11-14; `shp-4-55`, 60 training trips, N 200, 100 iterations, CPU)

- **σ didn't collapse in 100 iterations** at these settings: from 45 ft σ free rose to 138 ft;
  from 10 ft it rose to 41 and then fell (35 ft at 100, widest step 58,000 ft and growing: E024's
  path, slower than at N 1,000 / 150 trips). With held fixes from 10 ft σ settled at 79 ft.
- **Held fixes forecast worse** in every pairing (+20 to +60 ft CRPS; fresh-ping log-lik −0.07
  to −0.16), neutral with t errors. The repeats are a standing bus (the interval after a run of
  repeats is slow), but with σ at 80–140 ft the plain model's reading of each repeat as one more
  observation of the position sharpens the filtered position, and that helps. Off by default.
- **Student-t errors (ν 4):** fresh-ping log-lik −7.173 vs −7.210 (plain, same start), ε 0.011 →
  0.005, CRPS within ±6 ft. A small, clean gain.
- **A prior on σ at 30 ft (500 pseudo-pings) hurts:** σ 56–71 ft, CRPS +27 to +89 ft. So do σ
  held at 45 ft (plain-s45: +40 ft at 60 s against σ free). σ isn't GPS noise here; it absorbs
  the dynamics' misfit (the step spreads widen in every variant: E027).
- **Best fits** (plain or t, σ free): CRPS 322–328 / 774–776 / 1,123–1,126 / 1,295–1,301 ft at
  60 / 300 / 600 / 900 s, against E019's 309 / 774 / 1,126 / 1,312 and E023's baseline (paired:
  +16 to +22 ft at 60 s, −16 to −35 ft at 600–900 s); coverage 0.73–0.77.
- **Selecting fits:** validation likelihood and test CRPS disagree (σ held at 45: good
  likelihood, CRPS +40 ft); choose starts on validation CRPS (E019's criterion), likelihood
  second.

## Stops, dwells, holds and signals (E029; added 2026-11-14)

Literature-driven variants of how the model treats stops and signals, each an optional part that is
off by default and nests the plain model exactly. Experiment E029 compares them on real trips.

### Literature

The references were checked against OpenAlex (title, authors, venue, DOI). Perplexity was unavailable,
so this summary rests on the abstracts and on standard textbook results; the full texts were not
re-read.

- **What determines dwell time.** The main factors are passenger activity (boardings and
  alightings, with a fixed door-open/close part), lifts, low-floor buses, time of day and route type.
  This comes from TriMet's stop-level AVL/APC records (Dueker, Kimpel, Strathman & Callas 2004,
  *J. Public Transportation* 7(1), doi:10.5038/2375-0901.7.1.2) and from APC data with standees and
  service type (Rajbhandari, Chien & Daniel 2003, *TRR* 1841, doi:10.3141/1841-13). Articulated or
  low-floor buses and fare payment also matter (El-Geneidy & Vijayakumar 2011, *JPT* 14(3),
  doi:10.5038/2375-0901.14.3.4; Tirachini 2013, *TR-C*, doi:10.1016/j.trc.2011.11.007).
- **Stop-level dwell records are biased near intersections and at timepoints.** There a stop's
  "dwell" mixes in signal delay and holding. GPS trajectories around the stop separate them, and
  boarding effects are nonlinear (Glick & Figliozzi 2017, *TRR* 2647, doi:10.3141/2647-13). This is
  the "hold vs long dwell" confusion: at a timepoint, a long wait can be a hold or a long dwell.
- **Dwell distributions.** Distributions are right-skewed. Log-normal fits stop-level dwells well,
  though heavier-tailed forms (Wakeby) sometimes fit better (Rashidi & Ranjitkar 2013, *J. EASTS* 10,
  doi:10.11175/easts.10.1281). Our log-normal dwell is the usual choice.
- **Holding and schedule adherence.**
  - Operators hold at timepoints when early, and running times depend on schedule adherence and
    operator. Strathman et al. 2002 (*Transportation* 29, doi:10.1023/a:1015633408953) use Tri-Met's
    dispatch data for this, and Bertini & El-Geneidy 2004 (*J. Transp. Eng.* 130(1),
    doi:10.1061/(asce)0733-947x(2004)130:1(56)) model trip time from archived dispatch data, with
    timepoint holding.
  - Simulation studies of holding rules treat a hold as "depart no earlier than the scheduled time
    (or a threshold)" (Cats et al. 2011, *TRR* 2216, doi:10.3141/2216-06). That is our `p_hold` rule.
  - What the literature models is an earliness-dependent decision: holding happens only when early.
    It does not support a dwell law that changes with earliness beyond the hold itself, and nothing
    found quantifies "early buses dwell longer, apart from holding".
- **Acceleration and deceleration losses.**
  - A stop or a red costs more than the standing time. Control delay at signals is split into
    deceleration, stopped and acceleration delay, measured from GPS speed profiles (Quiroga & Bullock
    1999, *J. Transp. Eng.* 125(4), doi:10.1061/(asce)0733-947x(1999)125:4(271); Ko, Hunter &
    Guensler 2008, doi:10.1061/(asce)0733-947x(2008)134:8(338)).
  - For buses, the stopping delay (deceleration plus acceleration) is several seconds and depends on
    grade: −4 to +11 s of marginal effect (Furth & SanClemente 2006, *TRR* 1971,
    doi:10.3141/1971-10).
  - TCQSM (3rd ed., TCRP Report 165, 2013, doi:10.17226/24766) budgets this lost time separately
    from dwell. The textbook figure is ~(v/2)(1/a + 1/d): about 11 s at 30 mph with 4 ft/s², from
    typical bus acceleration of 3–5 ft/s².
- **Signals.**
  - Webster's (1958) delay formula, and the HCM's uniform-delay and progression terms, treat the
    delay of a random arrival at a fixed-time signal as roughly uniform over the red. Our `W | R ~
    U(0, R)` is that, with a per-cycle `R` for actuated signals.
  - Coordination (green waves) makes arrivals at consecutive signals correlated. TRANSYT models
    platoons moving between them (Robertson 1969); Hillier & Rothery (1967, *Transp. Sci.* 1(2),
    doi:10.1287/trsc.1.2.81) measured how platoons couple neighbouring signals.
  - Delay at a light depends on stop placement (near or far side) and traffic: Gu, Gayah, Cassidy &
    Saade 2014, *TR-B*, doi:10.1016/j.trb.2014.06.001; Feng, Figliozzi & Bertini 2015, *Public
    Transport* 7(3), doi:10.1007/s12469-015-0105-8.
  - Queue length can be estimated from vehicle travel times (Ban, Hao & Sun 2011, *TR-C*,
    doi:10.1016/j.trc.2011.01.002). A bus's arrival at the stop line splits into travel to the back
    of the queue, the wait, and discharge (Bie, Wang & Qi 2011, *J. Transp. Eng.*,
    doi:10.1061/(asce)te.1943-5436.0000310). That is our `Q` short of the light.
- **Trajectory and arrival prediction models.**
  - Kalman filters on AVL data: Cathey & Dailey 2003, *TR-C*, doi:10.1016/s0968-090x(03)00023-8.
  - A particle filter with a mesoscopic traffic model: Hans, Chiabaut, Leclercq & Bertini 2015,
    *TR-C*, doi:10.1016/j.trc.2015.10.017.
  - Autoregressive running times with driver and bus heterogeneity: Mishalani, McCord & Forman
    2008, doi:10.1007/978-3-540-73312-6_15. This is E027's per-trip speed.
  - As far as we found, none of them models acceleration explicitly at the 1 s scale. They work on
    link travel times plus dwell.

What this suggests for our model:

1. **An acceleration loss after a standstill** is physically real and of the order of a dwell. Our
   model gives the bus the segment's cruise speed law from its first moving second after a dwell, a
   red or a queue. So the lost time has to hide in longer dwells, waits and queues, and the slow
   seconds widen the segment's step spread.
2. **The hold** is already the literature's rule. The open question is whether early arrivals
   differ in more than the hold (the user's "dwell that depends on being early").
3. **Signal coordination** (a per-light phase, correlated reds) would need the cycle position in the
   state, carried between lights. That breaks the lazy stopping hazard and the semi-Markov ancestor
   weights (a reference's red at light `i + 1` would then depend on its phase at light `i`). Not
   attempted: it is not tractable exactly within this design.

### Data checks before choosing (scratch, `shp-4-55`, E019's 552 training trips)

- **Where buses wait at stops.** Consecutive pings less than 8 ft apart within 150 ft of a stop
  (1,167 pairs) sit a median **0.0 ft** from the stop (quartiles −0.1 to +1.9 ft): the AVL snaps a
  stopped bus to the stop. At a few stops there is a second fixed point 20–90 ft away (stop 2:
  −54 ft, stop 14: −93 ft, stop 26: +66 ft), a mixture, not a shift.
  - So a **per-stop stop position δ_j is not supported**: most stops' median offset is 0. The "~40 ft
    off" of the deferred list was the mean of |offset| over that mixture.
  - **Not implemented.** If it matters, it would be a per-stop two-point mixture in the observation
    model.
- **Where buses wait at lights.** Stationary pairs within 400 ft before a light sit a median 212 ft
  short (quartiles 89–308 ft), as before (E5). `Q` covers this.
- **Holds.** 245 departures from timepoint stops where the bus had been near the stop:
  - in only 4% did the bus leave entirely before the scheduled time;
  - in 19% the ping interval spanning the departure contains the scheduled time;
  - the mid-interval time is a median 60 s after it, with a mode 0–30 s after it.
  - So deterministic holds to the scheduled second are close enough. A fuzzy hold would gain little.

### Variants implemented (`ParticleParams`; off by default)

- **A. Acceleration from standstill** (`accel_log_factor`, `K` values; `--accel-steps K`).
  - The `a`-th moving step after the bus last stood still, `a = 0 … K − 1`, draws `log D ~
    Normal(mu_s + acc_a, sigma_s)`. A standstill is leaving any episode (dwell, hold, red, start) or
    resuming from the queue. Later steps use the segment's own law. All `acc_a = 0` is the plain
    model draw for draw.
  - *Choices:* the factors are global (shared by every segment); they multiply the segment's speed
    (so they nest the plain model); the same factors apply after every kind of standstill.
    Deceleration is not modelled separately: the step that reaches the element is censored anyway.
  - *State:* a `MOVE` bus in the zone carries the step it started moving in as `entry` (else −1).
    It keeps it only while its next step is still in the zone, so the state stays Markov and needs no
    new field.
  - *Exactness:*
    - The simulator defines it.
    - The JAX step adds `acc[t − entry]` to the step's log mean.
    - Ancestor weights use the particle's step law (after a departure or a queue exit, `a = 0`), and a
      reference that ends the step moving is compatible only with particles that would carry the
      same `entry`.
    - Statistics keep zone steps per (segment, a), with censored and unresolved ones drawn around
      `mu_s + acc_a`.
    - The M-step fits `mu_s`, `sigma_s` and `acc` jointly by alternating closed forms (coordinate
      ascent to convergence; one pseudo-observation of each factor at 0).
    - Forecasts use the same step.
  - *Starting values:* `accel_start_factors(K, 4 ft/s², 30 ft/s)` is a constant-acceleration
    profile, `log min(1, 4(a + ½)/30)`.
  - **The factors are only weakly identified.** On simulated trips with pings every 5–10 s and
    σ 10 ft, SAEM from neutral factors stops well short of the truth: the missing delay goes into
    longer dwells (factors 0.5–0.75 against a truth of 0.08–0.85). From a constant-acceleration start
    the factors barely move. From the truth they stay near it, wandering along a flat ridge. The
    sampler is exact (Geweke), and so are the statistics (M-step on true paths). The likelihood
    barely separates "accelerate slowly" from "dwell a few seconds longer". Real 30 s pings will
    identify the factors even less, so real fits start at the physical profile and the factors are
    largely an assumption.
- **C. Early-aware stops** (`p_stop_early`, `dwell_mu_early`, `dwell_sigma_early`; `--early-dwell`).
  - A bus that reaches a stop before its scheduled departure dwells with `p_stop_early` and the early
    log-normal. A late one uses the plain parameters. The hold is unchanged. Early equal to late is
    the plain model draw for draw.
  - *Exactness:*
    - The simulator and the crossing pass use the early P(dwell) when `t < scheduled`.
    - `_log_departure` uses the early dwell tables for an episode whose entry step is before the
      scheduled departure (plain and with a hold).
    - Ancestor weights' pass probabilities use `1 − p_stop_early` for early passes.
    - Gibbs draws of a dwell's whole seconds use the early table.
    - The M-step is closed form per (stop, early/late), with one pseudo-observation each.
- **Not implemented:** B, the per-stop stop position (the data don't support it, above), and D,
  signal coordination (not tractable exactly, above).

### Tests (`tests/test_particle_stops.py`, 8 tests, ~55 s)

| test | checks | against |
|---|---|---|
| `test_neutral_variants_are_the_plain_model` | neutral parts give identical simulator paths and filter steps; old files load the parts off | the plain model |
| `test_simulator_matches_spec_variants` | log-steps per (segment, a) and after the zone; the zone in the state; P(dwell) and dwell law early / late | the spec |
| `test_step_matches_simulator_variants` | positions, modes, kinds, red served (two starts); the zone's share by `a` | the simulator; **power:** a step without the factors, or with late dwells for everyone, fails |
| `test_departure_probabilities_early` | `_log_departure` for early / late dwells, with and without a hold | Monte Carlo episodes |
| `test_ancestor_weights_match_step_variants` | `log_ancestor` ratios: departing, resuming, in-zone, leaving-the-zone and cruising particles; references just started, in the zone, cruising, dwelling early, red | Monte Carlo transitions of `step`; **power:** weights blind to the zone, or with the late P(dwell) for early passes, fail |
| `test_pgas_geweke_variants` | Geweke's joint test with both parts (9 summaries incl. distance in the first 3 s after a standstill, zone steps, early dwells) | the prior |
| `test_m_step_on_true_paths` | factors, segment laws, early / late dwells from 1,500 true paths | the truth |
| `test_saem_on_variants` | SAEM from neutral values: early dwells recovered, factors fall below 1; from the truth: stays | the truth (see "weakly identified") |

### Results on real trips (E029, `shp-4-55`, E027's protocol, σ held at 45 ft)

Details are in notebook/experiments/E029-particle-stops-signals/README.md.

- **Seeds.** Two sampler seeds of the same plain model differ by 0.33 per observation of test
  log-likelihood and 28 ft CRPS at 60 s. Single-chain comparisons of variants are not evidence.
  Validation log-likelihood tracks test (r = 0.99 over 12 runs).
- **Acceleration from standstill (A).**
  - From the 4 ft/s² start the factors fall to 0.05, 0.14, 0.23, 0.33, 0.40, 0.51, 0.65 and 0.72,
    about 2–3 ft/s². From factors of 1 they stop at a flatter 0.5–0.8.
  - Delay moves from dwells, reds and queues into departures: P(stop) 0.42 → 0.30, P(red) 0.5 → 0.3,
    and queue entry down a third.
  - The 90th percentile of the step spread falls from 0.74 to 0.67. The widest-step tails are
    unchanged.
  - Against the plain model of the same seed: log-likelihood +0.06 to +0.18 on 3 of 4 runs and a tie
    on the 4th; CRPS 0 to −47 ft at 60 s and −15 ft at 300 s, mostly from origins standing at lights;
    nothing at 10–15 min.
  - **Worth keeping**, with the physical start.
- **Early-aware stops (C).**
  - Reproducible at route 4's main timepoint (stop 20): early arrivals stop 63–88% of the time for
    ~70–76 s, late ones 2–3%. The plain model calls that a 450 s "dwell" on one seed.
  - Elsewhere early and late are alike.
  - No consistent score change, and worse combined with A.
  - Not recommended as is. A timepoint-only "hold plus slack" would be the targeted version.

## Tests (`tests/test_particle.py`, 21 tests; `tests/test_particle_network.py`, 10)
### The speed law: literature, variants and tests (E030, added 2026-11-14)

**Why.** With σ held at 45 ft (E026's fix for the σ → 0 collapse), real fits still widen some
segments' one-second step spread σ_s to ~1–1.2 (1e-6 step tails of thousands of feet). The
diagnosis (2026-11-13): between consecutive pings with no element in between, real 30-s mean
speeds on the same 2,000 ft stretch have a CV of ~0.25, while iid log-normal steps at σ_s 0.4
give ~0.08 (CV(D) / √30). The only way the plain model can spread 30-s displacements that far
is wider steps (or more queueing), so EM pushes σ_s up. Two other agents' experiments cover a
per-trip speed factor and an AR(1) latent log-speed (E027); this one covers the speed law
itself, its regularisation, and systematic speed effects.

**Literature** (references verified in OpenAlex, 2026-11-14):

- *Link travel-time distributions are mixtures of traffic states.* Guo, Rakha & Park (2010,
  "Multistate model for travel time reliability", TRR 2188, doi:10.3141/2188-06) fit travel
  times as a mixture of components, one per traffic state (congested / uncongested), with the
  state probabilities varying with time of day; it fits much better than single-mode
  (normal, log-normal) models. Woodard, Nogin, Koch, Racz, Goldszmidt & Horvitz (2017,
  "Predicting travel time reliability using mobile phone GPS data", TR-C 75:30–44,
  doi:10.1016/j.trc.2016.10.011) model each trip's log travel time on each link as a trip
  effect (shared over the trip's links) plus a link-level congestion state that follows a
  Markov chain along the trip's links, each state with its own log-speed mean and variance:
  overdispersion comes from the states and the trip effect, not from wide per-link spreads.
  Ma, Koutsopoulos, Ferreira & Mesbah (2017, TR-C, doi:10.1016/j.trc.2016.11.008) build bus
  trip travel-time distributions from a Markov chain over link states for the same reason
  (correlated consecutive links). For buses, Mazloumi, Currie & Rose (2010, J. Transp. Eng.,
  doi:10.1061/(asce)te.1943-5436.0000126) find travel-time distributions and their spread
  depend on time of day and day of week (narrower, near-normal, in peaks; skewed, log-normal
  off-peak).
- *Hidden congestion state per link from sparse probes.* Herring, Hofleitner, Abbeel & Bayen
  (2010, ITSC, doi:10.1109/itsc.2010.5624994) give each arterial link a discrete hidden
  congestion state (a coupled HMM over neighbouring links) with a state-dependent travel-time
  law, learned by EM from probe vehicles reporting about once a minute; Hofleitner, Herring,
  Abbeel & Bayen (2012, IEEE T-ITS 13(4):1679–1693, doi:10.1109/tits.2012.2200474) replace the
  per-state law by one from hydrodynamic theory (free-flow plus signal and queue delay within
  a link) in a dynamic Bayesian network, and stress that minute-level probes don't say where
  in a link the delay happened. Hunter, Herring, Abbeel & Bayen (2009, "Path and travel time
  inference from GPS probe vehicle data", NIPS workshop) allocate travel time between sparse
  GPS points over links.
- *Allocating travel time between sparse probes; covariates.* Jenelius & Koutsopoulos (2013,
  TR-B 53:64–81, doi:10.1016/j.trb.2013.03.008) regress link travel times on link attributes
  and time-of-day / weekday terms with correlation between consecutive links, fitted to the
  travel times between low-frequency probe reports (also 2015, TR-B,
  doi:10.1016/j.trb.2014.10.008, on sampling by time or space). Westgate, Woodard, Matteson &
  Henderson (2013, AOAS 7(2):1139–1161, doi:10.1214/13-aoas626) estimate log-normal road-segment
  travel times for ambulances with the paths and segment times as latent data (Bayesian data
  augmentation, MCMC: the closest relative of our PGAS-SAEM); their 2016 EJOR paper
  (doi:10.1016/j.ejor.2016.01.004) scales it to a large network by sharing parameters.
- *Kinematic models* bound acceleration: speed is a state that changes smoothly
  (e.g. the intelligent driver model, Treiber, Hennecke & Helbing 2000, PRE 62:1805,
  doi:10.1103/physreve.62.1805). In our setting that is a latent speed state per particle,
  which E027's AR(1) log-speed is the stochastic version of.
- *Keeping variances in check in EM.* Maximum-likelihood EM for normal mixtures degenerates
  (a variance to 0 or a component taking over); a conjugate (normal-inverse-gamma) prior and
  MAP-EM avoid it at negligible cost (Fraley & Raftery 2007, J. Classif.,
  doi:10.1007/s00357-007-0004-5). SAEM maximises a penalised likelihood just as well: the prior
  enters the M-step (Delyon, Lavielle & Moulines 1999, Ann. Stat., doi:10.1214/aos/1018031103).
  For variance parameters in hierarchical models see Gelman (2006, Bayesian Analysis,
  doi:10.1214/06-ba117a); for shrinking many related estimates to a shared value with the
  strength estimated from their spread (empirical Bayes), Efron & Morris (1975, JASA,
  doi:10.1080/01621459.1975.10479864).

**What we took from it.** (1) Overdispersion of link speeds is usually modelled with a latent
state that persists over a link (a congestion regime, Markov along the links) and a trip
effect, not a wider per-second spread; the trip effect is E027's, so here a **regime per
segment visit**. Independent per visit (not Markov along segments, as Woodard has) is the
simplest version; a Markov chain over consecutive segments is the natural next step if the
regimes help. (2) **Time of day** shifts link speeds (and the grid model's E020 found 6–9% of
CRPS at 10 min in it). (3) A **conjugate prior with empirical-Bayes strength** is the standard
fix for variance degeneracy in EM, and the cheapest.

**Variants** (each optional, off by default; the plain model is exactly the one before:
`ParticleParams.tod_offset = regime_p = None`, no extra random numbers drawn in the simulator or
the filters, the same keys):

- **(a) Hierarchical shrinkage of the step laws** (`stats.SpeedPrior`,
  `particle_study.py --shrink-steps eb`): `(μ_s, σ_s²) ~ Normal-scaled-inverse-χ²(m0, κ0, ν0, s0²)`
  shared by the segments. Each M-step estimates the hyperparameters by maximising the
  segments' conjugate marginal likelihood (closed form in each segment's count, mean and sum of
  squared deviations; Nelder–Mead over four numbers), then sets each segment to its posterior
  mode (MAP). `--shrink-nu0` / `--shrink-kappa0` fix the strengths instead. Only the M-step
  changes, so it is exact by construction.
- **(b) A regime per segment visit** (`ParticleParams.regime_p`, `regime_shift`;
  `--regimes`): regime `c ∈ {free, slow}`, slow with probability `regime_p[s]`, drawn when the
  trip starts for the speed segment it is on and whenever a step ends on another speed segment
  than it started on (`simulate.law_of`); it lasts for the visit, through queues, a wait for a
  red (still the approach's segment) and a dwell (drawn on arrival, for the segment after the
  stop); set to 0 when the trip ends. A moving step is `log D ~ N(μ_s + c Δ, σ_s)` with one
  shared shift Δ (choice beyond the brief: one Δ for all segments, the simplest; per-segment
  slow laws would double the speed parameters with ~60 visits per segment). The regime is part
  of the particle (`State.regime`), so: the step's mean uses it; `_finish` draws a new one when
  the speed segment changed; the **ancestor weights** (`_regime_terms`) require a reference
  whose step stays on the particle's speed segment (waiting, queued, moving, or stopping for a
  red there) to have the particle's regime, and give a reference that ended on another segment
  its fresh draw's probability `P(c_ref)` of that segment, which differs between particles on
  different segments and so can't be dropped; at the trip's end the regime is 0 for everyone.
  Statistics: each step's sums by (segment, regime), each draw counted per segment (the first
  state, and every step that changes segment); the M-step for (μ, Δ) given σ solves the normal
  equations, then σ in closed form, a few rounds (`_step_law_mstep`), `regime_p` = slow draws /
  draws with one pseudo-count at 0.2, Δ with one pseudo-observation at log 0.5 (sd 0.5).
- **(c) Time-of-day offsets** (`ParticleParams.tod_offset`, `--tod-offsets`): each second's
  mean log step adds `tod_offset[h]`, `h` the bin of the clock time at the end of the step
  (local 0–7, 7–9, 9–12, 12–15, 15–18, 18–24 h; weekdays and weekends separately: 12 offsets,
  shared by every segment, as E020's global curve). A trip's time code (`data.tod_code`: local
  seconds after midnight at its step 0, plus a day on weekends) rides in the trip data's last
  column (`ParticleModel.sched_elements`) and in `TripBatch.tod` / `FilterBatch.tod`. Offsets are
  trip-level data, common to all particles, so ancestor weights only use them in the step
  density (at `t + 1`'s bin). M-step jointly with μ and Δ (normal equations), each offset with a
  N(0, 0.3) pseudo-observation (bins with no steps stay at 0; the level of the offsets trades off
  against the segments' means through these weak priors, so compare offsets with each other).
- (d) A kinematic speed state (bounded acceleration) is E027's AR(1) log-speed in spirit, so it
  was not done here.

**Tests** (`tests/test_particle_speedlaw.py`, 10 tests, ~2 min): the simulator against the spec
(step laws by segment × regime × time bin, regime draws per visit, the regime lasting the visit,
0 at the end; with the parts off, the same draws as before); the step against the simulator in
distribution (positions overall and by regime, modes, P(slow), from a hold and from part-way
along a light's approach, across a time-bin edge); `log_ancestor` against Monte Carlo one-step
transitions of `step` for 15 particle states × 6 references in both regimes, on and off the
reference's segment, across a time-bin edge, with **power checks**: dropping the fresh draw's
probability fails (4 ratio checks off), letting a same-segment reference take any regime fails
(12 "unseen but weighted"); Geweke's joint test of PGAS with regimes and offsets (600 chains ×
10 sweeps, the plain summaries plus four regime summaries); the joint M-step reaches a stationary
point of the penalised complete-data likelihood; the shrinkage recovers known hyperparameters
and pulls a 3-step segment to the shared spread; SAEM recovers time-of-day offsets; and the
regression: on trips with a regime mixture (40% of visits at 40% speed), started at the truth,
the plain model drifts (in simulation through the queue: entry ×3+, exit down; σ_s barely moves),
the regime model stays at the truth, and from uninformed values finds Δ and P(slow).

**Results (E030).** See the notebook entry for the tables. In short: the step spreads widen in
every variant; time-of-day offsets are the one gain beyond the chain's own spread (CRPS at 10 /
15 min −3.5 to −6.5% / −6 to −8%, weekday afternoons and evenings slowest); regimes are fitted
as rare crawls (P(slow) ~0.05 at a third of the speed), not as a fast / slow mixture; empirical
Bayes inside SAEM pools every segment's spread (the imputed statistics inherit the start's
homogeneity, so ν0 → ∞). The widest tails come from element artefacts (segment 44 of
`shp-4-55`: two OSM signals 412 ft apart that the fits jump through), so the next step is to
look at what the wide steps explain on those segments, not more speed-law structure.

A finding from writing the regression test: in simulation the plain model absorbs regime-type
overdispersion with **queueing**, not with σ_s, and σ_s moves slowly from wherever it starts
(an EM ridge between σ_s and frequent short queue stops). On real data σ_s grows instead, so
the real overdispersion is not only between segment visits (see E030's results).

## Tests (`tests/test_particle.py`, 21 tests; `tests/test_particle_network.py`, 12; `tests/test_particle_speedlaw.py`, 10: "The speed law" above)

| test | checks | against |
|---|---|---|
| `test_simulator_matches_spec` | frequencies of red / dwell / hold, `log R`, `W / R`, the wait pmf, `Q` and clipping, one decision per light, the hold rule, queue rates, log-normal steps | the spec (closed forms, `tables.light_pmf`) |
| `test_step_matches_simulator` (2 starts) | positions overall and of red waits, red served, modes and episode kinds after 8–70 steps (4,000 lanes vs 3,000 paths) | the exact simulator |
| `test_departure_probabilities` | `_log_departure` for every episode kind, plain and censored | Monte Carlo episodes from the spec |
| `test_light_stopping_hazard` | a crossing pass's stop probability and stop point, and `_log_approach_survival` | explicit draws of red and `Q` |
| `test_ancestor_weights_match_step` | `log_ancestor` ratios for 10 particle states × 6 references | Monte Carlo one-step transitions of `step`; **power:** dropping `1 / S(x)` and equal weights both fail |
| `test_crossing_cap` | the cap on packed elements; the step there; overflow flagged and raised | the exact simulator |
| `test_discrete_batch_matches_make_batch` | the grid trips' batch | `model.data.make_batch` |
| `test_bootstrap_likelihood_unbiased_on_discrete_chain` | the bootstrap estimate on the likelihood scale | the exact forward algorithm |
| `test_pgas_keeps_the_exact_posterior` | 2,000 chains started at exact posterior draws, N = 3, 3 sweeps | forward filtering, backward sampling; **power:** equal weights fail |
| `test_pgas_matches_forward_backward` | 48 chains × 70 sweeps: P(waited at the light), the cell mid-trip | forward–backward marginals |
| `test_pgas_geweke` | Geweke's joint test, 800 chains × 12 sweeps, 13 summaries including path dynamics | the prior (forward simulation); **power:** equal weights fail |
| `test_pgas_is_calibrated` | SBC ranks of 4 path summaries, 150 trips | uniform |
| `test_paths_and_reference_departures` | traced-back paths never go back (with / without reference, sharded); the reference's episode departures | `simulate.episode_departures` |
| `test_bootstrap_likelihood_does_not_depend_on_particles` | likelihood-scale means with N = 32 and 1,024 | each other (both unbiased) |
| `test_saem_recovers_parameters` | 40 tiny trips, N = 30, 40 iterations: σ, effective speed, dwells, red waits, `p_hold`, `Q`, `s_Q` | the truth |
| `test_saem_on_discrete_chain_reaches_mle` | SAEM with the grid chain's M-step (needs torch for the MLE) | the L-BFGS MLE's likelihood |
| `test_forecasts_are_calibrated_at_the_truth` | randomised PIT at horizons 0–60 s; ragged per-origin steps ahead | uniform; fixed horizons |
| `test_real_trip_preparation_follows_the_grid_model` | `trimmed_like`, `split_trips` | `trim_terminal_waits`, `fit_shape.py`'s split |
| `test_particle_study_runs` | `particle_study.py recovery` end to end on 2 host devices, with provenance | – |

`tests/test_particle_obs.py` (E028's observation parts, 7 tests, ~2.5 min):

| test | checks | against |
|---|---|---|
| `test_observe_matches_spec` | off: `observe` draw for draw the plain model's; repeat rates when still / moved; t errors' quantiles | the spec, scipy |
| `test_log_obs_and_initial_draw` | `log_obs` for normal / t × held / not × still / moved × repeat / fresh; `after_ping`; the t's initial draw | numpy / scipy densities; a numerical CDF of `p(x_0 \| y_0)` |
| `test_bootstrap_likelihood_matches_direct_estimate` | the filter's likelihood with held fixes and t errors (3 trips with repeats) | lanes simulated without resampling, weighed by numpy observation densities with "still" from the path; **power:** never resetting `still` fails |
| `test_pgas_geweke_with_held_fixes` | Geweke's joint test with summaries of the path and of repeats on still / moving stretches | the prior joint |
| `test_held_fix_ancestor_factor` | the held-fix factor where it isn't common to the compatible particles (a reference at the trip's end) | the definition; **power:** weights without the factor fail (Geweke's test doesn't: the factor is common elsewhere) |
| `test_saem_recovers_observation_parts` | σ, π_s, π_m with held fixes; σ under t errors (ν 3) | the truth |
| `test_sigma_prior_m_step` | the σ prior's pseudo-observations; held fixes on only with their statistics; ν carried | closed forms |
**Persistent speed (`tests/test_particle_speed.py`, 12 tests, E027):** the simulator against
the spec (u, z's AR(1), shifted log steps); the step against the simulator for each variant, and
the plain step against a variant's simulator (power); `log_ancestor` against Monte Carlo
transitions binned in `x` and `z` (power: no AR(1) density, the move weighed with the old `z`,
equal weights; a particle with another `u` must get weight 0); Geweke's joint test with the
Gibbs blocks for `u` and `z` (power: no AR(1) density without FFBS, `u` from its prior, FFBS at
twice the sd); the AR(1) M-step against a grid; SAEM recovery of τ_u and of ρ, τ_z on a mile;
forecasts calibrated at the truth.

The torch-era comparisons (JAX step, hazards and ancestor weights against torch to float
precision, the two SAEM backends against each other) were replaced by these independent
references. **Power checks, re-run 2026-11-12 after the cleanup:** equal ancestor weights
fail the exact-invariance test (discrete chain) and Geweke's test (particle model); dropping
the `1 / S(x)` factor fails `test_ancestor_weights_match_step` (Geweke's test and SBC don't
see it: it only matters when several particles are within one step of the reference). The
whole file takes ~105 s on CPU (20 s of it the script's end-to-end run) (`JAX_PLATFORMS=cpu`, 16 cores); about half is compiling.

**Before / after the cleanup** (2026-11-12). The same trips and sampler seeds, PGAS-SAEM
before with the JAX backend of the torch-dependent code, after with this package: the
filters are the same code and keys, the statistics moved from torch to numpy (so the Gibbs
draws use another generator). The truth's held-out log-likelihood is identical to the last
digit (−4.66578 tiny, −6.03530 study: the filters are unchanged); `ParticleModel.build`
equals the old `from_torch` model leaf for leaf (the episode tables to ≤ 2 × 10⁻¹⁴ absolute,
torch's and XLA's `ndtr` rounding); on identical paths the numpy statistics equal torch's in
every deterministic count and agree in distribution in every drawn sum (60 draws each, max
|z| ≈ 2 over ~100 entries). The fits (mean ± sd over sampler seeds):

| | tiny (40 trips, N 30, 40 iter.; 6 seeds) before | after | study seed 0 (2 mi, 40 trips, N 100, 150 iter.; 3 seeds) before | after |
|---|---|---|---|---|
| σ, ft (truth 10 / 20) | 10.13 ± 0.23 | 10.20 ± 0.15 | 19.79 ± 0.05 | 19.72 ± 0.21 |
| effective speed RMSE, mph | 0.50 ± 0.15 | 0.59 ± 0.22 | 2.50 ± 0.44 | 1.73 ± 0.74 |
| p_hold RMSE | 0.076 ± 0.026 | 0.091 ± 0.032 | 0.057 ± 0.012 | 0.062 ± 0.006 |
| mean red wait RMSE, s | 2.8 ± 2.5 | 6.0 ± 3.1 | 3.53 ± 0.08 | 3.69 ± 0.11 |
| mean dwell RMSE, s | 1.65 ± 0.80 | 1.72 ± 0.96 | 7.1 ± 0.6 | 5.8 ± 0.7 |
| median Q RMSE, ft | 34 ± 6 | 31 ± 8 | 31 ± 1 | 27 ± 9 |
| P(stop) RMSE | 0.100 ± 0.019 | 0.120 ± 0.048 | 0.246 ± 0.017 | 0.170 ± 0.024 |
| held-out log-lik per obs. (truth −4.666 / −6.035) | −4.730 ± 0.010 | −4.734 ± 0.010 | −6.115 ± 0.013 | −6.100 ± 0.012 |
| seconds per fit | 7.8 | 8.1 | 157 | 157 |

All within Monte Carlo error of short chains (5 of 30 compared quantities at |z| > 2 with
3–6 seeds per arm, both directions; the study's P(stop) and dwell came out better after).

## Benchmarks (2026-11-12, the JAX port before the cleanup)

The filters are the same code now (only the host-side statistics moved from torch to numpy,
at a similar cost), so these stand. The torch columns are history.

`particle_jax_bench.py table --shards 8 --iters 6` (now `particle_bench.py table`) on this machine (shared: two other
jobs used ~24 of its 112 cores), pinned to 8 cores (`taskset -c 16-23`). torch: 1 thread
(E2: more threads don't help it). JAX: `rbg` keys, compaction on, `skip_idle` on; "1 dev" is
one CPU device (XLA's intra-op threading off), "8 dev" splits the trips over 8 host
devices (`--xla_force_host_platform_device_count=8`, one thread each). s / iteration is the
median of 5 steady-state SAEM iterations (filter + statistics + M-step); "first" is the
first iteration including the bootstrap filter and compiling both programs (torch: no
compiling). Peak memory is the process's resident set. Simulated trips of `study.py`,
seed 0, uninformed start.

| route | trips | N | lanes | steps | torch s/iter | JAX 1 dev s/iter (first) | JAX 8 dev s/iter (first) | speedup 1 dev / 8 dev | peak MB torch / JAX 1 / JAX 8 |
|---|---|---|---|---|---|---|---|---|---|
| 2 mi | 40 | 100 | 4,000 | 962 | 2.24 | 1.01 (9.4) | **0.20** (10.0) | 2.2× / **11.3×** | 833 / 1,147 / 1,225 |
| 2 mi | 160 | 100 | 16,000 | 968 | 4.49 | 2.60 (12.7) | 0.92 (12.0) | 1.7× / 4.9× | 1,152 / 1,466 / 1,533 |
| 2 mi | 320 | 100 | 32,000 | 968 | 6.82 | 5.87 (17.6) | 1.38 (14.8) | 1.2× / 4.9× | 1,603 / 1,876 / 1,949 |
| 8 mi | 40 | 100 | 4,000 | 3,790 | 10.60 | 4.51 (18.7) | **0.75** (14.3) | 2.4× / **14.2×** | 1,182 / 1,512 / 1,594 |
| 2 mi | 40 | 1,000 | 40,000 | 962 | 7.51 | 4.84 (16.9) | 1.50 (13.1) | 1.5× / 5.0× | 1,745 / 1,997 / 2,100 |

- The JAX iteration is almost all filter: the statistics, their Gibbs draws and the M-step
  (torch / numpy) take 0.01–0.14 s.
- **Compile time** is 9–18 s per fit (two programs: the bootstrap filter and the
  conditional one), paid once; a 400-iteration fit amortises it.
- **One core:** JAX is 1.2–2.4× faster than torch. Its cost is per-lane arithmetic
  (~110–180 ns per lane-step: RNG ~30, the departure hazard and queue ~50, the first
  crossing pass ~60–100), so it grows with lanes, while torch's per-step overhead is
  amortised over more lanes. Torch is also slower than in E2 (2.2 vs 1.4 s at 40 trips): the
  queue-position hazard runs for every lane on a light's approach, and the machine is shared.
- **Eight devices:** 5–14× faster than torch. Small batches with long trips gain most (per-step
  overhead dominates torch). The scaling from 1 to 8 devices is 2.8–6× rather than 8× on
  this shared machine (memory bandwidth and other jobs on the same cores); on an idle
  machine it should be closer to linear, since the shards share nothing.
- **Memory** is ~0.3 GB above torch: the paths are kept for every lane and step (24 bytes per
  lane-step: `x` float64 + four int32), plus XLA's working set.
- A torch run can also use the other 7 cores by running 8 fits at once (as
  `run_particle_study.sh` does); the JAX gain per *fit* is what's new.

### A whole fit: JAX against torch (seed 0, 40 trips, N = 100, 400 iterations)

`particle_jax_bench.py fit --backend jax --shards 7` and `--backend torch` (removed), run at the same
time (7 + 1 cores). This is E1/E3's setup for seed 0, but on the current model: the
simulator now draws a queue position for each red, so the trips and the truth's queue
parameters differ from particle-model.md's E1 tables. Both fits are therefore compared on
the same trips here. Held-out log-likelihood per observation: 20 held-out trips, JAX
bootstrap filter with 2,000 particles, mean ± sd over 5 runs, for both fits.

| | torch | JAX | E1/E3 seed 0 (pre-queue model, torch) |
|---|---|---|---|
| wall clock, 400 iterations | 896 s (2.24 s/iter) | **101 s** (0.25 s/iter incl. compiling) | (1.43 s/iter) |
| moving speed RMSE, mph | 4.25 | 3.85 | 3.8 |
| moving speed, length-weighted | 3.73 | 3.27 | 3.9 |
| effective speed, length-weighted | 2.75 | 1.81 | 1.6 |
| step sd (log) | 0.116 | 0.107 | 0.12 |
| queue entry a | 0.080 | 0.077 | 0.12 |
| queue exit r | 0.083 | 0.095 | 0.14 |
| P(red) | 0.101 | 0.107 | 0.096 |
| median red time, s | 7.1 | 7.8 | 11.2 |
| mean red wait, s | 3.7 | 4.1 | 5.6 |
| τ | 0.019 | 0.016 | 0.041 |
| median queue position, ft | 27.3 | 25.5 | – |
| s_Q | 0.015 | 0.026 | – |
| P(stop) | 0.24 | 0.21 | 0.14 |
| mean dwell, s | 7.4 | 6.6 | 3.9 |
| p_hold | 0.061 | 0.053 | 0.113 |
| light delay, s | 3.7 | 3.6 | 5.1 |
| stop delay, s | 2.3 | 2.1 | 2.8 |
| σ, ft | 0.32 | 0.29 | 0.26 |
| ε | 0.001 | 0.002 | 0.001 |
| held-out log-lik, fit | −6.096 ± 0.017 | −6.090 ± 0.010 | −6.137 ± 0.017 |
| held-out log-lik, truth | −6.038 ± 0.007 | −6.042 ± 0.023 | −6.028 ± 0.008 |

The two backends give fits of the same quality (no RMSE differs beyond what one chain's
Monte Carlo variation gives; held-out log-likelihoods are equal within their sd, 0.05–0.06
below the truth). The JAX fit took 8.9× less wall clock.

### GPU (one H100 80 GB)

Installed as a separate extra, `gpu = ["jax[cuda13]>=0.12.0.1; platform_machine == 'x86_64' and
sys_platform == 'linux'"]` (`uv sync --extra model --extra gpu --inexact`). It added
`jax-cuda13-plugin`/`pjrt` (21 MB) and `nvidia-cuda-nvcc`/`nvvm`/`crt` (~150 MB), reusing
torch's CUDA 13 wheels; the bundled `ptxas` 13.5 works with the 13.0 driver. JAX saw exactly
one GPU (`CUDA_VISIBLE_DEVICES=6`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`).

- **Tests:** `JAX_PLATFORMS=cuda uv run pytest tests/test_particle_jax.py`: **13 passed**
  (148 s; compiling is slower than on CPU; the comparisons with torch run torch on the CPU).
- **Benchmarks:** `particle_jax_bench.py iteration --device gpu --iters 6` (now `particle_bench.py`). JAX on the GPU
  uses the plain masked step (`compact=False, skip_idle=False`), with the statistics and
  M-step on the CPU; torch runs entirely on the GPU. Seconds per SAEM iteration
  (steady-state median), peak GPU memory, and against the CPU table above:

| size | lanes | torch CPU 1 thread | torch GPU (peak GPU MB) | JAX 8 CPU devices | JAX GPU (peak GPU MB) | JAX GPU ms/step (filter) | JAX GPU vs 8 CPU devices | JAX GPU vs torch CPU |
|---|---|---|---|---|---|---|---|---|
| 2 mi, 40 trips, N 100 | 4k | 2.24 | 6.18 (111) | **0.20** | 0.25 (132) | 0.23 | 0.8× | 8.9× |
| 2 mi, 160 trips, N 100 | 16k | 4.49 | 7.51 (447) | 0.92 | **0.31** (386) | 0.26 | 3.0× | 14× |
| 2 mi, 320 trips, N 100 | 32k | 6.82 | 7.54 (885) | 1.38 | **0.38** (760) | 0.27 | 3.7× | 18× |
| 8 mi, 40 trips, N 100 | 4k | 10.60 | 28.88 (436) | **0.75** | 1.10 (389) | 0.26 | 0.7× | 9.6× |
| 2 mi, 40 trips, N 1,000 | 40k | 7.51 | 6.79 (1,047) | 1.50 | **0.30** (1,028) | 0.29 | 5.0× | 25× |
| 2 mi, 320 trips, N 1,000 | 320k | – | – | (~13, extrapolated) | **0.75** (7,376) | 0.67 | ~15× | – |
| 8 mi, 160 trips, N 1,000 | 160k | – | – | – | **1.71** (14,539) | 0.38 | – | – |

  First iteration (compiling both programs): 17–22 s. The statistics and M-step on the CPU
  are 0.02–0.27 s per iteration, a third of the total at the big sizes. Torch on the GPU is
  slower than torch on one CPU core at every size (6–8 ms per step: its per-step overhead
  plus the host synchronisations).

- **Estimates against measurements.** The estimates held. The per-step floor was
  0.23–0.27 ms up to 32k lanes (estimate 0.3–0.6), 0.29 ms at 40k and 0.67 ms at 320k
  (0.5–0.8). The gain over 8 CPU devices was none at 4k lanes (estimate: none), 3–5× at
  16k–40k (1.5–5×) and ~15× at 320k (15–25×). Peak memory was 7.4 GB and 14.5 GB
  (estimates 7.4 / 14.6 GB of path storage plus transients).

**Which fits go where:**
- **CPU, 8 host devices:** small batches of short trips (≲ 10⁴ lanes: 40 trips × N 100, on
  either route), where the GPU's ~0.25 ms per-step floor loses. Or one fit per core for
  many independent small fits (the study's seeds).
- **GPU:** anything from ~1.5 × 10⁴ lanes. That means 160–320 trips, N = 1,000, the real
  route-4 fits with 150 trips, or several layouts / seeds batched into one call (trips are
  independent, so seeds of the same route can share a batch). A 400-iteration fit at
  320 trips × N 1,000 takes ~5 min on one H100 (8 mi, 160 trips × N 1,000: ~12 min,
  15 GB).

## History: before the rebase onto the main model line (torch era)

Everything below was run with the torch implementation (removed 2026-11-12) or with the
JAX port while it still depended on it, before this branch was rebased onto the main model
line, and none of it from a clean commit; the real-data fits used a particle-specific
split, trimming and scoring. Kept for the record; re-run what matters from clean commits as
notebook experiments (P003). Script names and options are as they were then.

### Results (prototype, 2026-11-12; E1–E5 before the queue position)

E1–E5 below were run **before the queue position for reds was added** (buses waited
for a red at the light itself); see "Queue position for reds" at the end for the change
and its results.

#### What was built

`aaata_gtfs.model.particle` (see its docstring and AGENTS.md) and
`scripts/particle_study.py recovery|real`; tests in `tests/test_particle.py` (12 tests,
~40 s). Choices made beyond the spec, open to change:

- **Discrete-time semantics.** A wait costs the rest of the arrival second plus
  `floor(W)` whole seconds (`floor(dwell)` at stops): the bus is at the element from the
  arrival step `a` to its departure step `d`, and moves again in step `d + 1`. With a
  hold, `d = max(a + floor(dwell), scheduled)`; without a dwell, it holds only if early
  (`a < scheduled`). A queued bus that resumes moves in that same step.
- **Waits are integrated out in the filters.** The filter propagates departure *hazards*
  `P(d = t | d >= t)` from closed-form tables (for a light, `P(floor(W) = n)` with
  `W ~ U(0, R)`, `log R ~ N(m, τ)` has a closed form), so a particle's state is just
  `(x, k, mode, kind, entry)` and is Markov. The red time `R`, the continuous wait and
  dwell, the length of a step that ended at an element, the hold choice at a late pass
  and the outlier labels don't change a path's likelihood given those, so they are drawn
  from their exact conditionals after the path (`stats.py`), before the M-step.
- **Ancestor sampling** follows from that: a reference still waiting at element e at
  `t + 1` can descend from any particle waiting at e, with weight
  `P(d = d_ref | d >= t; kind_i, entry_i)` (or the survival ratio if it's still there at
  the trip's end) — the ratio of wait densities and survival functions of the spec; other
  cases are one-step densities (queue entry/exit, log-normal density or survival to
  reach an element or the end, times the pass probabilities of elements in between).
  Episode kinds: light, dwell, dwell + hold, hold only, and `START` (held at an early
  stop at the first ping, excluded from the statistics).
- Resampling (and ancestor sampling) only at pings, multinomial.
- Initial state: uniform over the route, plus 25 ft of prior mass held at each stop
  whose scheduled departure is after step 0 (the discrete model's one cell).
- **Pseudo-counts are needed** (`stats.Prior`, one pseudo-observation per parameter):
  with almost none, a probability that reaches 0 or 1 is absorbing for EM (no sampled
  path then has the other outcome). Seen on the discrete chain (P(stop) stuck at 1).
- The first observation's `p(y_0 | x_0)` enters the σ/ε statistics (the exact
  conditional likelihood would need the normaliser of `p(x_0 | y_0)`; a 1-in-30 effect).
- `ParticleTrip` carries a scheduled departure for every stop and the timepoint flags;
  the discrete `TripObservations` is untouched (`to_discrete` converts).
- Device-agnostic torch with explicit `torch.Generator`s; the simulator is numpy.
- Real data: `trim_terminals` drops the initial and terminal layovers (below).

#### Correctness

- The simulator matches the spec (frequencies of red / dwell / hold, `log R` and
  `W / R`, the wait pmf, the hold rule, queue rates, log-normal steps); the filters'
  propagation matches the simulator's state distribution; `log_departure` (hazard and
  ancestor weight) matches Monte Carlo episodes for every kind, conditioned and censored.
- On the discrete chain under the same protocol: the bootstrap likelihood estimate is
  unbiased against the exact forward algorithm; PGAS started from exact posterior
  draws (2,000 chains, N = 3) keeps exact marginals; PGAS chains agree with
  forward–backward marginals; SAEM reaches the L-BFGS MLE's likelihood (−4.894 vs −4.887
  per observation).
- On the particle model: simulation-based calibration (150 trips, ranks uniform for
  total red wait, number of dwells, mid-trip position, hold indicator), and Geweke's
  joint test (alternate redrawing pings and one PGAS sweep; path summaries including
  the largest one-second advance and wait lengths stay at their prior distribution).
- Mutation checks: the exact-invariance test catches "equal ancestor weights" on the
  discrete chain, the Geweke test catches it on the particle model, and the departure
  test catches a dropped survival term. The SBC and the plain posterior-marginal tests
  did *not* catch these (per-second marginals barely notice a wrong ancestor weight).

#### E1: parameter recovery (simulated, 2 mi, 40 trips, N = 100, 400 iterations)

The discrete study's route for each seed (8 stops, 5 lights, 14 segments), particle
truths from `params.random_params` (moving speed 5–40 mph, step sd 0.15–0.5, queue entry
0.005–0.06 and exit 0.1–0.3, red waits 15–60 s, τ = 0.3, dwells 8–40 s, σ = 20 ft,
p_hold cycling near 0 / near 1 / in between), schedules at every stop (a per-trip slack
of 0.9–1.3 × the no-hold times, so a bus is early at roughly half its passes), pings
every 25–35 s. 200 iterations of burn-in (γ = 1), then γ = (k − 200)^−0.7. Mean ± sd over
seeds 0–4 (start = uninformed values), and seed 0 with 40 → 80 trips:

| | RMSE start | RMSE fitted | bias fitted | seed 0: 40 → 80 trips |
|---|---|---|---|---|
| moving speed, mph | 9.7 ± 1.0 | 5.9 ± 1.7 | +1.0 ± 1.3 | 3.8 → 4.0 |
| moving speed, length-weighted | 9.8 ± 1.2 | 4.6 ± 0.6 | +2.2 ± 0.6 | 3.9 → 4.0 |
| **effective speed** (with queueing), length-weighted | 8.3 ± 0.7 | **1.9 ± 0.3** | +0.6 ± 0.3 | 1.6 → 1.4 |
| step sd (log) | 0.19 ± 0.02 | 0.16 ± 0.03 | +0.06 ± 0.02 | 0.12 → 0.12 |
| queue entry a | 0.066 | 0.20 ± 0.05 | +0.11 ± 0.04 | 0.12 → 0.15 |
| queue exit r | 0.33 ± 0.04 | 0.21 ± 0.11 | +0.21 ± 0.11 | 0.14 → 0.19 |
| P(red) | 0.16 ± 0.04 | 0.10 ± 0.02 | +0.01 ± 0.07 | 0.096 → 0.022 |
| median red time R̄, s | 25 ± 7 | 12 ± 4 | −2 ± 8 | 11.2 → 5.4 |
| mean red wait E[R]/2, s | 11.4 ± 3.4 | 6.1 ± 1.9 | −1.6 ± 3.9 | 5.6 → 2.6 |
| τ | 0.20 | 0.043 ± 0.020 | −0.035 ± 0.032 | 0.041 → 0.055 |
| P(stop) | 0.21 ± 0.04 | 0.16 ± 0.07 | −0.01 ± 0.06 | 0.14 → 0.11 |
| mean dwell, s | 9.0 ± 0.9 | 6.0 ± 1.6 | −2.2 ± 2.0 | 3.9 → 1.9 |
| **p_hold** | 0.41 | **0.089 ± 0.020** | +0.03 ± 0.03 | 0.113 → 0.030 |
| light delay, s | 8.7 ± 2.0 | 4.7 ± 0.6 | 0.0 ± 3.0 | 5.1 → 1.1 |
| stop delay, s | 6.8 ± 1.8 | 3.7 ± 0.6 | −1.4 ± 1.3 | 2.8 → 2.6 |
| σ, ft | 30 | 0.43 ± 0.29 | −0.42 ± 0.31 | 0.26 → 0.26 |
| ε | 0.000 | 0.004 ± 0.003 | 0.000 ± 0.005 | 0.001 → 0.005 |

- **p_hold is well identified.** Over the 35 stops of the five seeds (each with 17–36
  informative early passes, median ~25): the 13 truths near 1 came out 0.74–0.98
  (mean 0.95), the 12 near 0 came out 0.02–0.24 (mean 0.11), the 10 in between with
  RMSE 0.075. The error doesn't depend on the number of early passes in this range
  (r = −0.07). At 80 trips the RMSE falls to 0.03. The upward bias near 0 is the
  hold-vs-long-dwell confusion: an early bus that dwells until about the scheduled time
  is explained either way.
- **Moving speed vs queueing is only weakly identified**: fits prefer faster moving with
  frequent short queues (a ≈ 0.2, r ≈ 0.4 against truths 0.005–0.06 and 0.1–0.3); on a
  tiny route the two explanations had equal likelihood within Monte Carlo error. The
  effective speed (moving speed × r / (a + r)) is recovered (1.9 mph RMSE, against 2.6
  for the discrete model's length-weighted speed on its own simulator). More trips don't
  fix it at 80; per-segment `r` or a persistent speed state would change this.
- τ (truth 0.3) is recovered to ±0.04, so the per-cycle red time is identified; P(red),
  red waits and dwells are recovered about as well as the discrete model recovers its
  own, and improve with 80 trips.
- One stop (seed 0, stop 2: true p_hold 1.00, 19 early passes) came out 0.74, 0.17 and
  0.91 in three fits of the *same trips* (σ 20 / N 100; σ 5 / N 50; σ 5 / N 200): its
  hold-vs-dwell explanations are separate modes that the sampler doesn't cross often.

#### E2: mixing and cost (seed 0, 40 trips, 400 iterations; single CPU thread)

| | s / iteration | mean ESS/N at pings | share of path seconds changed per iteration |
|---|---|---|---|
| N = 20 | 1.07 | 0.43 | 0.33 |
| N = 50 | 1.19 | 0.40 | 0.43 |
| N = 100 | 1.43 | 0.40 | 0.49 |
| N = 200 | 1.85 | 0.40 | 0.53 |
| σ = 5 ft, N = 50 | 1.19 | 0.36 | 0.32 |
| σ = 5 ft, N = 200 | 1.83 | 0.34 | 0.44 |

- **The known risk didn't materialise**: even with σ = 5 ft and N = 20–50, a third of each
  path changes per iteration (the reference is rarely returned unchanged), and the ESS
  at pings is 35–45% of N. Ancestor sampling at waits (any particle at the same element
  is a candidate) does most of the work.
- θ traces: the big moves happen in the first 10–25 iterations (σ from 50 to 20 ft,
  effective speed within 1 mph); during the burn-in (γ = 1) the stochastic-EM chain then
  wanders with lag-1 autocorrelation 0.5–0.9 and integrated autocorrelation times of
  3–25 iterations (largest for moving speed and r, the weakly identified pair), i.e. an
  ESS of 5–40 per 100 iterations. After the decay starts the traces are flat. N barely
  changes the autocorrelation; 200 burn-in + 200 decay iterations is ample at this size
  (100 + 100 would do).
- Cost is per-step overhead, not arithmetic: 10× the particles cost 1.7×; extra torch
  threads give nothing (measured 1 vs 4). 160 trips: 3.0 s / iteration, 320 trips: 4.8 s,
  8 mi with 40 trips (~62 min trips): 6.8 s; peak memory ~1.5 GB (paths kept for every
  lane and second).

#### E3: held-out likelihood and forecasts

Held-out log-likelihood per observation (20 held-out trips; bootstrap filter with 2,000
particles, mean ± sd over 5 independent runs), and on the 40 training trips:

| seed | fit, held out | truth, held out | fit, train | truth, train | discrete fit, held out (exact) | discrete fit, train |
|---|---|---|---|---|---|---|
| 0 | −6.137 ± 0.017 | −6.028 ± 0.008 | −5.874 | −5.882 | −6.270 | −6.123 |
| 1 | −6.200 ± 0.109 | −6.067 ± 0.106 | −5.939 | −5.913 | −6.459 | −6.172 |
| 2 | −5.784 ± 0.008 | −5.690 ± 0.003 | −5.805 | −5.798 | −5.916 | −5.922 |
| 3 | −5.891 ± 0.003 | −5.808 ± 0.003 | −5.884 | −5.876 | −6.140 | −6.050 |
| 4 | −6.035 ± 0.008 | −5.919 ± 0.011 | −5.817 | −5.818 | −6.305 | −5.906 |

The Monte Carlo sd is ≤ 0.02 except seed 1 (0.1: one held-out trip where the filter
occasionally loses the bus; more particles needed there). Held out, the fit is
0.08–0.13 per observation below the truth (the discrete model on its own simulator:
0.05–0.07), while on the training trips it only matches the truth (−0.03 to +0.01): with
40 trips the fit overfits *and* doesn't quite reach the MLE (see Open problems). Seed 0
with 80 trips: held out −5.881 vs truth −5.836 (gap 0.045).

Forecasts (50 fresh trips per seed, from every ping, scored against the noise-free
position, arrived buses scored at the end; mean over seeds 0–4): mean |median − truth| /
CRPS in ft (80% interval coverage). The particle forecasts use the bootstrap filter
(500 particles) and 200 simulated futures per ping; the discrete model's are exact, scored
against the true position's cell centre as in its own study.

| h (s) | truth θ | fitted θ | constant speed | discrete model fit (L-BFGS) |
|---|---|---|---|---|
| 0 | 37 / 34 (0.86) | 51 / 47 (0.84) | 58 | 36 / 32 (0.87) |
| 60 | 230 / 165 (0.87) | 249 / 182 (0.85) | 413 | 251 / 178 (0.80) |
| 120 | 302 / 219 (0.86) | 322 / 236 (0.84) | 532 | 352 / 255 (0.78) |
| 240 | 340 / 248 (0.87) | 358 / 263 (0.85) | 556 | 470 / 342 (0.77) |
| 360 | 321 / 234 (0.89) | 332 / 246 (0.87) | 518 | 551 / 400 (0.76) |
| 480 | 261 / 192 (0.91) | 268 / 201 (0.90) | 414 | 583 / 428 (0.74) |
| 600 | 180 / 133 (0.94) | 182 / 138 (0.93) | 282 | 561 / 415 (0.73) |

- From 1 min ahead the fit forecasts within 1–8% of the truth (seed 0 with 80 trips:
  within 1–2%), 35–40% better than constant speed, and its 80% intervals cover
  0.84–0.93 (the truth's 0.86–0.94; slightly conservative, as in the discrete study). At
  the ping itself (h = 0) its error is 38% above the truth's (51 vs 37 ft), mostly seed 1.
- (Forecast samples must be float64: in float32 a bus waiting at an element never ties
  with the particles sitting there, which made coverage look like 0.6 at h = 0.)

#### E4: the discrete model on the particle model's trips

Same trips, seeds 0–4; the discrete model (25 ft cells, 8 phases) holds at the stops
with true p_hold ≥ 1/2 (as if those were the timepoints) and at the first stop; fitted by
L-BFGS from its study's uninformed start, 300 iterations (11–17 min with 2 threads;
seeds 0, 1, 3 stopped at the cap). Its held-out log-likelihood is 0.13–0.39 per
observation below the particle fit's (both are densities in feet), it overfits more
(seed 4: train −5.91, held out −6.30), and its forecasts are as good only up to ~1 min:
by 4 min its error is 31% larger than the particle fit's and from 6 min it's worse than
constant speed, running ahead of the truth (median bias +130 to +640 ft at 10 min): it
can't represent holds at stops that aren't its timepoints (nor probabilistic ones), nor
long stops in traffic. This is a comparison on the particle model's own simulator, so
it favours the particle model by construction; the real test is real data, once E5's
problem is fixed.

#### E5: one real shape (PRELIMINARY: a small fit)

Route 4 shape `shp-4-55` (45,391 ft, 34 stops of which 5 timepoints, 38 lights), 20
trips from 2026-11-04–06, N = 50, 120 iterations (60 burn-in), 3.6 s / iteration.
**The fit is poor and its parameters shouldn't be read as findings:** σ = 150 ft (192 ft
before trimming the layovers), ε = 0.02, τ = 0.40, r = 0.19, queue entry median 0.012
(0–0.35), moving 33 mph and effective 27 mph (length-weighted), P(red) median 0.32 with a
32 s mean red wait, P(stop) median 0.59 with 19 s dwells. The samples tracked the pings
loosely throughout (ESS/N 0.55, 58% of each path changing per iteration: the noise is
absorbing everything).

- **Why σ is large.** Stationary pings whose next element is a light sit a median
  216 ft before the OSM signal node (quartiles 115–352 ft; only 11% within 30 ft; at
  stops 46% are within 30 ft): buses wait at the stop line or in the queue behind it,
  but both models put a red-light wait at the light itself. Shifting every light 200 ft
  upstream didn't help (σ 155 ft), so a fixed offset isn't enough (the queue position
  varies); a stationary bus short of a light is otherwise only explained by the shared,
  geometric queue mode. Some first pings are also stale (1,160 ft in 23 s through four
  signals). Starting σ at 10 ft didn't avoid it either (σ climbed to 140 ft in 15
  iterations).
- Real trajectories start with the bus parked at the first stop, sometimes long past
  its scheduled departure (up to 775 s still), and end with a 200–640 s layover short of
  the shape's end; `trim_terminals` drops both (the model can't explain either).
- **p_hold against timepoints** (with that caveat): timepoints mean 0.76 (stops 5, 20,
  23 at 0.78–0.93; 17 at 0.44), other stops mean 0.26; 21% of stops below 0.1, 6% above
  0.9. Informative early passes per stop: 0–9 of ~20 (none at the first few stops, where
  every bus was late). All non-timepoints with ≥ 4 early passes are at 0.05–0.19, so
  "drivers hold at timepoints, mostly not elsewhere" is suggested but not established
  with 20 trips and this σ.

#### Deviations from the spec

None in the model. In the method: waits, red times and the other quantities that don't
change a path's likelihood are integrated out in the filter and drawn after it (an exact
Gibbs step, equivalent to sampling them in the path); pseudo-counts are a weight-1 prior
rather than "small" (smaller ones trap probabilities at 0 or 1); the first observation's
density enters the σ/ε statistics. Real data get an extra filtering stage
(`trim_terminals`).

#### Open problems

1. Real data: where a bus waits for a light. Decided (2026-11-12): a log-normal queue
   position per light (see "The model"); being implemented.
2. Moving speed vs queueing trade-off (identified only through the effective speed).
3. Hold-vs-long-dwell modes at some stops (mixing across them).
4. On training data the fit only matches the truth's likelihood (an MLE should beat it):
   SAEM is close to but not at the optimum (pseudo-counts, the modes above).
5. GPU: the code is device-agnostic but has data-dependent shapes (`nonzero`, `.any()`)
   that synchronise every step; see the run plan.

### Queue position for reds (implemented 2026-11-12)

#### Implementation

As specified in "Where the bus waits for a red" above; choices made beyond it:

- **Simulator** (`simulate.py`): red and `Q` for light `i` are drawn when first needed on
  its approach (equivalent to drawing them on entering the segment). A trip started
  part-way along an approach (`start=(x, None)`, the filters' prior) draws them given
  that the bus hasn't stopped before `x`. The bus stops in the first step whose reach
  `[x, x + D]` contains `s = max(x_i − Q, x_{i−1})`; with a clipped queue, `s` is the
  previous element, which can be where the step starts (the bus then stops without
  moving). `Episode.position_ft` / `queue_ft` and `Arrival.queue_ft` / `clipped` record it.
- **"Red served" needs no extra state.** After the wait the bus has dealt with the light
  (`k = i + 1`) but is short of it (`x < x_i`); that pair *is* the flag
  (`simulate.served`). While it holds, the speed law and queue entry are segment `i`'s,
  and the light is crossed without a check (further elements in the same step are
  checked as usual).
- **Filter** (`model.py`): the lazy stopping hazard. With `F(y) = P(Q ≥ x_i − y)` and
  `S(y) = 1 − p_red F(y)`, a step from `x` that would reach `y` stops with probability
  `(S(x) − S(min(y, x_i))) / S(x)`, at a point drawn by inverting `F` on that stretch
  (`light_stop`). A bus exactly at its segment's start (the previous element's
  position, so it got there by waiting or passing there: nothing decided yet) has
  `S = 1` and the clipped atom included.
- **Ancestor weights:** a light passed contributes `1 − p_red` (from its approach's
  start), and a particle part-way along a light's approach is divided by `S(x)`. A
  reference ending the step on an approach would contribute `S(x')`, and one stopping
  for a red the stop point's density, but both are common to every compatible particle,
  so they drop out. A reference still waiting for a red is only compatible with
  particles waiting at **the same point** (this loses ancestor-sampling moves during
  red waits, as the spec anticipated for a carried `Q`).
- **Statistics:** each approach is red / green; reds give `log Q` exactly, or, when
  clipped, a draw from the normal's tail above `log(x_i − x_{i−1})`. A trip that starts
  part-way along an approach has that approach's outcome conditioned on not having
  stopped earlier, so its red / green and `Q` are **left out** (dropping that factor
  keeps the M-step's estimating equations unbiased; counting it would bias `p_red` down
  and `Q` short); its red time still counts. `μ_Q,i` per light and `s_Q` pooled, with one
  pseudo-observation at `log 100 ft` / 0.7 (`Prior`).
- **Q–W diagnostic** (`stats.queue_wait_correlation`): SAEM-averaged moments of `log Q`
  and the wait `W` (drawn `W | N, R ~ Uniform(N, min(N + 1, R))`), giving the
  correlation within lights (each light's means removed) and pooled.
- **Initial values:** `μ_Q = log 100 ft`, `s_Q = 0.7`. **Truths** (`random_params`):
  medians log-uniform on 30–300 ft, `s_Q = 0.5`, drawn from their own stream in
  `study_setup` so every other truth is the same as in E1 (the trips differ: the
  simulator now draws `Q`). Old `params.npz` files without `Q` load with `Q ≈ 0.01 ft`
  (the old model).
- **Tests:** the simulator against the spec for `Q` (log-normal draws, stop position
  `max(x_i − Q, x_{i−1})`, clipping frequency, one decision per light and no second check
  after a red); the filter's propagation against the simulator, from a hold at the
  first stop and from part-way along the light's approach, including where buses wait
  for the red and how many are red served; `light_stop` and `log_approach_survival`
  against explicit draws of red and `Q`; and a new direct test of `log_ancestor`
  against Monte Carlo one-step transitions of `step`
  (`test_ancestor_weights_match_step`). SAEM recovers `μ_Q` on the tiny problem.
- **Power check.** Dropping the hazard term (`1 / S(x)`) from the ancestor weights was
  **not** caught by Geweke's test or the SBC, even with a long, slow, mostly-red
  approach and N = 30 (max |z| 3.1 vs 2.1 unmutated): the factor only matters when
  several particles are within one step of the reference. The direct
  `test_ancestor_weights_match_step` catches it (and "any stop point is compatible with
  a waiting reference", and the old "equal ancestor weights"); Geweke's test still
  catches equal weights (z = 6.9).

#### Results: simulated recovery with the queue position (E1 setup, seeds 0–2)

Seeds 0–2 at 40 trips and seed 0 at 80, N = 100, 400 iterations (200 burn-in), from
uninformed values (`μ_Q = log 100`, `s_Q = 0.7`); truths as in E1 plus Q medians 30–300 ft
and `s_Q = 0.5` (the trips differ from E1's: the simulator now draws Q). Mean ± sd over
seeds, against E1's fits of the same seeds (before the change):

| | RMSE start | RMSE fitted | bias fitted | before: RMSE fitted | seed 0: 40 → 80 trips | before: 40 → 80 |
|---|---|---|---|---|---|---|
| moving speed, mph | 9.7 ± 1.1 | 6.5 ± 2.0 | +2.4 ± 2.7 | 5.5 ± 1.2 | 4.3 → 3.5 | 3.8 → 4.0 |
| moving speed, length-weighted | 9.9 ± 1.0 | 4.9 ± 1.7 | +2.1 ± 1.8 | 4.6 ± 0.8 | 3.7 → 3.2 | 3.9 → 4.0 |
| **effective speed**, length-weighted | 8.6 ± 0.3 | **1.9 ± 0.6** | +0.05 ± 0.10 | 1.7 ± 0.2 | 2.8 → 1.3 | 1.6 → 1.4 |
| step sd (log) | 0.19 ± 0.02 | 0.13 ± 0.03 | +0.06 ± 0.04 | 0.15 ± 0.04 | 0.12 → 0.15 | 0.12 → 0.12 |
| queue entry a | 0.067 | 0.17 ± 0.07 | +0.10 ± 0.07 | 0.17 ± 0.03 | 0.08 → 0.10 | 0.12 → 0.15 |
| queue exit r | 0.34 ± 0.04 | 0.18 ± 0.13 | +0.18 ± 0.13 | 0.19 ± 0.13 | 0.08 → 0.12 | 0.14 → 0.19 |
| P(red) | 0.14 ± 0.03 | 0.096 ± 0.017 | +0.01 ± 0.04 | 0.086 ± 0.008 | 0.10 → 0.09 | 0.10 → 0.02 |
| median red time R̄, s | 25 ± 9 | 10 ± 2 | −4 ± 4 | 12 ± 5 | 7.1 → 4.4 | 11.2 → 5.4 |
| mean red wait, s | 11 ± 4 | 5.7 ± 1.5 | −2.7 ± 2.2 | 6.0 ± 2.5 | 3.7 → 2.3 | 5.6 → 2.6 |
| τ | 0.20 | 0.059 ± 0.030 | −0.06 ± 0.03 | 0.042 ± 0.019 | 0.020 → 0.007 | 0.042 → 0.055 |
| **median queue position Q, ft** | 73 ± 8 | **32 ± 12** | −5 ± 16 | — | 27 → 11 | — |
| **s_Q** | 0.20 | **0.015 ± 0.009** | +0.015 ± 0.009 | — | 0.015 → 0.011 | — |
| P(stop) | 0.23 ± 0.02 | 0.22 ± 0.07 | −0.03 ± 0.00 | 0.20 ± 0.05 | 0.24 → 0.09 | 0.14 → 0.11 |
| mean dwell, s | 9.6 ± 0.6 | 7.9 ± 1.4 | −0.3 ± 1.5 | 6.5 ± 1.8 | 7.4 → 3.2 | 3.9 → 1.9 |
| **p_hold** | 0.42 | **0.080 ± 0.017** | −0.01 ± 0.01 | 0.086 ± 0.023 | 0.061 → 0.025 | 0.113 → 0.030 |
| light delay, s | 9.2 ± 2.4 | 4.3 ± 0.6 | −0.8 ± 2.4 | 4.9 ± 0.5 | 3.7 → 3.3 | 5.1 → 1.1 |
| stop delay, s | 7.8 ± 1.6 | 3.6 ± 1.0 | −0.6 ± 1.1 | 3.7 ± 0.7 | 2.3 → 1.8 | 2.8 → 2.6 |
| σ, ft | 30 | 0.52 ± 0.20 | +0.02 ± 0.55 | 0.60 ± 0.24 | 0.32 → 0.32 | 0.26 → 0.26 |
| ε | 0.000 | 0.0008 ± 0.0005 | +0.0008 ± 0.0005 | 0.0037 ± 0.0027 | 0.0014 → 0.0009 | 0.0014 → 0.0047 |

- **Q is recovered.** `s_Q` (truth 0.5) to ±0.015 in every run. Per light (true → fitted
  median Q, ft): seed 0 33→28, 180→151, 189→174, 90→104, 208→258 (80 trips: 27, 160,
  178, 97, 215); seed 1 69→86, 124→141, 132→120, 66→58, 223→257; seed 2 40→42, 69→57,
  56→77, and **171→102, 241→161 at two lights with only 9 and 96 ft of room** before them
  (nearly every red is clipped there, so Q is censored and its median comes from the
  shared `s_Q`). Without those two, the RMSE is ~15–30 ft per seed at 40 trips, 11 ft at 80.
- Everything else is recovered as well as before (differences are within the seed-to-seed
  spread; the trips aren't the same). Mixing and cost: ESS/N 0.38–0.40, 50–56% of path
  seconds changing per iteration (as before), 2.2–3.2 s per iteration on a loaded machine.
- **Q–W correlation** over sampled reds (truth: independent): −0.01 to −0.10 within lights.

#### Results: real data with the queue position (route 4, `shp-4-55`)

Three fits (`scripts/particle_study.py real`; held-out trips are the next ones in the
same random order, never trained on):

- **small**: E5's setup exactly (the same 20 trips of 2026-11-04–06, N = 50, 120
  iterations, 60 burn-in), plus 30 held-out trips from those days; "before" is E5's fit.
- **large**: 14 days (2026-10-31 – 11-10), 150 trips (11,958 pings, trips ≤ 1 h), N = 100,
  from uninformed values. Planned at 300 iterations, but at 16.5 s per iteration (2 threads,
  loaded machine) that's ~85 min, so **200 iterations (100 burn-in)**, 55 min.
- **large, warm**: the same trips, started from a short refit of the small run (below)
  with σ reset to 25 ft, 160 iterations (80 burn-in), 42 min.

| | before (E5, 20 trips) | small (20 trips) | small, restarted at σ 25 | large | large, warm |
|---|---|---|---|---|---|
| σ, ft | 150.5 | 96.4 | 56.7 | 69.5 | **32.4** |
| ε | 0.018 | 0.034 | 0.035 | 0.016 | 0.005 |
| s_Q | — | 0.60 | | 0.52 | 0.34 |
| fitted Q, median over lights, ft (quartiles) | — | 108 (84–193) | | 118 (89–179) | 109 (80–171) |
| τ | 0.40 | 0.36 | | 0.32 | 0.25 |
| queue exit r (mean queued stop) | 0.19 (5 s) | 0.29 (3.5 s) | | 0.15 (7 s) | 0.04 (25 s) |
| queue entry a, median | 0.012 | 0.013 | | 0.032 | 0.008 |
| moving / effective speed, mph (length-weighted) | 32.9 / 26.6 | 33.3 / 29.4 | | 35.3 / 28.2 | 34.8 / 26.9 |
| P(red), median | 0.32 | 0.51 | | 0.45 | 0.56 |
| held-out log-lik per ping, 30 trips (3 days) | −7.411 | −7.376 | −7.138 | | |
| held-out log-lik per ping, 30 trips (14 days) | −7.491 | −7.367 | | −7.084 | **−6.982** |

(Held-out log-likelihoods: bootstrap filter, 2,000 particles, 2–3 repeats, Monte Carlo sd
≤ 0.013. The restart's numbers come from a separate script, which gave −7.380 for the small
fit on the same 30 trips.)

- **σ falls from 150 ft to tens of feet, but only from a good start.** From uninformed
  values SAEM settles at σ = 96 ft (20 trips) or 70 ft (150 trips). Started from the small
  fit with σ = 25 ft, a 40-iteration refit settles at σ = 57 ft with a held-out
  log-likelihood 0.24 per ping better than the σ = 96 fit (training trips +0.28). The large
  warm-started fit reaches **σ = 32 ft, ε = 0.005**, 0.10 per ping better held out than the
  uninformed-start fit on the same trips. The two large fits differ mainly in the queue
  mode. The good one has long queued stops (`r` = 0.04, ~25 s) entered rarely
  (`a` ≈ 0.008), which explains stationary buses away from elements. The poor one has
  short, frequent queue stops and absorbs long stationary stretches in σ. **SAEM from the
  uninformed start finds the worse fixed point:** EM's fixed points depend on the start,
  so compare fits by held-out likelihood.
- With σ fixed lower at the σ = 96 fit's other parameters, the likelihood gets worse (train
  −7.27 at σ 96, −7.41 at 60, −7.74 at 25): the dynamics adapt to σ, so a scan of σ alone
  doesn't show the better optimum.
- **Residuals of the sampled paths** (warm fit; uninformed-start fit in brackets): median
  |r| 21 ft (45), > 100 ft at 0.8% of pings (14.7%). By mode, median |r|: moving 22 (48),
  red wait 15 (34), queued 18 (46), dwell 41 (53). Stationary runs (≥ 20 s within 15 ft):
  482 within 3× the light's median Q of a light, path a median 14 ft away (36); 98 before a
  stop but > 30 ft from it, 16 ft (81); 87 further back from a light, 17 ft (66). Residuals
  don't grow with speed (median 27–49 ft at every speed in the uninformed-start fit), so
  this isn't timestamp error. The largest remaining share of Σr² is at pings near stops
  (58%: dwells, median |r| 41 ft).
- **Where buses wait (Q per light).** Stationary pings whose next element is a light sit a
  median 274 ft before the signal node (quartiles 165–371; 3% within 30 ft; 1,161 pings).
  Fitted median Q is ~110 ft (range 23–590 ft in the uninformed-start fit), and the
  queue mode explains the rest of the queue (a bus first stops in traffic, then at its
  stop point). Fitted Q tracks the data: Spearman +0.75 (uninformed start) / +0.54 (warm)
  with each light's median stationary-ping gap (lights with ≥ 3 such pings, n ≈ 20); +0.31–0.38
  with the room before the light; Q is longer where a stop precedes the light (median
  126–148 ft) than where a light does (94–102 ft); no clear relation to the nearest stop
  upstream (+0.18–0.32). The longest: light 22 (23,964 ft, 590 ft), 24 (470 ft), 21
  (314 ft); lights with P(red) ≈ 0 (8, 15, 23, 37 in the small fit) have Q from the prior.
  Few queues reach back to the previous element (0–9% of lights).
- **Q–W correlation:** within lights −0.007 (warm), +0.003 (uninformed start), +0.03
  (small); pooled +0.17 to +0.24 (lights with longer queues also have longer waits). No sign
  of within-light coupling at this resolution, so coupling `Q` and `W` isn't supported yet
  (the posterior may just not identify it).
- **p_hold against timepoints** (large, uninformed start / warm; informative early passes
  per stop: median 32, range 1–94): **non-timepoints are near 0**: 28 informative ones, 89% /
  96% below 0.1 and none above 0.3 (max 0.28, stop 8). Timepoints 5, 17, 20: 0.74 / 0.53,
  0.76 / 0.63, 0.59 / 0.48. Timepoint 23 is at 0.06 / 0.03 (10 early passes). Stop 1
  (≤ 1 early pass) stays at the prior. Overall 81% / 88% of informative stops are below
  0.1 but **none is above 0.9**: drivers don't hold at non-timepoints, and hold at most
  timepoints only about half to three-quarters of the times they're early (or the hold vs
  long-dwell confusion seen in E1 pulls these down). On the 20-trip fit, timepoints
  averaged 0.51 and the rest 0.23, with 0–9 early passes per stop.
- **Forecasts of held-out pings** (30 trips; samples include the observation noise;
  mean |median − ping| ft, 80% coverage; constant speed 12.6 mph from the training trips):

  | h (s) | large, warm | large | before (E5 fit) | small (σ 96) | constant speed |
  |---|---|---|---|---|---|
  | 60–89 | 519 (0.76) | 516 (0.74) | 628 (0.69) | 567 (0.74) | 776 |
  | 120–149 | 729 (0.77) | 730 (0.73) | 829 (0.68) | 776 (0.72) | 1177 |
  | 240–269 | 1105 (0.74) | 1094 (0.71) | 1236 (0.65) | 1170 (0.69) | 1876 |
  | 360–389 | 1458 (0.72) | 1440 (0.69) | 1585 (0.62) | 1516 (0.67) | 2453 |
  | 480–509 | 1795 (0.71) | 1772 (0.68) | 1952 (0.60) | 1865 (0.64) | 2849 |

  CRPS at 60 / 240 / 480 s: 371 / 797 / 1289 ft (warm), 373 / 791 / 1270 (uninformed
  start), 468 / 914 / 1431 (before), against 776 / 1876 / 2849 for constant speed.
  Both large fits are ~35–40% better than constant speed and 10–18% better than the
  before fit. Their 80% intervals **under-cover** (0.71–0.77 at the better fit): the
  real spread between trips (e.g. a persistent per-trip speed) is larger than the model's.
  On the 3-day held-out set the small fit (σ 96) had slightly larger median errors
  than the before fit up to ~7 min (590 vs 539 ft at 1 min), and smaller beyond.
- Cost: 16.5 s per iteration for 150 trips × 100 particles (2–4 threads, loaded machine);
  ESS/N at pings 0.36 (uninformed start) and 0.22 (warm, tighter σ); 59–66% of path
  seconds change per iteration.

#### Open questions for the user (after the queue change)

1. **Initialisation / SAEM fixed points.** Make a low-σ warm start (or a σ schedule) the
   default for real fits? Or several starts compared by held-out likelihood?
2. Coverage is 0.71–0.77 for nominal 80% on real data: add a persistent per-trip (or
   per-bus) speed state, as planned for later?
3. Timepoint holds come out at 0.5–0.75, not near 1: accept that (inconsistent holding),
   or look at the hold vs long-dwell confusion (e.g. a dwell model that depends on being
   early)?
4. The largest remaining residuals are at stops (dwell pings a median ~40 ft off): a stop
   position per stop (like Q), since buses don't stop exactly at the GTFS stop point?
5. Q–W coupling: no within-light correlation seen, so leave them independent?

**Decided (user, 2026-11-12):**
- (1) Real fits use **several starts** (e.g. several initial σ), and the best one is picked by
  held-out likelihood on a *validation* split. The test split stays untouched for reporting.
- (5) Q and W stay **independent**.
- (2)–(4) are **deferred**: first rerun the full study (simulated and real) on the JAX
  backend with the current model, then decide from those results.

### The JAX port: its tests against torch (`tests/test_particle_jax.py`, removed)

All pass (and the whole suite: 110 passed). Skipped if jax or torch isn't installed.

1. **Propagation against torch.**
   - `test_step_matches_torch` (from a hold at the first stop, and from part-way along a
     light's approach): positions, positions of red waits, mode and episode-kind
     frequencies after 8 / 25 / 45 / 70 steps, 4,000 lanes each, two-sample.
   - `test_hazards_and_ancestor_weights_match_torch`: to float precision, `log_departure`
     for every episode kind (light, dwell, dwell + hold, hold, start), plain and censored,
     and `log_ancestor` for 80 references × 2,000 particles (all compatibility cases occur:
     same wait, departing, queued, moved, entered, done). `test_paths_and_reference_aux`:
     the reference's episode departures, and traced-back paths never go backwards.
2. **Bootstrap likelihood.**
   - `test_bootstrap_likelihood_matches_torch`: per-trip likelihood-scale means of 40
     repeats each agree within Monte Carlo error.
   - `test_bootstrap_likelihood_unbiased_on_discrete_chain`: unbiased against the exact
     forward algorithm (the discrete chain is ported).
3. **Conditional filter with ancestor sampling.**
   - `test_conditional_filter_keeps_the_exact_posterior`: discrete chain, 2,000 chains from
     exact posterior draws, N = 3, 3 sweeps.
   - `test_conditional_filter_matches_forward_backward`: 48 chains × 70 iterations.
   - `test_conditional_filter_geweke`: Geweke's joint test on the particle model, 800
     chains × 12 sweeps, 13 summaries including the dynamics ones.
   - **Power:** the exact-invariance and Geweke tests also run a deliberately broken model
     (every ancestor weight equal: `EqualWeightsDiscrete` / `EqualWeightsParticle`), and
     assert that it **fails**. Both catch it; the real model passes.
   - The Geweke test also caught a real bug that the discrete exact tests passed: the
     traceback applied step 0's ancestors twice (the stored step-0 states were taken
     after resampling), so paths jumped between lineages between steps 0 and 1. The
     largest one-second advance was at z = +4 to +5 over three seeds (torch: < 1). Fixed;
     the path test now checks monotonicity directly.
4. **Crossing cap** (`test_crossing_cap`): a layout with five stops 10 ft apart and a light
   12 ft after them, 60 ft median steps.
   - `crossing_cap` = 7, and the propagation matches torch's in distribution with no
     overflow.
   - With 2 passes, the overflow is flagged per lane, `run_filter` raises
     `CrossingCapExceeded`, and with `check_overflow=False` reports the count.
5. **SAEM.**
   - `test_saem_jax_matches_torch`: the existing tiny problem (40 trips, N = 30, 40
     iterations) with each backend. Both meet `test_saem_recovers_parameters`' thresholds,
     and they agree with each other (σ within 2 ft, effective speed RMSE < 1.5 mph, p_hold
     RMSE < 0.25). 0.068 s per iteration with JAX against 0.29 s with torch.
   - `test_saem_jax_on_discrete_chain_reaches_mle`: the JAX backend reaches the L-BFGS
     MLE's likelihood within 0.015 per observation.
   - `test_forecast_matches_torch`: the same origins as torch's forecasts, and per horizon
     the same mean and CRPS within Monte Carlo error.

Half of the run time is compiling (~3–5 s per program and shape); the tests share batch
shapes where they can.
