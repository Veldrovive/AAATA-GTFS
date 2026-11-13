# Particle bus position model (PGAS-SAEM)

A version of the bus position model in which the latent path is **simulated** rather than
computed on a grid, and the parameters are fitted by **stochastic approximation EM with
particle Gibbs with ancestor sampling** (PGAS-SAEM). Status: **being prototyped**
(decided with the user 2026-11-12). Background: [bus-position-model.md](bus-position-model.md)
(the discrete grid model, `aaata_gtfs.model`) and
[continuous-position-model.md](continuous-position-model.md) (the planned grid-based
continuous V1, which this is an alternative to). The goal of the prototype is to find out
**how well this works**: correctness, parameter recovery, forecast quality, mixing and
cost, compared with the discrete model.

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

## Results (prototype, 2026-11-12; E1–E5 before the queue position)

E1–E5 below were run **before the queue position for reds was added** (buses waited
for a red at the light itself); see "Queue position for reds" at the end for the change
and its results.

### What was built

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

### Correctness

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

### E1: parameter recovery (simulated, 2 mi, 40 trips, N = 100, 400 iterations)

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

### E2: mixing and cost (seed 0, 40 trips, 400 iterations; single CPU thread)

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

### E3: held-out likelihood and forecasts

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

### E4: the discrete model on the particle model's trips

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

### E5: one real shape (PRELIMINARY: a small fit)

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

### Deviations from the spec

None in the model. In the method: waits, red times and the other quantities that don't
change a path's likelihood are integrated out in the filter and drawn after it (an exact
Gibbs step, equivalent to sampling them in the path); pseudo-counts are a weight-1 prior
rather than "small" (smaller ones trap probabilities at 0 or 1); the first observation's
density enters the σ/ε statistics. Real data get an extra filtering stage
(`trim_terminals`).

### Open problems

1. Real data: where a bus waits for a light. Decided (2026-11-12): a log-normal queue
   position per light (see "The model"); being implemented.
2. Moving speed vs queueing trade-off (identified only through the effective speed).
3. Hold-vs-long-dwell modes at some stops (mixing across them).
4. On training data the fit only matches the truth's likelihood (an MLE should beat it):
   SAEM is close to but not at the optimum (pseudo-counts, the modes above).
5. GPU: the code is device-agnostic but has data-dependent shapes (`nonzero`, `.any()`)
   that synchronise every step; see the run plan.

### Next: scaled-up runs (`scripts/run_particle_study.sh`; planned before the queue change)

`JOBS=16 THREADS=1 scripts/run_particle_study.sh out` (single-thread jobs; estimates from
the measured costs above, 400 iterations, N = 100):

| runs | what | wall clock each | memory each |
|---|---|---|---|
| seeds 0–9, 40 trips | E1/E3 over ten truths (0–4 also the discrete model, 400 L-BFGS iterations) | 25–50 min (discrete fit 25–35 of it) | ~2 GB |
| seeds 0–2 × 160, 0–1 × 320 trips | how errors shrink with data | 30 / 45 min | 2 / 3 GB |
| 8 mi, 40 and 160 trips | longer routes, 30 min horizons | ~70 min / ~2 h | 2 / 3 GB |
| σ = 5 ft, seeds 0–2 | p_hold modes under tight noise | ~20 min | ~2 GB |
| 4 chains on seed 0 (`--sampler-seed`) | how often p_hold lands in different modes | ~12 min | ~1 GB |
| real route 4, 14 days, 150 trips | only after the light-wait problem is decided | ~1 h (+5 min reconstruction) | ~3 GB |

About 30 jobs, ~14 CPU-hours: ~2–2.5 h wall on 16 cores, bounded by the 8 mi / 160-trip
fit; < 40 GB in total.

**GPU:** little to gain as the code stands. A filter step is ~100 small kernels plus ~10
host synchronisations (`nonzero`, `.any()` for the element crossings), so a GPU step
would cost ~2–3 ms whatever the lane count, against ~4–5 ms on one CPU core at
16–32k lanes: ~2× for the biggest jobs, nothing for the 40-trip ones. It pays off with
≥ 10⁵ lanes (N ≈ 1,000, or hundreds of real trips per layout) and after rewriting the
step without data-dependent shapes (a fixed number of masked crossing passes per step,
then CUDA graphs), which could make it ~10× faster than a CPU core. That rewrite would
also help the CPU.

## Queue position for reds (implemented 2026-11-12)

### Implementation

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

### Results: simulated recovery with the queue position (E1 setup, seeds 0–2)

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

### Results: real data with the queue position (route 4, `shp-4-55`)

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

### Open questions for the user (after the queue change)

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
