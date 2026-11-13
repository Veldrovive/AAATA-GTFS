# JAX backend for the particle filters

A port of the particle model's **filtering hot path** from torch to JAX
(`aaata_gtfs.model.particle.jx`), to make PGAS-SAEM faster. Background: [particle-model.md](particle-model.md)
(the model, the fitting method, and E2's finding that the torch filter is overhead-bound:
~100 small kernels and ~10 host synchronisations per 1 s step). Status: **built and tested on
CPU and on one H100 GPU (2026-11-12).**

## What was built

`src/aaata_gtfs/model/particle/jx/` (new files only; nothing else in the package changed):

| file | what |
|---|---|
| `smc.py` | `run_filter`: the bootstrap filter (log-likelihood estimate) and the conditional filter with ancestor sampling and traceback, over the `JaxSmcModel` protocol; `JaxBatch` / `make_jax_batch`; `ShardedBatch` / `make_sharded_batch` (trips split over devices); `estimate_log_lik`; `CrossingCapExceeded`. |
| `particle.py` | `JaxParticleModel` (built from a torch `ParticleSmc`: same tables), `JState`, `crossing_cap`. The model **as it is now, with the red-light queue position** (lazy stopping hazard, served reds). |
| `discrete.py` | `discrete_model(chain, batch)`: the discrete chain (dense, all `2^n_stops` transition matrices), for exact checks. |
| `forecast.py` | `forecast`: forward simulation from the filtered states at every ping (returns `particle.forecast.SampleForecast`). |
| `saem.py` | `saem(..., backend="jax" \| "torch", options=JaxOptions(...))`: PGAS-SAEM with a backend switch; returns `particle.saem.SaemResult` with torch paths. |
| `convert.py` | `to_jax` / `to_torch` for states. |

Also `tests/test_particle_jax.py` and `scripts/particle_jax_bench.py`. `jax` (CPU) is in the
`model` extra (`jax>=0.12.0.1`; it brings `scipy`, `ml-dtypes`, `opt-einsum`); jaxlib has
`manylinux_2_27_aarch64` wheels, so it resolves and installs on the Pi.

## Design

- **One pure step, time in `lax.scan`.** A whole filter pass (initial draw, every step, every
  ping, the traceback) is one compiled program. The model is a pytree whose arrays are leaves
  (θ, the hazard tables), so a new θ in SAEM doesn't recompile; the layout's size, `nmax` and
  the crossing cap are static. Compiling takes ~3–5 s per program (bootstrap and conditional
  are two), once per batch shape.
- **Per-particle code under `vmap`.** The step is written for one particle in stages
  (`_begin`: departure hazard, queue entry/exit, the step's target, a served red's crossing;
  `_cross`: one crossing pass; `_finish`), vectorised over trips × particles.
- **Element crossings: a fixed number of masked passes.** Element arrays carry a sentinel
  (+inf) so "the next element" always exists. The number of passes is
  `crossing_cap(positions, max_step_ft = 300)`: the most elements a 300 ft step (~200 mph)
  can reach from any element, plus one for the trailing light approach (3 on the study
  routes; 7 on the packed test layout). A lane that still has an element to deal with after
  the last pass is **flagged**; the filter counts the flags and `run_filter` raises
  `CrossingCapExceeded` (or, with `check_overflow=False`, reports the count). Nothing is cut
  short silently.
- **Compaction of the rare stages (CPU).** Masking makes every lane pay for every stage. The
  light hazard's `ndtr` / `ndtri` and the extra passes made the first version *slower* than
  torch (~600 ns per lane-step, ~2,000 elementwise f64 ops). Now:
  - the first pass runs on all lanes but without `ndtri`;
  - the stop point of a red found in the first pass, and passes 2 … cap for lanes that passed
    an element, run on a gathered subset of `ceil(lanes / 8)` lanes (`jnp.nonzero(size=…)`);
  - if more lanes need them, a `lax.cond` on a scalar runs the same code on all lanes, so
    the result is the same either way (static shapes, no host synchronisation on CPU);
  - `F(start of approach)` is precomputed per light, and passes after the first start at an
    element (so they skip `F(x)`).

  This is 2–4× cheaper per lane (110–180 ns). `JaxOptions(compact=False)` gives the plain
  masked version (for a GPU).
- **Masked resampling at pings.** `JaxBatch` lists, for every step, the trips that ping
  then, padded to the most at any step after the first (`P`; 8 for 40 trips at the study
  cadence). Only those `P` rows are weighted and resampled (multinomial by inverse CDF:
  O(N log N), not `categorical`'s O(N²)), and the reference's ancestor is drawn. Padded slots
  and rows that don't resample (a trip's last ping) are masked. Step 0, where every trip
  pings, is done densely before the scan. With `skip_idle`, steps where no trip pings skip
  the stage (`lax.cond`).
- **Paths.** Every lane's state at every step (before resampling, as torch) and the pinging
  rows' ancestors are kept; a reverse `scan` traces one path per trip back from a lane drawn
  by the final weights.
- **PRNG.** Explicit keys: step `t` uses `fold_in(key, t)`, so a pass is reproducible from
  its key. The SAEM wrapper uses `rbg` keys (~2× cheaper than threefry on CPU; threefry
  is also accepted).
- **float64** throughout (`jax_enable_x64`, set when the package is imported).
- **Sharding over devices.** Trips are independent, so `ShardedBatch` splits them over
  devices (`pmap`): host CPU devices from `--xla_force_host_platform_device_count=D` (one
  thread each), or GPUs. This is how the JAX backend uses more than one core: XLA:CPU did
  not split the step's fusions over threads (`intra_op_parallelism_threads=8` gave
  nothing), and torch can't use more threads either (E2).
- **Drop-in.** The SAEM wrapper converts each drawn path to a torch `PState` for
  `stats.path_statistics` (with the reference's episode departures computed in JAX, which
  replaces torch's Python loop over steps) and the family's M-step; `backend="torch"` calls
  `particle.saem.saem` unchanged.
- **The queue hazard** is local: `_red_cdf`, `_light_point`, `_log_approach_survival`,
  `_served` / `_segment` and the light branch of `_cross` (and `f_start_e`). A change to
  how a bus stops for a red changes those and nothing in `smc.py`.

### float32?

Probably safe for the filter, not tried. What would need care: `LOG_FLOOR = 1e-300` and the
`1 - 1e-16` clamps (to ~1e-38 and 1e-7); hazard tables in log space are fine. Exact ties
(`x == ref.x` for a reference waiting at an element, `x == prev_pos[k]` at a segment's start)
compare stored values, so they survive float32 as long as element positions are float32
too. Positions up to 45,000 ft have ~0.004 ft resolution in float32. The sufficient
statistics and forecasts should stay float64 (particle-model.md: in float32 a waiting bus
never ties with the particles there). XLA's float32 `ndtr` / `ndtri` are ~3× cheaper than
float64 on CPU, so the gain would be well under 2× there; on consumer GPUs (1/32–1/64 rate
float64) it would matter more, on an H100 little.

## Tests (`tests/test_particle_jax.py`: 13 tests, ~80 s single-threaded)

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

## Benchmarks (CPU)

`scripts/particle_jax_bench.py table --shards 8 --iters 6` on this machine (shared: two other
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

`particle_jax_bench.py fit --backend jax --shards 7` and `--backend torch`, run at the same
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

## GPU results (one H100 80 GB, 2026-11-12)

Installed as a separate extra, `gpu = ["jax[cuda13]>=0.12.0.1; platform_machine == 'x86_64' and
sys_platform == 'linux'"]` (`uv sync --extra model --extra gpu --inexact`). It added
`jax-cuda13-plugin`/`pjrt` (21 MB) and `nvidia-cuda-nvcc`/`nvvm`/`crt` (~150 MB), reusing
torch's CUDA 13 wheels; the bundled `ptxas` 13.5 works with the 13.0 driver. JAX saw exactly
one GPU (`CUDA_VISIBLE_DEVICES=6`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`).

- **Tests:** `JAX_PLATFORMS=cuda uv run pytest tests/test_particle_jax.py`: **13 passed**
  (148 s; compiling is slower than on CPU; the comparisons with torch run torch on the CPU).
- **Benchmarks:** `particle_jax_bench.py iteration --device gpu --iters 6`. JAX on the GPU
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
- **Torch's GPU path:** never.

### The estimate made beforehand

Kept for the record; the measurements above replace it.

**Installing.** `jax[cuda13]` adds `jax-cuda13-plugin`, `jax-cuda13-pjrt` and
`nvidia-cuda-nvcc` / `nvvm` / `crt` (a few hundred MB). It reuses the CUDA 13 wheels torch
already installs here (`.venv/.../nvidia`, 3.2 GB). `jax[cuda12]` would pull a second CUDA
stack (~3 GB). It's x86-64 only, so it belongs in its own extra with a platform marker
(e.g. `gpu = ["jax[cuda13]; sys_platform == 'linux' and platform_machine == 'x86_64'"]`),
not in `model` (the Pi must keep resolving). To check on the first run: the bundled `ptxas`
(13.5) with the 13.0 driver (minor-version compatibility should cover it).

**What a GPU step costs (estimate).**
- **Use the plain masked step** (`JaxOptions(compact=False, skip_idle=False)`;
  `--device gpu` sets this). On a GPU each `lax.cond` inside the time loop reads its predicate
  back to the host, and the arithmetic compaction saves is cheap there.
- **Launches.** The compiled step is ~80 fusions, plus ~30 kernels for the ping stage and
  storing the path. That's ~110–120 kernels per step and no host synchronisation except the
  `while` loop's own condition. At ~2–5 µs per kernel (XLA runs loop bodies as command
  buffers / CUDA graphs where it can), that's a floor of **~0.3–0.6 ms per step**, whatever
  the lane count.
- **Arithmetic.** About 2,000 float64 operations per lane-step uncompacted (~370 ns on one
  CPU core). At an H100's ~34 TFLOP/s float64 that's 2.4 µs per step at 40k lanes and 19 µs
  at 320k: negligible.
- **Memory traffic.** About 1–2 KB per lane-step through the fusions: ~0.2 ms per step at
  320k lanes (3.35 TB/s).
- **So a GPU step is ~0.3–0.6 ms up to ~10⁵ lanes, and ~0.5–0.8 ms at 3 × 10⁵.**

Against the 8 CPU devices measured here (filter time per step):

| size | lanes | 8 CPU devices, ms/step | GPU estimate, ms/step | gain |
|---|---|---|---|---|
| 2 mi, 40 trips, N 100 | 4k | 0.19 | 0.3–0.6 | none (slower) |
| 8 mi, 40 trips, N 100 | 4k | 0.18 | 0.3–0.6 | none |
| 2 mi, 160 trips, N 100 | 16k | 0.9 | 0.3–0.6 | 1.5–3× |
| 2 mi, 320 trips, N 100 | 32k | 1.3 | 0.3–0.6 | 2–4× |
| 2 mi, 40 trips, N 1,000 | 40k | 1.5 | 0.3–0.6 | 2.5–5× |
| 2 mi, 320 trips, N 1,000 | 320k | ~13 (extrapolated) | 0.5–0.8 | 15–25× |
| real route 4, 150 trips, N 1,000 (~4,000 steps, 72 elements) | 150k | ~6–8 (extrapolated) | 0.4–0.7 | ~10× |

Why: the GPU's cost is launches (fixed per step), the CPU's is per-lane arithmetic. Below
~10⁴ lanes, 8 CPU cores win. The GPU pays off from ~2 × 10⁴ lanes, and by 10⁵–10⁶ lanes
(N = 1,000 with hundreds of trips, or many layouts batched together) by an order of
magnitude.

**Memory per lane** (GPU): the path is 24 bytes per lane-step (int16 `k` and int8
`mode` / `kind` would make it 16), plus ~1 KB of transient state per lane.

| size | path storage | total |
|---|---|---|
| 2 mi, 320 trips, N 1,000 (968 steps) | 7.4 GB | ~8 GB |
| 8 mi, 160 trips, N 1,000 (~3,800 steps) | 14.6 GB | ~15 GB |
| real route 4, 150 trips, N 1,000 | ~14 GB | ~15 GB |

All fit in 80 GB. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` on a shared GPU (JAX otherwise
takes 75% of it).

**GPU run plan** (one GPU, after `check_gpu_free`):

1. `uv sync --extra model --extra gpu`, then
   `JAX_PLATFORMS=cuda uv run python -c "import jax; print(jax.devices())"`.
2. `uv run pytest tests/test_particle_jax.py` with `JAX_PLATFORMS=cuda` (correctness on
   the GPU; ~2 min).
3. The table sizes:
   `scripts/particle_jax_bench.py iteration --device gpu --backend jax|torch --length-mi … --trips … --particles …`.
   Expect ~0.3–0.6 s per iteration for the 2 mi sizes and ~1.5–2.5 s for 8 mi (torch on the
   GPU: ~2–3 ms per step, so ~2.5 s and ~10 s). ~15 min in all.
4. Big sizes, JAX only: 2 mi with 320 trips and N = 1,000; 8 mi with 160 trips and
   N = 1,000. Expect ~0.6–1 s and ~2.5–3.5 s per iteration, 8–15 GB. ~10 min.
5. If the per-step floor is above ~1 ms, look at the profile (`jax.profiler`) for host
   round trips in the loop.

## What remains

- On the GPU, the statistics and M-step (CPU) become a third of an iteration at 320 trips;
  `path_statistics` on the GPU or in JAX would remove that. Batching several seeds or
  layouts into one GPU call (the floor is per step, not per lane) is the next big gain.
- **Port the queue change's final form.** The other agent's work lands later. The current
  port already has the red-light queue position as it is in `model.py` today (lazy stopping
  hazard, `F(start)` atom, served reds, `1 / S(x)` in the ancestor weights). It's tested
  numerically against torch (hazards, ancestor weights) and in distribution
  (propagation, Geweke). If its formulas change, the change is local to `particle.py`'s
  `_red_cdf`, `_light_point`, `_log_approach_survival` and `_cross`'s light branch, plus
  `from_torch` for any new table: a few hours including re-running the tests.
- The study script (`particle_study.py`) doesn't use the backend switch yet: it would need
  `jx.saem.saem(..., backend=…)`, and `jx.smc.estimate_log_lik` and `jx.forecast.forecast`
  for E3 (one-line swaps each, in a file the other agent is editing).
  `forecast.forecast_pings` (real data) has no JAX version yet.
- More single-core speed is possible but not cheap. Per lane-step the RNG is ~30 ns
  (32-bit uniforms would halve it), and the departure hazard runs for every lane, not only
  waiting ones. float32 would roughly halve the special functions.
- Compile time (9–18 s per fit) could be cached across runs with JAX's persistent
  compilation cache (`jax_compilation_cache_dir`).
- A `ShardedBatch` needs a model without per-trip arrays (the particle model; not the
  discrete chain), and doesn't support `n_pick` (forecasts run unsharded).

## AGENTS.md lines (to add once the queue work is merged)

Under `model/particle/` in Layout:

```
    - `jx/` — the JAX backend of the filtering hot path (tasks/particle-jax.md): `smc.py`
      (`run_filter`: bootstrap / conditional filter with ancestor sampling over the
      `JaxSmcModel` protocol, as one `lax.scan`; `JaxBatch` with each step's pinging trips;
      `ShardedBatch` to split trips over devices; `CrossingCapExceeded`), `particle.py`
      (`JaxParticleModel.from_torch(ParticleSmc)`: per-particle step stages under `vmap`,
      element crossings as `crossing_cap` masked passes, the rare stages compacted),
      `discrete.py` (the discrete chain, for exact checks), `forecast.py`, `saem.py`
      (`saem(..., backend="jax" | "torch")`, `JaxOptions`), `convert.py` (states ↔ torch).
      **`jx/particle.py` must agree with `particle/model.py`**: change both together;
      `test_particle_jax.py` checks hazards and ancestor weights numerically and the step in
      distribution. Importing `jx` turns on `jax_enable_x64`.
```

In Workflow: `jax` (CPU) is in the `model` extra. For a GPU: `uv sync --extra model --extra gpu`
(`jax[cuda13]`, x86-64 Linux only; reuses torch's CUDA 13 wheels), `CUDA_VISIBLE_DEVICES`,
`XLA_PYTHON_CLIENT_PREALLOCATE=false`, and `JaxOptions(compact=False, skip_idle=False)`.
GPU pays off from ~1.5 × 10⁴ lanes (tasks/particle-jax.md).

In scripts: `particle_jax_bench.py` (`iteration` / `table` / `fit`: torch against JAX per
SAEM iteration; `--shards D` uses D host CPU devices; `--device gpu`).

In Gotchas:

```
- **JAX on CPU:** XLA doesn't spread the filter's step over threads; use host devices
  (`XLA_FLAGS=--xla_force_host_platform_device_count=D`, set before importing jax) and a
  `ShardedBatch`. Use `rbg` keys (threefry costs ~2× as much). Each filter program
  compiles in ~3–5 s per batch shape; θ is a leaf, so SAEM iterations don't recompile.
- In the JAX filter, a lane whose step needs more crossing passes than `n_cross` raises
  `CrossingCapExceeded`; raise `max_step_ft` / `n_cross` for layouts with tightly packed
  elements, never ignore it.
```
