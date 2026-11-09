# E021: Decoupling the speed mean and variance in a group

- **Date:** 2026-11-09
- **Status:** running
- **Commit:** (the commit of this entry; each run's log has its `code:` line)
- **Data:** as E019 (2026-10-25 19:16 to 2026-11-08 06:16 local; the cached trips,
  `--start 2026-10-25T19:00 --end 2026-11-08T06:20`). Validation days 2026-11-04 and 11-07.
- **Reference:** E019's `best.pt` (Adam step 200, CRPS 600 s 1,023 ft; L-BFGS added nothing).
- **Machine:** shared 8 × H100, GPU 2 (cap 20 GB) unless busy.

## Question
Should a group's speed distribution have a variance decoupled from its mean, and if so how?
Part A works out what the model couples and tests it against the data, with E019 fixed.
Part B fits the most promising decoupling options, warm-started from E019, and compares them
with the reference on the same fixed validation trips.

## Hypothesis (written before looking)
1. Per second, mean and variance aren't coupled by the parameterisation: a group has a free
   categorical over 0..3 cells (3 degrees of freedom), so variance can move at a fixed mean
   within the integer-lattice limits `[f(1-f), m(3-m)]`. **So the per-second mean/variance
   parameterisation is not the binding coupling**, and adding a dispersion parameter per
   group would change little by itself.
2. The real coupling is in time. Because per-second advances are independent, the spread of
   distance over a 30 s interval on the road is at most `sqrt(30 m(3-m))` cells (≤ 205 ft),
   and the only correlated part is the queue, whose entry is tied to the group's mean and
   whose exit is global. Elements give more. Therefore the model's one-step predictive
   spread should be about right on average (σ ≈ 30–47 ft and the queue have adapted to
   make it so) but **wrong by speed class**: too narrow on fast road segments and in
   long-horizon forecasts (no persistence), maybe too wide at slow speeds where halts are
   mostly iid.
3. Standardised one-step residuals are positively autocorrelated within a trip (speed
   persistence, ~0.1–0.2 at lag 1, cf. the 0.12 speed correlation noted before E001),
   and the model's forecast variance at 300–900 s is too small relative to realised error.
4. Of the options (Part B), I expect per-group queue exit to add little beyond one-step
   likelihood; a sticky fast/slow regime (×2 compute) to gain one-step and mid-horizon
   likelihood and calibration; a trip-level random speed effect (×C) to give the largest
   long-horizon calibration gain, with CRPS changes small because no point forecast
   information is added. A larger `max_advance` changes little.

## Setup
No production code changes. `prototype.py` (a `ForwardModel` subclass that runs the
production `_step` per speed class) and `test_prototype.py` (exactness against dense
`ReferenceChain`s, on small layouts). `e021lib.py` rebuilds E019's network, trips and split
with E019's own recipe (same cache file) and scores models per forecast and trip for paired
bootstrap over trips. `diagnostics.py` is Part A.

```bash
uv run pytest notebook/experiments/E021-speed-dispersion/test_prototype.py
```

### Part A: diagnostics
```bash
cd notebook/experiments/E021-speed-dispersion
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=2 uv run diagnostics.py \
    --device cuda:0 --max-gpu-gb 20 --out runs/diagnostics > runs/diagnostics.log 2>&1
```

The first pass's PIT histogram piles up at low values, which I read as stationary buses being
observed almost exactly while σ is ~47 ft. So a second pass, `diagnostics2.py`, compares on
E019's validation sample the observed and predicted chance of standing still (position change
under 25 ft) and the mean and sd of the speed **given the bus moved at least 100 ft**
(the same conditioning on both sides), by predicted speed; and the spread calibration per group.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=2 uv run diagnostics2.py \
    --device cuda:0 --max-gpu-gb 20 --records runs/diagnostics/one_step_records.npz \
    --out runs/diagnostics/conditional.json > runs/diagnostics2.log 2>&1
```

### Part B (to be specified after Part A; committed before running)

## Results
## Conclusions
