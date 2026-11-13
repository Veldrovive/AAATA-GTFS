"""A JAX backend for the particle model's filtering hot path (tasks/particle-jax.md).

The torch filters (`particle.smc`) are overhead-bound: every 1 s step is ~100
small kernels and ~10 host synchronisations, from data-dependent shapes where
steps cross elements. Here one step is a pure, static-shape function, time
runs through `jax.lax.scan`, and a whole pass (bootstrap or conditional
filter with ancestor sampling, plus the traceback) is one compiled program.

- `filter`: the generic bootstrap / conditional filter (`run_filter`) over the
  `JaxSmcModel` protocol, with `JaxBatch` (the padded trips plus, per step,
  the trips that ping) and explicit PRNG keys.
- `particle`: the particle model (`JaxParticleModel`, built from a torch
  `ParticleSmc`): a per-particle step under `vmap`, with element crossings as
  a fixed number of masked passes (`crossing_cap`; overflows are counted).
- `discrete`: the discrete chain (`JaxDiscreteModel`), for exact checks.
- `forecast`: forward simulation from the filtered states.
- `saem`: PGAS-SAEM with a `backend="jax" | "torch"` switch; the statistics,
  Gibbs draws and M-step stay in torch / numpy.
- `convert`: torch `TripBatch` / `PState` <-> JAX.

Importing this package turns on `jax_enable_x64` (float64, as the torch code).
"""

import jax

jax.config.update("jax_enable_x64", True)
