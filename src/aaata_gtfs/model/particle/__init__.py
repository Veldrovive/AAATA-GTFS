"""The particle bus position model, fitted by PGAS-SAEM (tasks/particle-model.md).

A continuous-position version of the model whose latent path is simulated
rather than computed on a grid: log-normal 1 s steps per segment, a queued
mode, lights with a per-cycle red time and a uniform wait (waited for at a
log-normal queue position `Q` short of the light), stops with
log-normal dwells and a per-stop hold probability `p_hold_j` at every stop,
outlier-contaminated normal observations.

- `layout`: elements at exact distances (`ParticleLayout`).
- `params`: `ParticleParams` (numpy) with physical-unit summaries.
- `simulate`: the exact simulator (numpy, the reference definition), with
  every latent choice recorded.
- `data`: `ParticleTrip` (a scheduled departure at every stop) and the
  padded `TripBatch`.
- `smc`: the generic bootstrap filter and conditional filter with ancestor
  sampling, over the `SmcModel` protocol, batched over trips × particles.
- `model`: the particle model under that protocol (waits integrated out:
  departure hazards; where a bus stops for a red as a stopping hazard;
  semi-Markov ancestor weights).
- `stats`: complete-data sufficient statistics (with Gibbs draws of what a
  path leaves open) and the closed-form M-step.
- `saem`: the PGAS-SAEM loop over a `Family`.
- `discrete`: the discrete model's chain under the same protocol (for exact
  checks).
- `forecast`: position forecasts by simulating forward from the filter, and
  sample-based scores.
- `study`: simulation-study setup and recovery errors.

`layout`, `params` and `simulate` need only numpy; the rest need torch (the
`model` extra).
"""

from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout, build_particle_layout
from aaata_gtfs.model.particle.params import ParticleParams, random_params, uninformed_params
from aaata_gtfs.model.particle.simulate import SimPath, simulate_path

__all__ = [
    "ParticleElement",
    "ParticleLayout",
    "ParticleParams",
    "SimPath",
    "build_particle_layout",
    "random_params",
    "simulate_path",
    "uninformed_params",
]
