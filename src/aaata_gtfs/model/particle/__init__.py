"""The particle bus position model, fitted by PGAS-SAEM (tasks/particle-model.md).

A continuous-position version of the bus position model whose latent path is
simulated rather than computed on a grid: log-normal 1 s steps per segment,
a queued mode, lights with a per-cycle red time and a uniform wait (waited
for at a log-normal queue position `Q` short of the light), stops with
log-normal dwells and a per-stop hold probability `p_hold_j` at every stop,
outlier-contaminated normal observations. Filters run in JAX; everything
else is numpy.

- `layout`: elements at exact distances (`ParticleLayout`).
- `params`: `ParticleParams` with physical-unit summaries.
- `simulate`: the exact simulator (numpy; the reference definition of the
  model), with every latent choice recorded.
- `data`: `ParticleTrip` (a scheduled departure at every stop), the padded
  `TripBatch`, and real trips prepared and split as the grid model's
  (`real_trips`, `split_trips`).
- `tables`: per-element arrays and episode-length tables (numpy).
- `smc`: the generic bootstrap filter and conditional filter with ancestor
  sampling over the `SmcModel` protocol, one compiled program per pass
  (`run_filter`, `estimate_log_lik`), optionally split over devices.
- `model`: the particle model under that protocol (`ParticleModel`; waits
  integrated out as departure hazards, where a bus stops for a red as a
  stopping hazard, semi-Markov ancestor weights).
- `stats`: complete-data sufficient statistics (with Gibbs draws of what a
  path leaves open) and the closed-form M-step (numpy).
- `saem`: the PGAS-SAEM loop over a `Family` (`ParticleFamily`), and
  `start_values` for fits from several starts.
- `forecast`: position forecasts by simulating forward from the filter, and
  sample-based scores.
- `discrete`: the grid model's chain under the same protocol (exact checks).
- `study`: simulation-study setup and recovery errors.

Importing the package turns on float64 in JAX (`jax_enable_x64`), which the
filters need. Needs the `model` extra (for jax), not torch.
"""

import jax

jax.config.update("jax_enable_x64", True)

from aaata_gtfs.model.particle.data import ParticleTrip, TripBatch, batch_of  # noqa: E402
from aaata_gtfs.model.particle.forecast import forecast, forecast_horizons, score_samples  # noqa: E402
from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout, build_particle_layout  # noqa: E402
from aaata_gtfs.model.particle.model import ParticleModel, State  # noqa: E402
from aaata_gtfs.model.particle.params import ParticleParams, random_params, uninformed_params  # noqa: E402
from aaata_gtfs.model.particle.saem import (  # noqa: E402
    FitOptions, ParticleFamily, SaemConfig, SaemResult, saem, start_values,
)
from aaata_gtfs.model.particle.simulate import SimPath, simulate_path  # noqa: E402
from aaata_gtfs.model.particle.smc import (  # noqa: E402
    CrossingCapExceeded, estimate_log_lik, filter_batch, run_filter,
)

__all__ = [
    "CrossingCapExceeded",
    "FitOptions",
    "ParticleElement",
    "ParticleFamily",
    "ParticleLayout",
    "ParticleModel",
    "ParticleParams",
    "ParticleTrip",
    "SaemConfig",
    "SaemResult",
    "SimPath",
    "State",
    "TripBatch",
    "batch_of",
    "build_particle_layout",
    "estimate_log_lik",
    "filter_batch",
    "forecast",
    "forecast_horizons",
    "random_params",
    "run_filter",
    "saem",
    "score_samples",
    "simulate_path",
    "start_values",
    "uninformed_params",
]
