"""The bus position model (Phase 2; design in tasks/bus-position-model.md).

- `layout`: a shape cut into cells, with its stops and lights.
- `chain`: the model as a Markov chain, state by state: parameters, the
  reference transition definition, a simulator and a dense exact likelihood.
- `data`: trajectories as observation series and padded batches.
- `forward`: the batched PyTorch forward pass (needs the `model` extra).
- `fit`: maximum likelihood by gradient.
- `simulate`: simulated trips, recovery errors and forecast scoring.
- `evaluate`: scoring and summarising fits (`fit_shape.py`, `fit_network.py`).
- `network`, `network_params`: the street network shared by routes, built from
  the GTFS shapes, and the model with parameters on it (notebook plan P002).
- `trip_cache`: prepared trips cached by database, settings and code.
- `summary`, `runs`: saved fits in physical units, and back on their data.
- `particle`: a continuous-position version fitted by PGAS-SAEM (a prototype;
  tasks/particle-model.md), with per-stop hold probabilities, a queue position
  per light, and filters in JAX.

`layout`, `chain` and `data` need only numpy; `forward`, `fit`, `network_params`
need torch and `particle` needs jax (both in the `model` extra: `uv sync --extra
model`).
"""

from aaata_gtfs.model.chain import ModelParams, ReferenceChain, default_params, ping_steps
from aaata_gtfs.model.data import ObservationBatch, TripObservations, make_batch, trip_observations
from aaata_gtfs.model.layout import Element, Layout, build_layout

__all__ = [
    "Element",
    "Layout",
    "ModelParams",
    "ObservationBatch",
    "ReferenceChain",
    "TripObservations",
    "build_layout",
    "default_params",
    "make_batch",
    "ping_steps",
    "trip_observations",
]
