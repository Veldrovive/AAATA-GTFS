"""An interactive web app for visualising the particle bus position model.

A FastAPI backend (`app.create_app`, one router per feature in `routers/`)
serves the React frontend built from `web/` and a JSON + binary API. Run it
with `scripts/viz_app.py`; README "Visualiser".

- `adapter`: **the only module that imports the particle model**; layouts,
  parameters, simulation, the filter loop, forecasts and smoothed paths,
  returning numpy arrays and frozen dataclasses.
- `registry`: which models are offered (`--models-dir`, `--model`) and
  building them, cached.
- `state`: caches of trips and filter runs, and the limit on concurrent
  computations; `limits`: the caps on every request.
- `schemas`: pydantic request and response models; `binpack`: the compact
  binary format bulky arrays are sent in.

Needs the `viz` extra (fastapi, uvicorn, and jax for the particle model; not torch).
"""
