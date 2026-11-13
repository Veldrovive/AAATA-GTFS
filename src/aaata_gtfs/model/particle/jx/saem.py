"""PGAS-SAEM (`particle.saem`) with a backend switch: the E-step's filters in JAX or torch.

`saem(..., backend="jax")` runs the conditional particle filter with
ancestor sampling in JAX and everything else as the torch version does:
the path is converted to a torch `PState` / `DState` for the family's
sufficient statistics (with their Gibbs draws, torch / numpy) and M-step.
`backend="torch"` calls `particle.saem.saem` unchanged. Both return a
`particle.saem.SaemResult` (paths as torch states), so callers can switch.

The JAX model is rebuilt from the family's torch model at each θ (the hazard
tables are the torch model's); its static shape (the layout, `nmax`, the
crossing cap) doesn't change, so one compiled program serves every
iteration.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import jax
import numpy as np
import torch

from aaata_gtfs.model.particle import saem as torch_saem
from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.discrete import DiscreteFamily, DiscreteSmc
from aaata_gtfs.model.particle.jx.convert import to_torch
from aaata_gtfs.model.particle.jx.discrete import discrete_model
from aaata_gtfs.model.particle.jx.particle import MAX_STEP_FT, JaxParticleModel, JRefAux, crossing_cap
from aaata_gtfs.model.particle.jx.smc import (
    JaxBatch, JaxSmcModel, ShardedBatch, make_jax_batch, make_sharded_batch, run_filter,
)
from aaata_gtfs.model.particle.model import ParticleSmc, PState, RefAux
from aaata_gtfs.model.particle.saem import IterationInfo, ParticleFamily, SaemConfig, SaemResult, gamma
from aaata_gtfs.model.particle.stats import path_statistics


@jax.jit
def _reference_aux(model: JaxParticleModel, path: Any, last: jax.Array) -> JRefAux:
    return model.reference_aux(path, last)


@dataclass(frozen=True)
class JaxOptions:
    """How the JAX backend runs."""

    shards: int = 1  # split the trips over this many devices (host CPU devices, or GPUs)
    prng_impl: str = "rbg"  # jax.random key implementation ("rbg" is ~2× cheaper than threefry on CPU)
    max_step_ft: float = MAX_STEP_FT  # sizes the crossing passes (`crossing_cap`)
    compact: bool = True  # run the rare stages of a step on gathered subsets of lanes (`lax.cond`)
    skip_idle: bool = True  # skip the ping stage at steps where no trip pings (`lax.cond`)
    # On a GPU each `lax.cond` in the time loop reads its predicate back to the host: turn both off there.


def jax_model(family: Any, torch_model: Any, batch: TripBatch, options: JaxOptions) -> JaxSmcModel[Any]:
    """The JAX version of a family's torch model."""
    if isinstance(torch_model, ParticleSmc):
        cap = crossing_cap(torch_model.layout.positions(), options.max_step_ft)
        return JaxParticleModel.from_torch(torch_model, n_cross=cap, compact=options.compact)
    if isinstance(torch_model, DiscreteSmc):
        return discrete_model(torch_model.chain, batch)
    raise TypeError(f"no JAX version of {type(torch_model).__name__} ({type(family).__name__})")


def jax_batch(batch: TripBatch, options: JaxOptions) -> JaxBatch | ShardedBatch:
    return make_jax_batch(batch) if options.shards <= 1 else make_sharded_batch(batch, options.shards)


@dataclass(frozen=True)
class Timing:
    """Where one iteration's time went (s)."""

    filter: float
    statistics: float  # conversion, statistics with their Gibbs draws, M-step


def saem(
    family: Any,
    init: Any,
    batch: TripBatch,
    config: SaemConfig,
    seed: int,
    callback: Callable[[int, Any, IterationInfo], None] | None = None,
    backend: Literal["jax", "torch"] = "jax",
    options: JaxOptions = JaxOptions(),
    timings: list[Timing] | None = None,
) -> SaemResult[Any, Any, Any]:
    """PGAS-SAEM as `particle.saem.saem`, with the filters on `backend`.
    `seed` seeds the torch generator (statistics' Gibbs draws; everything
    with `backend="torch"`) and the JAX key. `timings`, if given, gets one
    `Timing` per iteration (JAX backend)."""
    gen = torch.Generator(device=batch.device).manual_seed(seed)
    if backend == "torch":
        return torch_saem.saem(family, init, batch, config, gen, callback)
    if family.__class__ not in (ParticleFamily, DiscreteFamily):
        raise TypeError(f"the JAX backend supports ParticleFamily and DiscreteFamily, not {type(family).__name__}")
    if isinstance(family, DiscreteFamily) and options.shards > 1:
        raise ValueError("the discrete chain holds per-trip arrays: run it unsharded")
    key = jax.random.key(seed, impl=options.prng_impl)
    jb = jax_batch(batch, options)
    theta = init
    tm = family.model(theta)
    path = run_filter(jax_model(family, tm, batch, options), jb, config.n_particles, jax.random.fold_in(key, 0),
                      keep_path=True, skip_idle=options.skip_idle).path
    last = jax.numpy.asarray(batch.last.cpu().numpy().astype(np.int32))
    valid = np.arange(batch.n_steps + 1)[:, None] <= batch.last.cpu().numpy()[None]
    averaged: Any = None
    trace: list[Any] = []
    info: list[IterationInfo] = []
    for k in range(1, config.n_iter + 1):
        t0 = time.perf_counter()
        tm = family.model(theta)
        jm = jax_model(family, tm, batch, options)
        res = run_filter(jm, jb, config.n_particles, jax.random.fold_in(key, k), reference=path, keep_path=True,
                         skip_idle=options.skip_idle)
        new = res.path
        t1 = time.perf_counter()
        moved = np.abs(np.asarray(jm.positions(new)) - np.asarray(jm.positions(path))) > 1e-9
        changed = float((moved & valid).sum()) / float(valid.sum())
        new_t = to_torch(new, batch.device)
        if isinstance(family, ParticleFamily):
            # The reference's episode departures from JAX (the torch version is a Python loop over steps).
            assert isinstance(jm, JaxParticleModel) and isinstance(tm, ParticleSmc) and isinstance(new_t, PState)
            aux = _reference_aux(jm, new, last)
            ref_aux = RefAux(torch.as_tensor(np.array(aux.departure), dtype=torch.long, device=batch.device),
                             torch.as_tensor(np.array(aux.censored), device=batch.device))
            stats: Any = path_statistics(tm, new_t, batch, ref_aux, gen)
        else:
            stats = family.statistics(tm, new_t, batch, gen)
        g = gamma(k, config.burn_in, config.alpha)
        averaged = stats if averaged is None else averaged.blend(stats, g)
        theta = family.m_step(averaged)
        t2 = time.perf_counter()
        it = IterationInfo(t2 - t0, float(np.nanmean(res.ess)), changed, g)
        if timings is not None:
            timings.append(Timing(t1 - t0, t2 - t1))
        trace.append(theta)
        info.append(it)
        path = new
        if callback is not None:
            callback(k, theta, it)
    assert averaged is not None
    return SaemResult(theta, trace, info, to_torch(path, batch.device), averaged)
