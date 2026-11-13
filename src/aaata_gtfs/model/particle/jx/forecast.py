"""Position forecasts from the JAX bootstrap filter (as `particle.forecast`).

At every ping the filter draws `n_samples` states by weight (`n_pick`);
those are simulated forward with no observations, in chunks of origins of a
fixed size (one compiled program; the last chunk is padded), and their
positions recorded at each horizon (`forecast`, returning
`particle.forecast.SampleForecast`) or at each later ping of the trip
(`forecast_pings`, returning `PingForecast`, with the observation noise
added), so the torch scoring functions apply unchanged.

The filter runs on one device (`n_pick` needs an unsharded batch); with
`devices`, the chunks of the forward simulation are dispatched round-robin
over those devices (e.g. host CPU devices) and run in parallel.
"""

from collections.abc import Sequence
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from aaata_gtfs.model.particle.forecast import PingForecast, SampleForecast
from aaata_gtfs.model.particle.jx.smc import CrossingCapExceeded, JaxBatch, JaxSmcModel, run_filter, tree_map


@partial(jax.jit, static_argnames=("n_steps", "n_out"))
def _simulate(model: JaxSmcModel[Any], s: Any, t0: Array, trip: Any, out_index: Array, key: Array,
              n_steps: int, n_out: int) -> tuple[Array, Array]:
    """`[H, R, n]` positions at the horizons (`out_index[h]`: the slot of step
    `h`, or H to skip) from states `s` (`[R, n]`) at steps `t0` (`[R]`)."""
    first = model.positions(s)
    out = jnp.zeros((n_out, *first.shape), dtype=first.dtype)
    out = out.at[out_index[0]].set(first, mode="drop")

    def body(carry: tuple[Any, Array, Array], h: Array) -> tuple[tuple[Any, Array, Array], None]:
        s, out, cut = carry
        s, c = model.step(jax.random.fold_in(key, h), s, t0 + h, trip)
        out = out.at[out_index[h]].set(model.positions(s), mode="drop")
        return (s, out, cut + c.sum(dtype=jnp.int32)), None

    (_, out, cut), _ = jax.lax.scan(body, (s, out, jnp.zeros((), jnp.int32)),
                                    jnp.arange(1, n_steps + 1, dtype=jnp.int32))
    return out, cut


@partial(jax.jit, static_argnames=("n_steps", "n_out"))
def _simulate_slots(model: JaxSmcModel[Any], s: Any, t0: Array, trip: Any, slot: Array, key: Array,
                    n_steps: int, n_out: int) -> tuple[Array, Array]:
    """As `_simulate`, with a slot per origin: `[n_out, R, n]` positions,
    step `h`'s going to `slot[r, h]` (`n_out` = skip)."""
    first = model.positions(s)
    out = jnp.zeros((n_out, *first.shape), dtype=first.dtype)
    lanes = jnp.arange(first.shape[0])

    def body(carry: tuple[Any, Array, Array], h: Array) -> tuple[tuple[Any, Array, Array], None]:
        s, out, cut = carry
        s, c = model.step(jax.random.fold_in(key, h), s, t0 + h, trip)
        out = out.at[slot[:, h], lanes].set(model.positions(s), mode="drop")
        return (s, out, cut + c.sum(dtype=jnp.int32)), None

    (_, out, cut), _ = jax.lax.scan(body, (s, out, jnp.zeros((), jnp.int32)),
                                    jnp.arange(1, n_steps + 1, dtype=jnp.int32))
    return out, cut


def _origins(model: JaxSmcModel[Any], batch: JaxBatch, n_particles: int, n_samples: int, key: Array,
             skip_idle: bool) -> tuple[np.ndarray, np.ndarray, Any]:
    """Every ping's trip, step and `n_samples` filtered states (the first ping's first)."""
    res = run_filter(model, batch, n_particles, key, n_pick=n_samples, skip_idle=skip_idle)
    rows, valid = np.asarray(batch.ping_rows), np.asarray(batch.ping_valid)
    t_idx, p_idx = np.nonzero(valid)
    b_size = batch.size
    trip = np.concatenate([np.arange(b_size), rows[t_idx, p_idx]])
    start = np.concatenate([np.zeros(b_size, dtype=int), t_idx])
    states = tree_map(lambda f0, f: jnp.concatenate([f0, f[t_idx, p_idx]]), res.picks0, res.picks)
    return trip, start, states


def _run_chunks(fn: Any, model: JaxSmcModel[Any], states: Any, start: np.ndarray, trip: np.ndarray, trip_data: Any,
                per_origin: np.ndarray | None, shared: Array | None, key: Array, chunk: int,
                devices: Sequence[Any] | None, **static: int) -> np.ndarray:
    """`[origins, n_out, n]` from `fn` over chunks of origins, round-robin over `devices`."""
    n_origins = len(trip)
    pad = -n_origins % chunk
    sel = np.concatenate([np.arange(n_origins), np.full(pad, n_origins - 1)])
    devs = list(devices) if devices else [None]
    placed = [model if d is None else jax.device_put(model, d) for d in devs]
    pending = []
    for i, lo in enumerate(range(0, n_origins + pad, chunk)):
        idx = sel[lo:lo + chunk]
        args = (tree_map(lambda f: f[idx], states), jnp.asarray(start[idx], dtype=jnp.int32),
                tree_map(lambda f: f[trip[idx]], trip_data),
                jnp.asarray(per_origin[idx]) if per_origin is not None else shared, jax.random.fold_in(key, i))
        d = devs[i % len(devs)]
        if d is not None:
            args = jax.device_put(args, d)
        pending.append(fn(placed[i % len(devs)], *args, **static))  # dispatched asynchronously
    parts = []
    for pos, cut in pending:
        if int(cut):
            raise CrossingCapExceeded(f"{int(cut)} lane-steps crossed more elements than the crossing cap allows")
        parts.append(np.moveaxis(np.asarray(pos), 0, 1))
    return np.concatenate(parts)[:n_origins]


def forecast(model: JaxSmcModel[Any], batch: JaxBatch, horizons: Sequence[int], n_particles: int, n_samples: int,
             key: Array, chunk: int = 256, devices: Sequence[Any] | None = None,
             skip_idle: bool = True) -> SampleForecast:
    """Forecasts from every ping of every trip (including the first)."""
    hs = sorted(set(horizons))
    k_filter, k_sim = jax.random.split(key)
    trip, start, states = _origins(model, batch, n_particles, n_samples, k_filter, skip_idle)
    # Horizon h's slot in the output (len(hs) = skip).
    out_index = np.full(hs[-1] + 1, len(hs), dtype=np.int32)
    out_index[hs] = np.arange(len(hs))
    out = _run_chunks(_simulate, model, states, start, trip, model.trip_data(batch), None, jnp.asarray(out_index),
                      k_sim, chunk, devices, n_steps=hs[-1], n_out=len(hs))
    return SampleForecast(trip, start, np.array(hs), out)


def forecast_pings(model: JaxSmcModel[Any], batch: JaxBatch, max_horizon: int, n_particles: int, n_samples: int,
                   sigma_ft: float, outlier: float, length_ft: float, key: Array, chunk: int = 256,
                   devices: Sequence[Any] | None = None, skip_idle: bool = True) -> PingForecast:
    """As `particle.forecast.forecast_pings`: from every ping, forecasts of
    each later ping of the trip within `max_horizon` steps (positions plus
    the observation noise `(1 - outlier) Normal(0, sigma_ft) + outlier
    Uniform(0, length_ft)`)."""
    k_filter, k_sim, k_noise = jax.random.split(key, 3)
    trip, start, states = _origins(model, batch, n_particles, n_samples, k_filter, skip_idle)
    mask, y = np.asarray(batch.mask), np.asarray(batch.y)
    n_steps = mask.shape[1] - 1
    # Each origin's later pings within the horizon: their slots, by steps ahead.
    h = np.arange(max_horizon + 1)
    steps = start[:, None] + h[None]  # [R, H + 1]
    hit = (h[None] > 0) & (steps <= n_steps) & mask[trip[:, None], np.minimum(steps, n_steps)]
    n_out = max(int(hit.sum(1).max()), 1)
    slot = np.where(hit, np.cumsum(hit, 1) - 1, n_out).astype(np.int32)
    pos = _run_chunks(_simulate_slots, model, states, start, trip, model.trip_data(batch), slot, None, k_sim, chunk,
                      devices, n_steps=max_horizon, n_out=n_out)  # [R, n_out, n]
    r_idx, h_idx = np.nonzero(hit)  # row-major: by origin, then horizon (the slot order)
    x = pos[r_idx, slot[r_idx, h_idx]].astype(float)
    rng = np.random.default_rng(np.asarray(jax.random.key_data(k_noise)).ravel().astype(np.uint32))
    noise = rng.standard_normal(x.shape) * sigma_ft
    samples = np.where(rng.random(x.shape) < outlier, rng.uniform(0, length_ft, x.shape), x + noise)
    return PingForecast(trip[r_idx], start[r_idx], h_idx, y[trip[r_idx], steps[r_idx, h_idx]], samples)
