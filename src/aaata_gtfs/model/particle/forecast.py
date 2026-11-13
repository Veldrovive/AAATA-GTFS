"""Position forecasts from the bootstrap filter, and their scores.

At every ping the filter draws `n_samples` states by weight (`n_pick`); those
are simulated forward with no observations (in chunks of origins of a fixed
size, one compiled program; with `devices`, the chunks are dispatched
round-robin over them and run in parallel) and their positions recorded `h`
steps ahead. Origins are every ping of every trip, in `forecast_origins`'
order.

- `forecast(…, ahead)`: positions at given steps ahead per origin (`[R, H]`):
  real trips are scored against the observed ping nearest each horizon
  (`simulate.ping_targets`, as the grid model's `evaluate.model_scores`), so
  the steps ahead differ per origin.
- `forecast_horizons`: the same horizons from every origin (simulated trips,
  scored against the true position with `simulate.forecast_targets`).
- `score_samples`: `simulate.HorizonScore`s with the definitions of
  `simulate.score_forecasts` (mean |median − truth|, bias, CRPS, coverage of
  the central 80% interval), from the samples instead of cell probabilities.

Samples are float64: a bus waiting at an element is exactly there, and so are
many particles; in float32 the truth would never tie with them.

`propagate` (every lane's state at every step from given states) is the
building block for replays and tests.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from aaata_gtfs.model.particle.smc import CrossingCapExceeded, FilterBatch, SmcModel, run_filter, tree_map
from aaata_gtfs.model.simulate import HorizonScore


@partial(jax.jit, static_argnames=("n_steps",))
def propagate(model: SmcModel[Any], s: Any, t0: Array, trip: Any, key: Array, n_steps: int) -> tuple[Any, Array]:
    """States after each of steps `t0 + 1 … t0 + n_steps` (`[n_steps, B, N]`)
    from states `s` (`[B, N]`) at steps `t0` (`[B]`), and the number of
    lane-steps cut short by the crossing cap."""
    def body(carry: tuple[Any, Array], h: Array) -> tuple[tuple[Any, Array], Any]:
        s, cut = carry
        s, c = model.step(jax.random.fold_in(key, h), s, t0 + h, trip)
        return (s, cut + c.sum(dtype=jnp.int32)), s

    (_, cut), states = jax.lax.scan(body, (s, jnp.zeros((), jnp.int32)), jnp.arange(1, n_steps + 1, dtype=jnp.int32))
    return states, cut


@partial(jax.jit, static_argnames=("n_steps", "n_out"))
def _simulate_slots(model: SmcModel[Any], s: Any, t0: Array, trip: Any, slot: Array, key: Array,
                    n_steps: int, n_out: int) -> tuple[Array, Array]:
    """`[n_out, R, n]` positions from states `s` (`[R, n]`) at steps `t0`:
    step `h`'s (0 … n_steps) go to `slot[r, h]` (`n_out` = skip)."""
    first = model.positions(s)
    lanes = jnp.arange(first.shape[0])
    out = jnp.zeros((n_out, *first.shape), dtype=first.dtype).at[slot[:, 0], lanes].set(first, mode="drop")

    def body(carry: tuple[Any, Array, Array], h: Array) -> tuple[tuple[Any, Array, Array], None]:
        s, out, cut = carry
        s, c = model.step(jax.random.fold_in(key, h), s, t0 + h, trip)
        out = out.at[slot[:, h], lanes].set(model.positions(s), mode="drop")
        return (s, out, cut + c.sum(dtype=jnp.int32)), None

    (_, out, cut), _ = jax.lax.scan(body, (s, out, jnp.zeros((), jnp.int32)),
                                    jnp.arange(1, n_steps + 1, dtype=jnp.int32))
    return out, cut


def forecast_origins(batch: FilterBatch) -> tuple[np.ndarray, np.ndarray]:
    """Every ping as a forecast origin, in the order `forecast` returns them:
    (trip index, step), each trip's first ping first, then by step."""
    rows, valid = np.asarray(batch.ping_rows), np.asarray(batch.ping_valid)
    t_idx, p_idx = np.nonzero(valid)
    b_size = batch.size
    return (np.concatenate([np.arange(b_size), rows[t_idx, p_idx]]),
            np.concatenate([np.zeros(b_size, dtype=int), t_idx]))


def _origin_states(model: SmcModel[Any], batch: FilterBatch, n_particles: int, n_samples: int, key: Array,
                   skip_idle: bool) -> Any:
    """`n_samples` filtered states at every origin (`forecast_origins`' order)."""
    res = run_filter(model, batch, n_particles, key, n_pick=n_samples, skip_idle=skip_idle)
    t_idx, p_idx = np.nonzero(np.asarray(batch.ping_valid))
    return tree_map(lambda f0, f: jnp.concatenate([f0, f[t_idx, p_idx]]), res.picks0, res.picks)


def forecast(model: SmcModel[Any], batch: FilterBatch, ahead: np.ndarray, n_particles: int, n_samples: int,
             key: Array, chunk: int = 256, devices: Sequence[Any] | None = None,
             skip_idle: bool = True) -> np.ndarray:
    """`[R, H, n_samples]` positions `ahead[r, k]` steps after each origin `r`
    (`forecast_origins`; `ahead < 0`: not wanted, left nan)."""
    ahead = np.asarray(ahead, dtype=int)
    k_filter, k_sim = jax.random.split(key)
    states = _origin_states(model, batch, n_particles, n_samples, k_filter, skip_idle)
    _, start = forecast_origins(batch)
    n_origins, n_h = ahead.shape
    max_ahead = max(int(ahead.max()), 0)
    # Each origin's distinct steps ahead, in output slots.
    wanted = np.zeros((n_origins, max_ahead + 1), dtype=bool)
    r_idx, k_idx = np.nonzero(ahead >= 0)
    wanted[r_idx, ahead[r_idx, k_idx]] = True
    n_out = max(int(wanted.sum(1).max()), 1)
    slot = np.where(wanted, np.cumsum(wanted, 1) - 1, n_out).astype(np.int32)
    trip_data = model.trip_data(batch)
    trip, _ = forecast_origins(batch)
    pad = -n_origins % chunk
    sel = np.concatenate([np.arange(n_origins), np.full(pad, n_origins - 1)])
    devs = list(devices) if devices else [None]
    placed = [model if d is None else jax.device_put(model, d) for d in devs]
    pending = []
    for i, lo in enumerate(range(0, n_origins + pad, chunk)):
        idx = sel[lo:lo + chunk]
        args = (tree_map(lambda f: f[idx], states), jnp.asarray(start[idx], dtype=jnp.int32),
                tree_map(lambda f: f[trip[idx]], trip_data), jnp.asarray(slot[idx]), jax.random.fold_in(k_sim, i))
        d = devs[i % len(devs)]
        if d is not None:
            args = jax.device_put(args, d)
        pending.append(_simulate_slots(placed[i % len(devs)], *args, n_steps=max_ahead, n_out=n_out))  # async
    parts = []
    for pos, cut in pending:
        if int(cut):
            raise CrossingCapExceeded(f"{int(cut)} lane-steps crossed more elements than the crossing cap allows")
        parts.append(np.moveaxis(np.asarray(pos), 0, 1))
    out = np.concatenate(parts)[:n_origins].astype(float)  # [R, n_out, n]
    samples = np.full((n_origins, n_h, n_samples), np.nan)
    samples[r_idx, k_idx] = out[r_idx, slot[r_idx, ahead[r_idx, k_idx]]]
    return samples


@dataclass(frozen=True)
class SampleForecast:
    trip: np.ndarray  # [R] the trip's index in the batch
    origin_step: np.ndarray  # [R]
    horizons: np.ndarray  # [H] steps ahead
    samples: np.ndarray  # [R, H, n_samples] positions (ft)


def forecast_horizons(model: SmcModel[Any], batch: FilterBatch, horizons: Sequence[int], n_particles: int,
                      n_samples: int, key: Array, chunk: int = 256, devices: Sequence[Any] | None = None,
                      skip_idle: bool = True) -> SampleForecast:
    """Forecasts `horizons` steps after every ping of every trip (including the first)."""
    hs = np.array(sorted(set(horizons)))
    trip, start = forecast_origins(batch)
    ahead = np.broadcast_to(hs[None], (len(trip), len(hs)))
    samples = forecast(model, batch, ahead, n_particles, n_samples, key, chunk, devices, skip_idle)
    return SampleForecast(trip, start, hs, samples)


def score_samples(samples: np.ndarray, truth: np.ndarray, scored: np.ndarray, horizons: np.ndarray,
                  level: float = 0.8) -> list[HorizonScore]:
    """Scores per horizon for samples `[R, H, n]` against `truth` `[R, H]` where `scored`."""
    out = []
    for k, h in enumerate(horizons):
        m = scored[:, k]
        if not m.any():
            out.append(HorizonScore(int(h), 0, *[float("nan")] * 4))
            continue
        srt = np.sort(samples[m, k], -1).astype(float)
        n = srt.shape[-1]
        median = np.quantile(srt, 0.5, axis=-1)
        low = np.quantile(srt, (1 - level) / 2, axis=-1)
        high = np.quantile(srt, (1 + level) / 2, axis=-1)
        # E|X - X'| from sorted samples: (2 / n²) Σ (2i - n - 1) x_(i).
        spread = srt @ ((2 * np.arange(1, n + 1) - n - 1) / n**2 * 2)
        t = truth[m, k]
        crps = np.abs(srt - t[:, None]).mean(-1) - 0.5 * spread
        err = median - t
        inside = (low <= t) & (t <= high)
        out.append(HorizonScore(int(h), int(m.sum()), float(crps.mean()), float(np.abs(err).mean()),
                                float(err.mean()), float(inside.mean())))
    return out


def trip_scores(samples: np.ndarray, truth: np.ndarray, scored: np.ndarray, trip: np.ndarray, n_trips: int,
                level: float = 0.8) -> dict[str, np.ndarray]:
    """Per-trip sums of `score_samples`' per-forecast scores, for paired
    comparisons by trip (bootstraps over trips): `[n_trips, H]` arrays `n`
    (forecasts scored), `crps`, `abs_err` (|median − truth|), `err`
    (median − truth) and `inside` (truth in the central `level` interval).
    Dividing the column sums by `n`'s gives `score_samples`' numbers."""
    h = samples.shape[1]
    out = {k: np.zeros((n_trips, h)) for k in ("n", "crps", "abs_err", "err", "inside")}
    for k in range(h):
        m = scored[:, k]
        if not m.any():
            continue
        srt = np.sort(samples[m, k], -1).astype(float)
        n = srt.shape[-1]
        median = np.quantile(srt, 0.5, axis=-1)
        low = np.quantile(srt, (1 - level) / 2, axis=-1)
        high = np.quantile(srt, (1 + level) / 2, axis=-1)
        spread = srt @ ((2 * np.arange(1, n + 1) - n - 1) / n**2 * 2)
        t = truth[m, k]
        b = trip[m]
        err = median - t
        for name, v in (("n", np.ones(len(t))), ("crps", np.abs(srt - t[:, None]).mean(-1) - 0.5 * spread),
                        ("abs_err", np.abs(err)), ("err", err), ("inside", ((low <= t) & (t <= high)).astype(float))):
            np.add.at(out[name][:, k], b, v)
    return out
