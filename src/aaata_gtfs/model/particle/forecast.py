"""Position forecasts from the bootstrap filter, and their scores.

At every ping, the filtered particles (resampled to `n_samples` by weight)
are simulated forward with no observations, and their positions recorded at
each horizon. Scores are `simulate.HorizonScore`s with the definitions of
`simulate.score_forecasts` (mean |median - truth|, bias, CRPS, coverage of
the central 80% interval), computed from the samples instead of cell
probabilities.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.smc import S, SmcModel, run_filter
from aaata_gtfs.model.simulate import HorizonScore


@dataclass(frozen=True)
class SampleForecast:
    trip: np.ndarray  # [R] the trip's index in the batch
    origin_step: np.ndarray  # [R]
    horizons: np.ndarray  # [H] steps ahead
    samples: np.ndarray  # [R, H, n_samples] positions (ft)


def forecast(model: SmcModel[S], batch: TripBatch, horizons: Sequence[int], n_particles: int, n_samples: int,
             gen: torch.Generator, chunk: int = 256) -> SampleForecast:
    """Forecasts from every ping of every trip (including the first)."""
    hs = sorted(set(horizons))
    origins: list[tuple[Tensor, int, S]] = []

    def on_ping(rows: Tensor, t: int, s: S, logw: Tensor) -> None:
        pick = torch.multinomial(torch.softmax(logw, 1), n_samples, replacement=True, generator=gen)
        origins.append((rows, t, s.map(lambda f: torch.gather(f, 1, pick))))

    run_filter(model, batch, n_particles, gen, on_ping=on_ping)
    trip = torch.cat([rows for rows, _, _ in origins])
    start = torch.cat([torch.full((len(rows),), t, dtype=torch.long, device=batch.device) for rows, t, _ in origins])
    first = origins[0][2]
    states = type(first)(**{name: torch.cat([getattr(s, name) for _, _, s in origins])
                            for name, _ in first.tensors()})
    # float64: a bus waiting at an element is exactly there, and so are many
    # particles; in float32 the truth would never tie with them.
    out = np.zeros((len(trip), len(hs), n_samples))
    for lo in range(0, len(trip), chunk):
        sl = slice(lo, lo + chunk)
        s = states.map(lambda f: f[sl])
        t0, sched = start[sl], batch.sched[trip[sl]]
        k = 0
        for h in range(hs[-1] + 1):
            if h:
                s = model.step(s, t0 + h, sched, gen)
            if h == hs[k]:
                out[sl, k] = model.positions(s).cpu().numpy()
                k += 1
    return SampleForecast(trip.cpu().numpy(), start.cpu().numpy(), np.array(hs), out)


def score_samples(samples: np.ndarray, truth: np.ndarray, scored: np.ndarray, horizons: np.ndarray,
                  level: float = 0.8) -> list[HorizonScore]:
    """Scores per horizon for samples `[R, H, n]` against `truth` `[R, H]` where `scored`."""
    srt = np.sort(samples, -1).astype(float)
    n = srt.shape[-1]
    median = np.quantile(srt, 0.5, axis=-1)
    low = np.quantile(srt, (1 - level) / 2, axis=-1)
    high = np.quantile(srt, (1 + level) / 2, axis=-1)
    # E|X - X'| from sorted samples: (2 / n²) Σ (2i - n - 1) x_(i).
    weights = (2 * np.arange(1, n + 1) - n - 1) / n**2 * 2
    spread = srt @ weights
    out = []
    for k, h in enumerate(horizons):
        m = scored[:, k]
        if not m.any():
            out.append(HorizonScore(int(h), 0, *[float("nan")] * 4))
            continue
        t = truth[m, k]
        crps = np.abs(srt[m, k] - t[:, None]).mean(-1) - 0.5 * spread[m, k]
        err = median[m, k] - t
        inside = (low[m, k] <= t) & (t <= high[m, k])
        out.append(HorizonScore(int(h), int(m.sum()), float(crps.mean()), float(np.abs(err).mean()),
                                float(err.mean()), float(inside.mean())))
    return out


@dataclass(frozen=True)
class PingForecast:
    """Forecasts of later observed pings (real trips, where there is no true position)."""

    trip: np.ndarray  # [P] the trip's index in the batch
    origin_step: np.ndarray  # [P]
    horizon: np.ndarray  # [P] steps from the origin ping to the target ping
    observed_ft: np.ndarray  # [P] the target ping
    samples: np.ndarray  # [P, n_samples] predicted observations (ft): positions plus the observation noise


def forecast_pings(model: SmcModel[S], batch: TripBatch, max_horizon: int, n_particles: int, n_samples: int,
                   sigma_ft: float, outlier: float, length_ft: float, gen: torch.Generator,
                   chunk: int = 256) -> PingForecast:
    """From every ping, forecasts of each later ping within `max_horizon`
    steps: positions simulated forward from the bootstrap filter, plus the
    observation noise `(1 - outlier) Normal(0, sigma_ft) + outlier
    Uniform(0, length_ft)`, so they're predictive distributions of what the
    feed will report (comparable with the pings themselves)."""
    origins: list[tuple[Tensor, int, S]] = []

    def on_ping(rows: Tensor, t: int, s: S, logw: Tensor) -> None:
        pick = torch.multinomial(torch.softmax(logw, 1), n_samples, replacement=True, generator=gen)
        origins.append((rows, t, s.map(lambda f: torch.gather(f, 1, pick))))

    run_filter(model, batch, n_particles, gen, on_ping=on_ping)
    trip = torch.cat([rows for rows, _, _ in origins])
    start = torch.cat([torch.full((len(rows),), t, dtype=torch.long, device=batch.device) for rows, t, _ in origins])
    first = origins[0][2]
    states = type(first)(**{name: torch.cat([getattr(s, name) for _, _, s in origins])
                            for name, _ in first.tensors()})
    mask = batch.mask.cpu().numpy()
    y_all = batch.y.cpu().numpy()
    n_steps = mask.shape[1] - 1
    rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=gen)))
    out_trip, out_origin, out_h, out_y, out_s = [], [], [], [], []
    trip_np, start_np = trip.cpu().numpy(), start.cpu().numpy()
    for lo in range(0, len(trip), chunk):
        sl = slice(lo, lo + chunk)
        s = states.map(lambda f: f[sl])
        tr, t0 = trip_np[sl], start_np[sl]
        t0_t, sched = start[sl], batch.sched[trip[sl]]
        for h in range(1, max_horizon + 1):
            steps = t0 + h
            ok = steps <= n_steps
            if not ok.any():
                break
            s = model.step(s, t0_t + h, sched, gen)
            hit = np.flatnonzero(ok & mask[tr, np.minimum(steps, n_steps)])
            if not len(hit):
                continue
            x = model.positions(s)[torch.as_tensor(hit, device=batch.device)].cpu().numpy().astype(float)
            noise = rng.standard_normal(x.shape) * sigma_ft
            out_s.append(np.where(rng.random(x.shape) < outlier, rng.uniform(0, length_ft, x.shape), x + noise))
            out_trip.append(tr[hit])
            out_origin.append(t0[hit])
            out_h.append(np.full(len(hit), h))
            out_y.append(y_all[tr[hit], steps[hit]])
    return PingForecast(np.concatenate(out_trip), np.concatenate(out_origin), np.concatenate(out_h),
                        np.concatenate(out_y), np.concatenate(out_s))


def score_ping_forecasts(samples: np.ndarray, observed: np.ndarray, horizon: np.ndarray, bins: Sequence[int],
                         level: float = 0.8) -> list[HorizonScore]:
    """Scores (as `score_samples`) of forecasts of pings, by horizon bin:
    horizons in `[bins[i], bins[i + 1])` are reported as `bins[i]`."""
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (horizon >= lo) & (horizon < hi)
        if not m.any():
            out.append(HorizonScore(int(lo), 0, *[float("nan")] * 4))
            continue
        out.append(score_samples(samples[m][:, None], observed[m][:, None], np.ones((int(m.sum()), 1), dtype=bool),
                                 np.array([lo]), level)[0])
    return out
