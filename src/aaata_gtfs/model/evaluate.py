"""Scoring and summarising fits, shared by `scripts/fit_shape.py` and `scripts/fit_network.py`.

Forecasts are scored from every held-out ping against the observed later ping
nearest each horizon (a bus that has reached the end is scored there), with a
constant-speed baseline; the observed pings are noisy, so the scores include
the observation noise.
"""

import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

from aaata_gtfs.config import LOCAL_TZ
from aaata_gtfs.model.chain import FTPS_PER_MPH, ModelParams
from aaata_gtfs.model.data import TripObservations, make_batch
from aaata_gtfs.model.forward import ForwardModel, ParameterSource
from aaata_gtfs.model.simulate import (
    HorizonScore, combine_scores, mean_phase_duration_s, ping_targets, score_forecasts, segment_speeds_mph,
)

REPO = Path(__file__).resolve().parents[3]


def parse_time(value: str) -> float:
    t = datetime.fromisoformat(value)
    return (t if t.tzinfo else t.replace(tzinfo=LOCAL_TZ)).timestamp()


def code_version() -> str:
    """The git commit this ran from, with "-dirty" if the tree had changes."""
    repo = REPO
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def origins(trips: list[TripObservations]) -> tuple[np.ndarray, np.ndarray]:
    """Every ping as a forecast origin: (trip index, step)."""
    return (np.concatenate([np.full(len(t.steps), b) for b, t in enumerate(trips)]),
            np.concatenate([t.steps for t in trips]))


def model_scores(model: ForwardModel, theta: ParameterSource, trips: list[TripObservations], horizons: np.ndarray,
                 chunk: int) -> list[HorizonScore]:
    centres = model.layout.cell_centers_ft()
    parts = []
    for i in range(0, len(trips), chunk):
        part = trips[i:i + chunk]
        lags, _, scored = ping_targets(part, *origins(part), horizons, centres[-1])
        needed = np.unique(lags[scored])
        if not len(needed):
            continue
        fc = model.forecast(theta, make_batch(part), needed.tolist())
        lags, truth, scored = ping_targets(part, fc.trip, fc.origin_step, horizons, centres[-1])
        at = np.searchsorted(fc.horizons, np.where(scored, lags, fc.horizons[0]))
        probs = fc.probs[np.arange(len(fc.trip))[:, None], at]
        parts.append(score_forecasts(probs, centres, truth, scored, horizons))
    return combine_scores(parts)


def constant_speed_scores(trips: list[TripObservations], speed_ftps: float, horizons: np.ndarray,
                          end_ft: float) -> list[HorizonScore]:
    """Point forecasts: the last ping plus a constant speed, stopping at the end."""
    trip, origin = origins(trips)
    y = np.concatenate([t.dist_ft for t in trips])
    lags, truth, scored = ping_targets(trips, trip, origin, horizons, end_ft)
    pred = np.minimum(y[:, None] + speed_ftps * lags, end_ft)
    out = []
    for k, h in enumerate(horizons):
        m = scored[:, k]
        err = pred[m, k] - truth[m, k]
        # A point forecast's CRPS is its absolute error; it has no interval.
        mae = float(np.abs(err).mean()) if m.any() else float("nan")
        out.append(HorizonScore(int(h), int(m.sum()), mae, mae, float(err.mean()) if m.any() else float("nan"),
                                float("nan")))
    return out


def summarise(name: str, params: ModelParams, model: ForwardModel, timepoints: list[int]) -> None:
    layout = model.layout
    speeds = segment_speeds_mph(params, layout)
    print(f"{name}: noise σ {params.sigma_ft:.1f} ft, outliers {params.outlier:.2%}; segment speed (mph) median "
          f"{np.median(speeds):.1f}, range {speeds.min():.1f}–{speeds.max():.1f}")
    if params.queue_entry is not None:
        print(f"  queue: entered on {np.median(params.queue_entry):.1%} of moving steps (median over segments), "
              f"mean queue {1 / params.queue_exit:.0f} s")
    if params.p_hold is not None:
        print(f"  holds: P(hold | early) {params.p_hold[timepoints].round(2).tolist()} at the timepoints")
    if params.crawl_probs is not None:
        print(f"  crawl: {params.crawl_probs.round(3).tolist()} (cells per step), "
              f"{params.crawl_probs @ np.arange(len(params.crawl_probs)) * layout.cell_ft / FTPS_PER_MPH:.1f} mph")
    if params.light_queue_entry is not None:
        print(f"  light approaches ({params.light_queue_ft:g} ft): queue entered on "
              f"{np.median(params.light_queue_entry):.1%} of steps (median over lights; range "
              f"{params.light_queue_entry.min():.1%}–{params.light_queue_entry.max():.1%}), "
              f"mean queue {1 / params.light_queue_exit:.0f} s")
    if len(layout.lights):
        wait = mean_phase_duration_s(params.light_pi, params.light_q)
        print(f"  lights: P(red) median {np.median(params.p_red):.2f}, mean wait | red median {np.median(wait):.0f} s, "
              f"delay per pass median {np.median(params.p_red * wait):.1f} s")
    if len(layout.stops) > 1:
        # The first stop is never arrived at.
        dwell = mean_phase_duration_s(params.dwell_pi, params.dwell_q)[1:]
        p_stop = params.p_stop[1:]
        print(f"  stops: P(stop) median {np.median(p_stop):.2f}, mean dwell | stop median {np.median(dwell):.0f} s, "
              f"delay per pass median {np.median(p_stop * dwell):.1f} s")




def print_forecast_table(results: dict[str, list[HorizonScore]]) -> None:
    """Forecast scores by horizon, one column per model."""
    print("mean |forecast median − observed| (ft), 80% interval coverage, CRPS (ft)")
    print(f"{'h (s)':>6} {'n':>6}  " + "  ".join(f"{n:>24}" for n in results))
    horizons = [s.horizon_s for s in next(iter(results.values()))]
    for k, h in enumerate(horizons):
        row = [results[n][k] for n in results]
        cells = "  ".join(f"{s.median_abs_ft:7.0f} ({s.coverage:4.2f}) {s.crps_ft:7.0f}".rjust(24) for s in row)
        print(f"{h:6d} {row[0].n:6d}  {cells}")
