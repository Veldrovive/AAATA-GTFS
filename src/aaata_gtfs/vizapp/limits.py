"""Caps that keep every request's computation bounded."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_particles: int = 2000
    max_horizon_s: int = 1800
    #: Particles × frames sent for a simulation; frames are thinned beyond it.
    max_sent_values: int = 1_500_000
    max_filter_particles: int = 5000
    #: Longest trip the filter replays (s).
    max_trip_s: int = 3 * 3600
    #: Particles per ping sent for the prior / posterior views.
    max_ping_samples: int = 1000
    max_forecast_s: int = 1800
    max_smooth_particles: int = 300
    max_smooth_paths: int = 10
    max_real_days: float = 7.0
    n_bins: int = 200
    #: Filter runs kept for forecasts.
    max_runs: int = 8
    #: Computations at once (each uses `threads` torch threads).
    max_concurrent: int = 2
    threads: int = 2


LIMITS = Limits()
