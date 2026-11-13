"""Simulation studies of the particle model: route, truth, trips, recovery errors.

`study_setup` builds the same synthetic route as the discrete study's
`simulate.study_setup` for a seed (so the discrete model can be fitted to
the same trips), then draws the particle model's true parameters and the
no-hold departure times used for schedules.
"""

from dataclasses import dataclass

import numpy as np

from aaata_gtfs.model.chain import ping_steps
from aaata_gtfs.model.layout import Layout
from aaata_gtfs.model.particle.data import ParticleTrip
from aaata_gtfs.model.particle.layout import ParticleLayout, layout_from_discrete
from aaata_gtfs.model.particle.params import ParticleParams, random_params
from aaata_gtfs.model.particle.simulate import nominal_departures, observe, schedules, simulate_path
from aaata_gtfs.model.simulate import Error, synthetic_layout


@dataclass(frozen=True)
class Study:
    layout: ParticleLayout
    discrete_layout: Layout  # the same elements, in 25 ft cells
    truth: ParticleParams
    nominal: np.ndarray  # no-hold departure step of each stop
    timepoints: np.ndarray  # stops marked as timepoints: true p_hold >= 1/2 (and the first)


def study_setup(seed: int, length_mi: float, sigma_ft: float = 20.0) -> tuple[Study, np.random.Generator]:
    """The study for a seed, and its generator positioned to draw trips next."""
    rng = np.random.default_rng(seed)
    length_ft = length_mi * 5280
    dlayout = synthetic_layout(rng, length_ft=length_ft)
    layout = layout_from_discrete(dlayout, length_ft)
    # Queue positions from their own stream, so the other truths are as before they existed.
    truth = random_params(layout, rng, sigma_ft=sigma_ft, q_rng=np.random.default_rng([seed, 7]))
    nominal = nominal_departures(layout, truth, rng)
    timepoints = truth.p_hold >= 0.5
    timepoints[0] = True
    return Study(layout, dlayout, truth, nominal, timepoints), rng


def simulate_trips(study: Study, params: ParticleParams, n: int, rng: np.random.Generator,
                   cadence: tuple[int, int] = (25, 35), linger: int = 60) -> list[ParticleTrip]:
    """Trips with schedules from `schedules`, observed every `cadence` steps
    until `linger` steps after they reach the end."""
    out = []
    for _ in range(n):
        sched = schedules(study.nominal, rng)
        path = simulate_path(study.layout, params, sched, rng, linger=linger)
        steps = np.array(ping_steps(path.n_steps, rng, *cadence))
        y = observe(path, steps, params, study.layout.length_ft, rng)
        out.append(ParticleTrip(steps, y, sched, study.timepoints.copy(), true_dist_ft=path.x.copy(), true_path=path))
    return out


def recovery_errors(fitted: ParticleParams, true: ParticleParams, layout: ParticleLayout) -> dict[str, Error]:
    """Errors in physical units, by parameter group. Speeds are over segments
    of positive length; stop quantities leave out the first stop (never reached)."""
    lengths = layout.segment_lengths_ft()
    used = lengths > 0
    return {
        "speed_mph": Error.of(fitted.moving_speed_mph()[used], true.moving_speed_mph()[used]),
        "speed_mph_length_weighted": Error.of(fitted.moving_speed_mph()[used], true.moving_speed_mph()[used],
                                              lengths[used]),
        "effective_speed_mph": Error.of(fitted.effective_speed_mph()[used], true.effective_speed_mph()[used],
                                        lengths[used]),
        "step_sigma": Error.of(fitted.seg_sigma[used], true.seg_sigma[used]),
        "queue_a": Error.of(fitted.seg_queue[used], true.seg_queue[used]),
        "queue_r": Error.of(np.array([fitted.queue_exit]), np.array([true.queue_exit])),
        "p_red": Error.of(fitted.p_red, true.p_red),
        "median_red_s": Error.of(np.exp(fitted.red_log_mean), np.exp(true.red_log_mean)),
        "red_wait_s": Error.of(fitted.mean_red_wait_s(), true.mean_red_wait_s()),
        "red_tau": Error.of(np.array([fitted.red_tau]), np.array([true.red_tau])),
        "median_red_q_ft": Error.of(fitted.median_red_q_ft(), true.median_red_q_ft()),
        "red_q_sigma": Error.of(np.array([fitted.red_q_sigma]), np.array([true.red_q_sigma])),
        "p_stop": Error.of(fitted.p_stop[1:], true.p_stop[1:]),
        "dwell_s": Error.of(fitted.mean_dwell_s()[1:], true.mean_dwell_s()[1:]),
        "p_hold": Error.of(fitted.p_hold[1:], true.p_hold[1:]),
        "light_delay_s": Error.of(fitted.light_delay_s(), true.light_delay_s()),
        "stop_delay_s": Error.of(fitted.stop_delay_s()[1:], true.stop_delay_s()[1:]),
        "sigma_ft": Error.of(np.array([fitted.sigma_ft]), np.array([true.sigma_ft])),
        "outlier": Error.of(np.array([fitted.outlier]), np.array([true.outlier])),
    }
