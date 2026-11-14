"""E027, simulated part: does a persistent speed state stop the step-spread drift?

Trips simulated on `shp-4-55`'s layout (E019's prepared trips, for the layout
and observed segment speeds only) from a truth with one-second step spread
σ_s = 0.4 on every segment plus a persistent speed state (`--data trip`: a
per-trip log speed factor, sd 0.4, the diagnosis' `s_trip4`; `--data ar`: an
AR(1) deviation, ρ 0.99, τ 0.3), observed every 25–35 s with σ = 45 ft. Fitted
by PGAS-SAEM with σ held at 45 ft (as the diagnosis did), from uninformed values
with the observed segment speeds, by the plain model or a persistent speed
variant (`--fit plain|trip|ar|both`). Prints and saves the step spread's
distribution over segments, the widest step's 1e-6 quantile and the speed
parts after every iteration.

    taskset -c 16-19 uv run sim.py --data trip --fit plain --out runs/sim/trip-plain.npz
"""

import argparse
import os
import pickle
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", choices=("trip", "ar"), required=True)
ap.add_argument("--fit", choices=("plain", "trip", "ar", "both"), required=True)
ap.add_argument("--trips", type=int, default=40)
ap.add_argument("--particles", type=int, default=200)
ap.add_argument("--iters", type=int, default=60)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--cache", type=Path, default=Path(
    "/scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108/cache/trips/7ce2f8b63f6ebdf14170e091.pkl"))
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={args.shards} "
                           "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np  # noqa: E402

from aaata_gtfs.model.chain import ping_steps  # noqa: E402
from aaata_gtfs.model.particle.data import ParticleTrip, batch_of, split_trips  # noqa: E402
from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params  # noqa: E402
from aaata_gtfs.model.particle.saem import FitOptions, ParticleFamily, SaemConfig, observed_speed_start, saem  # noqa: E402
from aaata_gtfs.model.particle.simulate import nominal_departures, observe, schedules, simulate_path  # noqa: E402

TAIL_Z = 4.753
SIGMA_FT = 45.0
commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
print("command:", " ".join(sys.argv), "\ncode:", commit, flush=True)

with open(args.cache, "rb") as f:
    prep = pickle.load(f)
layout = prep.layout
idx = list(range(len(prep.trips)))
tr, _, _ = split_trips(idx, [t.service_date for t in prep.trips], 0.25, 0, {"20261104", "20261107"}, 150)
real_train = [prep.trips[i] for i in tr if prep.trips[i].steps[-1] <= 7200][:20]

# The truth (the diagnosis' `truth_for`): observed segment speeds, σ_s 0.4, a few queues, reds and dwells.
obs = observed_speed_start(uninformed_params(layout), layout, real_train)
nl, ns, n_seg = len(layout.lights), len(layout.stops), layout.n_segments
sig = 0.4
v = np.exp(obs.seg_mu + obs.seg_sigma**2 / 2)
truth = replace(obs, seg_mu=np.log(v) - sig**2 / 2, seg_sigma=np.full(n_seg, sig), seg_queue=np.full(n_seg, 0.02),
                queue_exit=0.15, p_red=np.full(nl, 0.4), red_log_mean=np.full(nl, np.log(45.0)), red_tau=0.3,
                red_q_log_mean=np.full(nl, np.log(100.0)), red_q_sigma=0.6, p_stop=np.full(ns, 0.5),
                dwell_mu=np.full(ns, np.log(12.0)), dwell_sigma=np.full(ns, 0.6), p_hold=np.full(ns, 0.5),
                sigma_ft=SIGMA_FT, outlier=0.01)
truth = (replace(truth, speed_trip_tau=0.4) if args.data == "trip"
         else replace(truth, speed_ar_rho=0.99, speed_ar_tau=0.3))
rng = np.random.default_rng([args.seed, 99])
nominal = nominal_departures(layout, replace(truth, speed_trip_tau=0.0, speed_ar_rho=0.0, speed_ar_tau=0.0), rng)
tp = np.zeros(ns, dtype=bool)
tp[0] = True
trips = []
for _ in range(args.trips):
    sched = schedules(nominal, rng)
    path = simulate_path(layout, truth, sched, rng, linger=30)
    steps = np.array(ping_steps(path.n_steps, rng, 25, 35))
    trips.append(ParticleTrip(steps, observe(path, steps, truth, layout.length_ft, rng), sched, tp.copy()))
print(f"{args.trips} trips simulated ({args.data}); lengths {np.median([t.steps[-1] for t in trips]):.0f} s median",
      flush=True)

start = replace(observed_speed_start(uninformed_params(layout), layout, trips), sigma_ft=SIGMA_FT)
if args.fit in ("trip", "both"):
    start = replace(start, speed_trip_tau=0.2)
if args.fit in ("ar", "both"):
    start = replace(start, speed_ar_rho=0.99, speed_ar_tau=0.2)
rows: list[list[float]] = []
t0 = time.time()


def tail_ft(p: ParticleParams) -> float:
    return float(np.exp(p.seg_mu + TAIL_Z * p.seg_sigma).max())


def progress(k: int, th: ParticleParams, it: object) -> None:
    q = np.quantile(th.seg_sigma, [0.5, 0.9])
    rows.append([k, q[0], q[1], th.seg_sigma.max(), tail_ft(th), th.speed_trip_tau, th.speed_ar_rho, th.speed_ar_tau,
                 th.queue_exit, float(np.median(th.seg_queue)), th.outlier, getattr(it, "ess")])
    print(f"iter {k}: {time.time() - t0:.0f} s, step sd median {q[0]:.3f} 90% {q[1]:.3f} max {th.seg_sigma.max():.3f}, "
          f"tail {tail_ft(th):.0f} ft, τ_u {th.speed_trip_tau:.3f} ρ {th.speed_ar_rho:.4f} τ_z {th.speed_ar_tau:.3f}, "
          f"r {th.queue_exit:.3f}, ε {th.outlier:.3f}, ESS/N {getattr(it, 'ess'):.3f}", flush=True)


res = saem(ParticleFamily(layout, fixed_sigma_ft=SIGMA_FT), start, batch_of(trips),
           SaemConfig(args.particles, args.iters, args.iters), args.seed, progress,
           FitOptions(shards=args.shards, max_step_ft=3000.0))
args.out.parent.mkdir(parents=True, exist_ok=True)
np.savez(args.out, trace=np.array(rows), columns=np.array(
    ["iter", "sd_median", "sd_q90", "sd_max", "tail_ft", "tau_u", "rho", "tau_z", "queue_r", "queue_a_median",
     "outlier", "ess"]), fitted_seg_sigma=res.params.seg_sigma, true_seg_sigma=truth.seg_sigma, code=np.array(commit))
