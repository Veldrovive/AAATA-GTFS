"""(diag_profile.py: the same, but on the first `--trips` *training* trips, at a fit's θ with τ_z
and ρ varied around their fitted values: is SAEM's fixed point a maximum in them?)

E027 diagnostic: is the held-out log-likelihood of the persistent speed fits limited by the
bootstrap filter's particles (the log of an unbiased estimate is biased down, more so with an
extra latent state), or is the fit really worse? Estimates per observation on the first
`--trips` test trips with N = 1,000 / 4,000 / 16,000 for each fit, and for the AR fits with
their speed parts switched off (the same θ otherwise).

    taskset -c 16-31 uv run diag_ll.py --trips 40 > runs/diag_ll.txt
"""
import argparse
import os
import pickle
import subprocess
from dataclasses import replace
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--trips", type=int, default=40)
ap.add_argument("--shards", type=int, default=16)
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--particles", type=int, default=4000)
ap.add_argument("--run", default="ar-s45")
ap.add_argument("--cache", type=Path, default=Path(
    "/scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108/cache/trips/075d8623a3f54c4959a6202c.pkl"))
args = ap.parse_args()
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={args.shards} "
                           "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import jax  # noqa: E402
import numpy as np  # noqa: E402

from aaata_gtfs.model.particle.data import batch_of, split_trips  # noqa: E402
from aaata_gtfs.model.particle.model import ParticleModel  # noqa: E402
from aaata_gtfs.model.particle.params import ParticleParams  # noqa: E402
from aaata_gtfs.model.particle.smc import CrossingCapExceeded, estimate_log_lik, filter_batch  # noqa: E402

print("code:", subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip())
with open(args.cache, "rb") as f:
    prep = pickle.load(f)
idx = list(range(len(prep.trips)))
tr, _, _ = split_trips(idx, [t.service_date for t in prep.trips], 0.25, 0, {"20261104", "20261107"}, 60)
test = [prep.trips[i] for i in tr if prep.trips[i].steps[-1] <= 7200][:args.trips]
batch = batch_of(test)
fb = filter_batch(batch, args.shards)
n_obs = batch.n_scored()
runs = Path(__file__).parent / "runs" / "real"
key = jax.random.key(0, impl="rbg")
print(f"{len(test)} training trips, {n_obs} scored observations")
p = ParticleParams.from_dict(dict(np.load(runs / args.run / "params.npz")), "fitted_")
print(f"{args.run}: ρ {p.speed_ar_rho:.4f}, τ_z {p.speed_ar_tau:.3f}, τ_u {p.speed_trip_tau:.3f}; N {args.particles}")
print("| τ_z | ρ | log-lik per obs. (mean) | pooled | sd |\n|---|---|---|---|---|")
grid = [(f * p.speed_ar_tau, p.speed_ar_rho) for f in (0.25, 0.5, 0.75, 1.0, 1.25)]
grid += [(p.speed_ar_tau, r) for r in (0.99, 0.995)] + [(0.0, 0.0)]
for tau, rho in grid:
    q = replace(p, speed_ar_tau=tau, speed_ar_rho=rho)
    cap = 3000.0
    while True:
        try:
            ll = estimate_log_lik(ParticleModel.build(prep.layout, q, cap), fb, args.particles,
                                  jax.random.fold_in(key, 7), args.repeats)
            break
        except CrossingCapExceeded:
            cap *= 2
    per = ll.sum(1) / n_obs
    pooled = (np.logaddexp.reduce(ll, 0) - np.log(args.repeats)).sum() / n_obs
    print(f"| {tau:.3f} | {rho:.4f} | {per.mean():.4f} | {pooled:.4f} | {per.std(ddof=1):.4f} |", flush=True)
