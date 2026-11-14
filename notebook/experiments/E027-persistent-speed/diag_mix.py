"""E027 diagnostic: does PGAS mix the AR(1) deviation z on real trips?

At a fit's θ (no M-step), runs `--sweeps` conditional-filter sweeps on the first `--trips`
training trips and reports, per sweep, the share of path seconds whose position changed and
whose z changed, and the correlation over trips of each trip's mean z with its value at the
first sweep (a z path that freezes keeps that near 1). Repeats at ρ forced to 0.99 and 0.95
(τ_z kept), to see how mixing depends on ρ.

    taskset -c 16-31 uv run diag_mix.py --run ar-s45 > runs/diag_mix.txt
"""
import argparse
import os
import pickle
from dataclasses import replace
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="ar-s45")
ap.add_argument("--trips", type=int, default=32)
ap.add_argument("--sweeps", type=int, default=30)
ap.add_argument("--particles", type=int, default=200)
ap.add_argument("--shards", type=int, default=16)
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
from aaata_gtfs.model.particle.smc import filter_batch, run_filter, to_host  # noqa: E402

with open(args.cache, "rb") as f:
    prep = pickle.load(f)
idx = list(range(len(prep.trips)))
tr, _, _ = split_trips(idx, [t.service_date for t in prep.trips], 0.25, 0, {"20261104", "20261107"}, 60)
train = [prep.trips[i] for i in tr if prep.trips[i].steps[-1] <= 7200][:args.trips]
batch = batch_of(train)
fb = filter_batch(batch, args.shards)
valid = np.arange(batch.n_steps + 1)[:, None] <= batch.last[None]
p0 = ParticleParams.from_dict(dict(np.load(Path(__file__).parent / "runs" / "real" / args.run / "params.npz")), "fitted_")
key = jax.random.key(1, impl="rbg")
for rho in (p0.speed_ar_rho, 0.99, 0.95):
    p = replace(p0, speed_ar_rho=rho)
    model = ParticleModel.build(prep.layout, p, 6000.0)
    path = to_host(run_filter(model, fb, args.particles, jax.random.fold_in(key, 0), keep_path=True).path)
    first = None
    print(f"\nρ {rho:.4f}, τ_z {p.speed_ar_tau:.3f}, τ_u {p.speed_trip_tau:.3f}")
    for s in range(1, args.sweeps + 1):
        new = to_host(run_filter(model, fb, args.particles, jax.random.fold_in(key, s), reference=path,
                                 keep_path=True).path)
        dx = ((np.abs(new.x - path.x) > 1e-9) & valid).sum() / valid.sum()
        dz = ((np.abs(new.z - path.z) > 1e-12) & valid).sum() / valid.sum()
        zm = np.where(valid, new.z, 0).sum(0) / valid.sum(0)
        if first is None:
            first = zm
        c = float(np.corrcoef(first, zm)[0, 1])
        if s in (1, 2, 5, 10, 20, 30):
            print(f"sweep {s}: position changed {dx:.3f}, z changed {dz:.3f}, corr(mean z, sweep 1) {c:.3f}, "
                  f"sd of mean z over trips {zm.std():.3f}", flush=True)
        path = new
