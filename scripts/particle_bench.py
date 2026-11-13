"""Benchmark PGAS-SAEM iterations of the particle model (tasks/particle-model.md, "JAX: design and benchmarks").

    uv run scripts/particle_bench.py iteration --trips 40 --particles 100 --shards 8
    uv run scripts/particle_bench.py table --shards 8 --out bench.jsonl   # every size, each in its own process

`iteration` times SAEM iterations on `study.py`'s simulated route (seed 0,
`--length-mi`, `--trips`): the first iteration (including compiling the
filters) separately from the steady state, the filter's share, and the peak
memory; one JSON line. `table` runs the sizes below on 1 and `--shards` CPU
devices in subprocesses (so each has its own peak memory) and prints a
markdown table.

`--shards D` splits the trips over D host CPU devices
(`--xla_force_host_platform_device_count`, one thread each; XLA's intra-op
threading is off): give the process D cores (`taskset`). `--device gpu` runs
on the one GPU in `CUDA_VISIBLE_DEVICES` (check it's free first: AGENTS.md;
needs the `gpu` extra) with the plain masked step.
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import time

SIZES = [  # (length_mi, trips, particles)
    (2.0, 40, 100), (2.0, 160, 100), (2.0, 320, 100), (8.0, 40, 100), (2.0, 40, 1000),
]


def configure(args: argparse.Namespace) -> None:
    """Environment for JAX, before importing it."""
    if args.device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={max(args.shards, 1)} "
                                   "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    else:
        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            sys.exit("--device gpu needs CUDA_VISIBLE_DEVICES set to one free GPU")
        os.environ["JAX_PLATFORMS"] = "cuda"
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def iteration(args: argparse.Namespace) -> dict[str, object]:
    """Time `--iters` SAEM iterations after the first."""
    import jax
    import numpy as np

    from aaata_gtfs.model.particle.data import batch_of
    from aaata_gtfs.model.particle.params import uninformed_params
    from aaata_gtfs.model.particle.saem import FitOptions, IterationInfo, ParticleFamily, SaemConfig, saem
    from aaata_gtfs.model.particle.study import simulate_trips, study_setup

    study, rng = study_setup(args.seed, args.length_mi)
    batch = batch_of(simulate_trips(study, study.truth, args.trips, rng))
    info: list[IterationInfo] = []
    t0 = time.perf_counter()
    first: list[float] = []

    def tick(k: int, theta: object, it: IterationInfo) -> None:
        if k == 1:
            first.append(time.perf_counter() - t0)  # the bootstrap filter, both compiles and one iteration
        info.append(it)

    config = SaemConfig(args.particles, args.iters + 1, args.iters + 1)
    saem(ParticleFamily(study.layout), uninformed_params(study.layout), batch, config, args.seed, tick,
         FitOptions.for_device(args.device, args.shards))
    steady = info[1:]
    out: dict[str, object] = {
        "device": args.device, "shards": args.shards, "length_mi": args.length_mi, "trips": args.trips,
        "particles": args.particles, "steps": batch.n_steps, "lanes": batch.size * args.particles,
        "first_s": round(first[0], 3), "s_per_iter": round(float(np.median([i.seconds for i in steady])), 4),
        "filter_s": round(float(np.median([i.filter_seconds for i in steady])), 4),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    }
    if args.device == "gpu":
        peak = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")
        out["gpu_peak_mb"] = None if peak is None else round(peak / 2**20)
    return out


def table(args: argparse.Namespace) -> None:
    """Every size on 1 and `--shards` devices, each in a fresh process."""
    rows = []
    for length, trips, particles in SIZES:
        for shards in sorted({1, args.shards}):
            cmd = [sys.executable, __file__, "iteration", "--length-mi", str(length), "--trips", str(trips),
                   "--particles", str(particles), "--iters", str(args.iters), "--device", args.device,
                   "--shards", str(shards)]
            print(" ".join(cmd[2:]), flush=True)
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode:
                print(res.stderr[-2000:], flush=True)
                continue
            row = json.loads(res.stdout.strip().splitlines()[-1])
            rows.append(row)
            print(json.dumps(row), flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
    print("\n| route | trips | N | lanes | steps | devices | s/iter | filter s/iter | first iteration s | peak MB |\n"
          "|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['length_mi']:g} mi | {r['trips']} | {r['particles']} | {r['lanes']} | {r['steps']} | "
              f"{r['shards']} | {r['s_per_iter']:.3f} | {r['filter_s']:.3f} | {r['first_s']:.1f} | {r['peak_rss_mb']} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    common.add_argument("--shards", type=int, default=1, help="Host CPU devices to split the trips over")
    common.add_argument("--iters", type=int, default=10, help="Steady-state iterations timed (default: 10)")
    common.add_argument("--out", help="Append results here (JSON lines)")
    it = sub.add_parser("iteration", parents=[common], help="Time SAEM iterations at one size")
    it.add_argument("--seed", type=int, default=0)
    it.add_argument("--length-mi", type=float, default=2.0)
    it.add_argument("--trips", type=int, default=40)
    it.add_argument("--particles", type=int, default=100)
    sub.add_parser("table", parents=[common], help="Every size, on 1 and --shards devices")
    args = parser.parse_args()
    configure(args)
    if args.command == "iteration":
        print(json.dumps(iteration(args)))
    else:
        table(args)


if __name__ == "__main__":
    main()
