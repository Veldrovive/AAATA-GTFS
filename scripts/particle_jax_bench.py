"""Benchmark the JAX particle filters against torch (tasks/particle-jax.md).

    uv run scripts/particle_jax_bench.py iteration --backend jax --trips 40 --particles 100 --shards 8
    uv run scripts/particle_jax_bench.py table --out bench.jsonl      # every size, each in its own process
    uv run scripts/particle_jax_bench.py fit --backend jax --out fit_jax.json   # seed 0, 40 trips, 400 iterations

`iteration` times PGAS-SAEM iterations on `study.py`'s simulated route
(`--length-mi`, `--trips`, seed 0): the first iteration (compile time for
JAX) separately from the steady state, and the peak resident memory; one
JSON line. `table` runs the sizes of the plan in subprocesses (so each has
its own peak memory) and prints a markdown table. `fit` runs a whole fit and
reports recovery errors and the held-out log-likelihood (bootstrap filter,
2,000 particles, 5 repeats, on 20 held-out trips), as `particle_study.py
recovery` does for E1/E3.

Threads: `--shards D` splits the trips over D host CPU devices
(`--xla_force_host_platform_device_count`, one thread each; XLA's
intra-op threading is turned off). torch uses `--torch-threads`.
`--device gpu` runs on a GPU instead (JAX: the CUDA backend, `--shards` =
number of GPUs; torch: cuda); it needs the CUDA build of jaxlib.
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path


def configure(args: argparse.Namespace) -> None:
    """Environment for JAX and torch, before importing either."""
    if args.device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={max(args.shards, 1)} "
                                   "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    else:
        os.environ["JAX_PLATFORMS"] = "cuda"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(args.torch_threads)


def options(args: argparse.Namespace):  # noqa: ANN201
    """JAX options: on a GPU, no `lax.cond` in the time loop (each would read its predicate back to the host)."""
    from aaata_gtfs.model.particle.jx.saem import JaxOptions

    gpu = args.device == "gpu"
    return JaxOptions(shards=args.shards, compact=not gpu, skip_idle=not gpu)


def peak_rss_mb() -> float:
    """Peak resident memory (host; on a GPU see `gpu_peak_mb`)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def gpu_peak_mb(backend: str) -> float | None:
    """Peak device memory on the first GPU, if the backend reports it."""
    if backend == "torch":
        import torch

        return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    import jax

    stats = jax.devices()[0].memory_stats() or {}
    peak = stats.get("peak_bytes_in_use")
    return None if peak is None else peak / 2**20


def setup(args: argparse.Namespace):  # noqa: ANN201 (imports after configure)
    import numpy as np
    import torch

    from aaata_gtfs.model.particle.data import batch_of
    from aaata_gtfs.model.particle.study import simulate_trips, study_setup

    torch.set_num_threads(args.torch_threads)
    study, rng = study_setup(args.seed, args.length_mi)
    train = simulate_trips(study, study.truth, args.trips, rng)
    test = simulate_trips(study, study.truth, args.test_trips, rng) if args.test_trips else []
    # With JAX the filter runs on the GPU and the statistics / M-step (small, host-side) stay on the CPU.
    dev = "cuda" if args.device == "gpu" and getattr(args, "backend", "torch") == "torch" else "cpu"
    return study, train, test, batch_of(train, dev), dev, np


def iteration(args: argparse.Namespace) -> dict[str, object]:
    """Time `--iters` SAEM iterations (after the first, which includes compiling)."""
    from aaata_gtfs.model.particle.jx.saem import Timing, saem
    from aaata_gtfs.model.particle.params import uninformed_params
    from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig

    study, _, _, batch, dev, np = setup(args)
    t0 = time.perf_counter()
    timings: list[Timing] = []
    seconds: list[float] = []

    def tick(k: int, theta: object, it: object) -> None:
        seconds.append(time.perf_counter())

    config = SaemConfig(args.particles, args.iters + 1, args.iters + 1)
    saem(ParticleFamily(study.layout, dev), uninformed_params(study.layout), batch, config, args.seed, tick,
         backend=args.backend, options=options(args), timings=timings)
    # The first filter (bootstrap) and the first conditional one include compiling (JAX).
    first = seconds[0] - t0
    steady = np.diff(seconds)
    out: dict[str, object] = {
        "backend": args.backend, "device": args.device, "shards": args.shards, "torch_threads": args.torch_threads,
        "length_mi": args.length_mi, "trips": args.trips, "particles": args.particles,
        "steps": batch.n_steps, "lanes": batch.size * args.particles,
        "first_s": round(first, 3), "s_per_iter": round(float(np.median(steady)), 4),
        "s_per_iter_mean": round(float(steady.mean()), 4), "peak_rss_mb": round(peak_rss_mb()),
    }
    if args.device == "gpu":
        out["gpu_peak_mb"] = gpu_peak_mb(args.backend)
    if timings:
        out["filter_s"] = round(float(np.median([t.filter for t in timings[1:]])), 4)
        out["statistics_s"] = round(float(np.median([t.statistics for t in timings[1:]])), 4)
    return out


SIZES = [  # (length_mi, trips, particles)
    (2.0, 40, 100), (2.0, 160, 100), (2.0, 320, 100), (8.0, 40, 100), (2.0, 40, 1000),
]


def table(args: argparse.Namespace) -> None:
    """Every size with torch and JAX (1 and `--shards` devices), each in a fresh process."""
    runs = []
    for length, trips, particles in SIZES:
        common = ["--length-mi", str(length), "--trips", str(trips), "--particles", str(particles),
                  "--iters", str(args.iters), "--device", args.device]
        runs.append(common + ["--backend", "torch", "--torch-threads", "1"])
        runs.append(common + ["--backend", "jax", "--shards", "1"])
        if args.shards > 1:
            runs.append(common + ["--backend", "jax", "--shards", str(args.shards)])
    rows = []
    for extra in runs:
        cmd = [sys.executable, __file__, "iteration", *extra]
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
    print_table(rows)


def print_table(rows: list[dict]) -> None:
    print("\n| route | trips | N | lanes | steps | torch s/iter | JAX 1 dev s/iter (first) | JAX D dev s/iter (first) "
          "| speedup 1 / D | peak MB torch / JAX 1 / JAX D |\n|---|---|---|---|---|---|---|---|---|---|")
    keys = sorted({(r["length_mi"], r["trips"], r["particles"]) for r in rows}, key=lambda k: (k[2], k[0], k[1]))
    for k in keys:
        same = [r for r in rows if (r["length_mi"], r["trips"], r["particles"]) == k]
        t = next((r for r in same if r["backend"] == "torch"), None)
        j1 = next((r for r in same if r["backend"] == "jax" and r["shards"] == 1), None)
        jd = next((r for r in same if r["backend"] == "jax" and r["shards"] > 1), None)
        ref = same[0]

        def cell(r: dict | None) -> str:
            return "–" if r is None else f"{r['s_per_iter']:.3f} ({r['first_s']:.1f})"

        speed = " / ".join("–" if (t is None or r is None) else f"{t['s_per_iter'] / r['s_per_iter']:.1f}×"
                           for r in (j1, jd))
        mem = " / ".join("–" if r is None else str(r["peak_rss_mb"]) for r in (t, j1, jd))
        torch_cell = "–" if t is None else f"{t['s_per_iter']:.3f}"
        print(f"| {k[0]:g} mi | {k[1]} | {k[2]} | {ref['lanes']} | {ref['steps']} | {torch_cell} | {cell(j1)} | "
              f"{cell(jd)} | {speed} | {mem} |")


def fit(args: argparse.Namespace) -> None:
    """A whole fit (seed, trips, iterations as E1) and its held-out log-likelihood (as E3)."""
    import jax

    from aaata_gtfs.model.particle.jx.particle import JaxParticleModel
    from aaata_gtfs.model.particle.jx.saem import saem
    from aaata_gtfs.model.particle.jx.smc import estimate_log_lik, make_jax_batch, make_sharded_batch
    from aaata_gtfs.model.particle.model import ParticleSmc
    from aaata_gtfs.model.particle.params import uninformed_params
    from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig
    from aaata_gtfs.model.particle.study import recovery_errors

    study, train, test, batch, dev, np = setup(args)
    from aaata_gtfs.model.particle.data import batch_of

    t0 = time.perf_counter()

    def progress(k: int, theta: object, it: object) -> None:
        if k == 1 or k % 50 == 0:
            print(f"  iter {k}: {it.seconds:.3f} s, ESS/N {it.ess:.3f}, changed {it.changed:.3f}", flush=True)  # type: ignore

    res = saem(ParticleFamily(study.layout, dev), uninformed_params(study.layout), batch,
               SaemConfig(args.particles, args.iters, args.burn_in, args.alpha), args.seed, progress,
               backend=args.backend, options=options(args))
    fit_s = time.perf_counter() - t0
    errors = {k: {"rmse": e.rmse, "bias": e.bias} for k, e in recovery_errors(res.params, study.truth,
                                                                               study.layout).items()}
    # Held-out log-likelihood per observation, with the JAX bootstrap filter for both fits.
    held = batch_of(test)
    jb = make_jax_batch(held) if args.shards <= 1 else make_sharded_batch(held, args.shards)
    lls = {}
    for name, theta in (("fitted", res.params), ("truth", study.truth)):
        jm = JaxParticleModel.from_torch(ParticleSmc(study.layout, theta))
        ll = estimate_log_lik(jm, jb, args.ll_particles, jax.random.key(args.seed + 1, impl="rbg"), args.ll_repeats)
        per = ll.sum(1) / held.n_scored()
        lls[name] = {"mean": float(per.mean()), "sd": float(per.std(ddof=1))}
    out = {"backend": args.backend, "seed": args.seed, "trips": args.trips, "iters": args.iters,
           "particles": args.particles, "fit_s": fit_s, "s_per_iter": fit_s / args.iters,
           "errors": errors, "held_out_ll": lls, "peak_rss_mb": peak_rss_mb(),
           "fitted": {k: np.asarray(v).tolist() for k, v in res.params.as_dict().items()}}
    print(json.dumps({k: v for k, v in out.items() if k != "fitted"}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the JAX particle filters against torch.")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    common.add_argument("--shards", type=int, default=1, help="Devices to split the trips over (JAX)")
    common.add_argument("--torch-threads", type=int, default=1)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--length-mi", type=float, default=2.0)
    common.add_argument("--trips", type=int, default=40)
    common.add_argument("--particles", type=int, default=100)
    common.add_argument("--out", help="Append results here (JSON)")

    it = sub.add_parser("iteration", parents=[common], help="Time SAEM iterations at one size")
    it.add_argument("--backend", choices=("jax", "torch"), default="jax")
    it.add_argument("--iters", type=int, default=10)
    it.add_argument("--test-trips", type=int, default=0)

    tb = sub.add_parser("table", parents=[common], help="Every size, torch and JAX")
    tb.add_argument("--iters", type=int, default=10)

    ft = sub.add_parser("fit", parents=[common], help="A whole fit and its held-out log-likelihood")
    ft.add_argument("--backend", choices=("jax", "torch"), default="jax")
    ft.add_argument("--iters", type=int, default=400)
    ft.add_argument("--burn-in", type=int, default=200)
    ft.add_argument("--alpha", type=float, default=0.7)
    ft.add_argument("--test-trips", type=int, default=20)
    ft.add_argument("--ll-particles", type=int, default=2000)
    ft.add_argument("--ll-repeats", type=int, default=5)

    args = parser.parse_args()
    if args.command == "table":
        args.test_trips = 0
    configure(args)
    if args.command == "iteration":
        print(json.dumps(iteration(args)))
    elif args.command == "table":
        table(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
