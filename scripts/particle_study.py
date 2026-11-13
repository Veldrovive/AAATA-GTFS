"""
Experiments with the particle bus position model (PGAS-SAEM; tasks/particle-model.md).

- `recovery`: simulate trips from random true parameters on a synthetic route
  (the discrete study's route for the seed), fit by PGAS-SAEM from
  uninformed values, report errors in physical units (E1), mixing and cost
  (E2: seconds per iteration, ESS at pings, the share of each path that
  changes, θ trace autocorrelation and settling), held-out log-likelihood per
  observation at the fit and the truth with Monte Carlo SDs (E3), forecasts
  against the truth and a constant-speed baseline (E3), and with `--discrete`
  the discrete model fitted to the same trips by L-BFGS (E4).
- `real`: a fit to one real shape from the database (E5): p_hold per stop
  against timepoint, τ, the queue mode, where buses wait for reds (Q per
  light, the Q–W correlation) and σ; with `--test-trips`, held-out
  log-likelihood and forecasts of the held-out trips' pings against a
  constant-speed baseline (`--compare` another fit's params.npz on them too).

Everything goes to `--out` (JSON, .npz) and stdout. Defaults are small. Needs
the `model` extra. Set OMP_NUM_THREADS / MKL_NUM_THREADS as well as --threads.

Backends (tasks/particle-jax.md): `--backend torch` (the default) runs
everything in torch on one CPU process, as before. `--backend jax` runs the
heavy parts in JAX: PGAS-SAEM's filters (`jx.saem`), the held-out
log-likelihoods (`jx.smc.estimate_log_lik`) and the forecasts
(`jx.forecast`); the statistics, M-step and the discrete comparison stay in
torch / numpy. `--device cpu --shards D` splits the trips over D host CPU
devices (one thread each; give the process D cores); `--device gpu` uses the
one GPU in `CUDA_VISIBLE_DEVICES` (which must be set) with the plain masked
step. The XLA flags are set here, before jax is imported.

`real --starts K` (with `--val-trips`) fits K times from different starting
values (`start_values`: initial σ 15 / 30 / 60 / 120 ft, alternately with
long, rare queued stops), picks the fit with the best held-out
log-likelihood on the validation trips, and reports every start's
validation and test log-likelihood; the test trips are never used to choose.
Each start's fit is saved in `<out>/start<i>/fit.pkl` and reused if present,
so `--only-start i` can run the starts as separate processes (then run the
command without it to select and evaluate); `--prepare-only` just
reconstructs the trips (`all_trips.pkl`, for `--load-trips`).
"""
import os
import argparse
import json
import logging
import math
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs.model.data import TripObservations, make_batch
from aaata_gtfs.model.particle.data import ParticleTrip, batch_of
from aaata_gtfs.model.particle.forecast import forecast, score_samples
from aaata_gtfs.model.particle.layout import ParticleLayout
from aaata_gtfs.model.particle.model import ParticleSmc
from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params
from aaata_gtfs.model.particle.saem import IterationInfo, ParticleFamily, SaemConfig, SaemResult, saem
from aaata_gtfs.model.particle.smc import estimate_log_lik
from aaata_gtfs.model.particle.stats import queue_wait_correlation
from aaata_gtfs.model.particle.study import Study, recovery_errors, simulate_trips, study_setup
from aaata_gtfs.model.evaluate import constant_speed_scores
from aaata_gtfs.model.simulate import (
    HorizonScore, forecast_targets, score_forecasts,
)
from aaata_gtfs.model.particle.forecast import PingForecast, SampleForecast


# ------------------------------------------------------------------ backends


def configure_jax(args: argparse.Namespace) -> None:
    """Environment for JAX, before it's imported (it's imported only by the JAX backend)."""
    if args.backend != "jax":
        return
    if "jax" in sys.modules:
        raise RuntimeError("jax was imported before configure_jax")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={max(args.shards, 1)} "
                                   "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible or "," in visible:
            sys.exit("--device gpu needs CUDA_VISIBLE_DEVICES set to exactly one GPU")
        os.environ["JAX_PLATFORMS"] = "cuda"


class JaxBackend:
    """The JAX versions of the heavy parts, with keys derived from one seed."""

    def __init__(self, args: argparse.Namespace, seed: int) -> None:
        import jax

        from aaata_gtfs.model.particle.jx.saem import JaxOptions

        self.jax = jax
        gpu = args.device == "gpu"
        self.shards = 1 if gpu else max(args.shards, 1)
        self.devices = jax.devices()
        if len(self.devices) < self.shards:
            raise RuntimeError(f"{len(self.devices)} JAX devices, but --shards {self.shards}")
        # On a GPU each `lax.cond` in the time loop reads its predicate back to the host.
        self.options = JaxOptions(shards=self.shards, compact=not gpu, skip_idle=not gpu,
                                  max_step_ft=args.max_step_ft)
        self.seed = seed
        self.key = jax.random.key(seed, impl=self.options.prng_impl)
        self.calls = 0
        print(f"JAX on {len(self.devices)} {self.devices[0].platform} device(s), {self.shards} shard(s)", flush=True)

    def next_key(self):  # noqa: ANN201
        self.calls += 1
        return self.jax.random.fold_in(self.key, self.calls)

    def model(self, layout: ParticleLayout, params: ParticleParams):  # noqa: ANN201
        from aaata_gtfs.model.particle.jx.particle import JaxParticleModel, crossing_cap

        return JaxParticleModel.from_torch(ParticleSmc(layout, params),
                                           n_cross=crossing_cap(layout.positions(), self.options.max_step_ft),
                                           compact=self.options.compact)

    def saem(self, layout: ParticleLayout, start: ParticleParams, trips: list[ParticleTrip], config: SaemConfig,
             seed: int, progress) -> SaemResult:  # noqa: ANN001
        from aaata_gtfs.model.particle.jx.saem import saem as jax_saem

        return jax_saem(ParticleFamily(layout, "cpu"), start, batch_of(trips), config, seed, progress,
                        backend="jax", options=self.options)

    def log_lik(self, params: ParticleParams, layout: ParticleLayout, trips: list[ParticleTrip], n: int,
                repeats: int) -> tuple[np.ndarray, int]:
        """`[repeats, B]` bootstrap estimates, and the number of scored observations."""
        from aaata_gtfs.model.particle.jx.smc import estimate_log_lik, make_jax_batch, make_sharded_batch

        batch = batch_of(trips)
        jb = make_sharded_batch(batch, self.shards) if self.shards > 1 else make_jax_batch(batch)
        ll = estimate_log_lik(self.model(layout, params), jb, n, self.next_key(), repeats,
                              skip_idle=self.options.skip_idle)
        return ll, batch.n_scored()

    def forecast(self, params: ParticleParams, layout: ParticleLayout, trips: list[ParticleTrip],
                 horizons: list[int], n_particles: int, n_samples: int) -> SampleForecast:
        from aaata_gtfs.model.particle.jx.forecast import forecast as jax_forecast
        from aaata_gtfs.model.particle.jx.smc import make_jax_batch

        return jax_forecast(self.model(layout, params), make_jax_batch(batch_of(trips)), horizons, n_particles,
                            n_samples, self.next_key(), devices=self.devices, skip_idle=self.options.skip_idle)

    def forecast_pings(self, params: ParticleParams, layout: ParticleLayout, trips: list[ParticleTrip],
                       max_horizon: int, n_particles: int, n_samples: int) -> PingForecast:
        from aaata_gtfs.model.particle.jx.forecast import forecast_pings as jax_forecast_pings
        from aaata_gtfs.model.particle.jx.smc import make_jax_batch

        return jax_forecast_pings(self.model(layout, params), make_jax_batch(batch_of(trips)), max_horizon,
                                  n_particles, n_samples, params.sigma_ft, params.outlier, layout.length_ft,
                                  self.next_key(), devices=self.devices, skip_idle=self.options.skip_idle)


def jax_backend(args: argparse.Namespace) -> JaxBackend | None:
    """The JAX backend (one per process), or None for torch."""
    global _JAX
    if args.backend != "jax":
        return None
    if _JAX is None:
        _JAX = JaxBackend(args, args.seed if args.sampler_seed is None else args.sampler_seed)
    return _JAX


_JAX: JaxBackend | None = None


def parse_time(value: str) -> float:
    from aaata_gtfs.config import LOCAL_TZ

    t = datetime.fromisoformat(value)
    return (t if t.tzinfo else t.replace(tzinfo=LOCAL_TZ)).timestamp()


# ------------------------------------------------------------------ traces (E2)


def trace_series(trace: list[ParticleParams], layout: ParticleLayout) -> dict[str, np.ndarray]:
    """Scalar summaries of θ at each iteration."""
    lengths = layout.segment_lengths_ft()
    w = lengths / lengths.sum()
    return {
        "sigma_ft": np.array([t.sigma_ft for t in trace]),
        "effective_speed_mph": np.array([t.effective_speed_mph() @ w for t in trace]),
        "moving_speed_mph": np.array([t.moving_speed_mph() @ w for t in trace]),
        "queue_a": np.array([t.seg_queue @ w for t in trace]),
        "queue_r": np.array([t.queue_exit for t in trace]),
        "p_red": np.array([t.p_red.mean() for t in trace]),
        "red_tau": np.array([t.red_tau for t in trace]),
        "red_wait_s": np.array([t.mean_red_wait_s().mean() for t in trace]),
        "median_red_q_ft": np.array([np.median(t.median_red_q_ft()) if len(t.p_red) else np.nan for t in trace]),
        "red_q_sigma": np.array([t.red_q_sigma for t in trace]),
        "p_stop": np.array([t.p_stop[1:].mean() for t in trace]),
        "dwell_s": np.array([t.mean_dwell_s()[1:].mean() for t in trace]),
        "p_hold": np.array([t.p_hold[1:].mean() for t in trace]),
    }


def autocorr_time(x: np.ndarray) -> float:
    """Integrated autocorrelation time (sum of autocorrelations up to the first negative)."""
    x = x - x.mean()
    n = len(x)
    if n < 4 or x.var() == 0:
        return float("nan")
    acf = np.correlate(x, x, "full")[n - 1:] / (x.var() * np.arange(n, 0, -1))
    tau = 1.0
    for k in range(1, n // 2):
        if acf[k] < 0:
            break
        tau += 2 * acf[k]
    return float(tau)


def trace_stats(series: np.ndarray, burn_in: int) -> dict[str, float]:
    """Within the burn-in (γ = 1, a stochastic EM chain): the iteration from
    which the trace stays within 2 sd of its mean over the burn-in's second
    half, and over the window after that, the lag-1 autocorrelation, the
    integrated autocorrelation time and the effective sample size."""
    b = series[:burn_in]
    tail = b[len(b) // 2:]
    m, sd = tail.mean(), tail.std() + 1e-12
    outside = np.flatnonzero(np.abs(b - m) > 2 * sd)
    settle = int(outside[outside < len(b) // 2].max() + 1) if (outside < len(b) // 2).any() else 0
    window = b[settle:]
    lag1 = float(np.corrcoef(window[:-1], window[1:])[0, 1]) if len(window) > 3 and window.std() > 0 else float("nan")
    iat = autocorr_time(window)
    return {"settle_iter": settle + 1, "lag1": lag1, "iat": iat, "ess": len(window) / iat if iat == iat else float("nan"),
            "window": len(window), "final": float(series[-1])}


# ------------------------------------------------------------------ reporting


def error_table(start: ParticleParams, fitted: ParticleParams, true: ParticleParams, layout: ParticleLayout
                ) -> dict[str, dict[str, float]]:
    before, after = recovery_errors(start, true, layout), recovery_errors(fitted, true, layout)
    return {k: {"n": after[k].n, "rmse_start": before[k].rmse, "rmse_fitted": after[k].rmse,
                "bias_fitted": after[k].bias, "mae_fitted": after[k].mae} for k in after}


def print_errors(table: dict[str, dict[str, float]]) -> None:
    print("\n| | n | RMSE start | RMSE fitted | bias fitted |\n|---|---|---|---|---|")
    for k, v in table.items():
        print(f"| {k} | {v['n']} | {v['rmse_start']:.3f} | {v['rmse_fitted']:.3f} | {v['bias_fitted']:+.3f} |")


def hold_table(fitted: ParticleParams, true: ParticleParams | None, result: SaemResult, timepoint: np.ndarray
               ) -> list[dict[str, float]]:
    st = result.stats
    rows = []
    for j in range(len(fitted.p_hold)):
        rows.append({
            "stop": j, "timepoint": bool(timepoint[j]), "p_hold_fitted": float(fitted.p_hold[j]),
            "p_hold_true": float(true.p_hold[j]) if true is not None else float("nan"),
            "arrivals": float(st.stop_arrivals[j]), "early_arrivals": float(st.stop_early[j]),
            "p_stop_fitted": float(fitted.p_stop[j]), "dwell_s_fitted": float(fitted.mean_dwell_s()[j]),
        })
    print("\n| stop | timepoint | p_hold true | p_hold fitted | arrivals | early (informative) |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['stop']} | {int(r['timepoint'])} | {r['p_hold_true']:.2f} | {r['p_hold_fitted']:.2f} | "
              f"{r['arrivals']:.1f} | {r['early_arrivals']:.1f} |")
    return rows


def queue_table(fitted: ParticleParams, true: ParticleParams | None, result: SaemResult, layout: ParticleLayout
                ) -> dict[str, object]:
    """Per light: the median queue position Q (true, fitted), the stretch it
    can reach back over (to the previous element), P(red), the mean red wait,
    and the sampled approaches and reds; and the Q–W correlation diagnostic."""
    st = result.stats
    pos, prev = layout.positions(), layout.previous_positions()
    lights = [i for i, e in enumerate(layout.elements) if e.kind == "light"]
    rows = []
    for j, e in enumerate(lights):
        rows.append({
            "light": j, "dist_ft": float(pos[e]), "room_ft": float(pos[e] - prev[e]),
            "prev_kind": layout.elements[e - 1].kind if e else "start",
            "q_true_ft": float(true.median_red_q_ft()[j]) if true is not None else float("nan"),
            "q_fitted_ft": float(fitted.median_red_q_ft()[j]), "p_red": float(fitted.p_red[j]),
            "red_wait_s": float(fitted.mean_red_wait_s()[j]),
            "approaches": float(st.light_arrivals[j]), "reds": float(st.light_reds[j]),
        })
    within, pooled = queue_wait_correlation(st)
    print(f"\nqueue position: s_Q {fitted.red_q_sigma:.3f}"
          + (f" (true {true.red_q_sigma:.3f})" if true is not None else "")
          + f"; corr(log Q, W) over sampled reds: {within:+.3f} within lights, {pooled:+.3f} pooled")
    print("| light | at ft | room ft | prev | Q true | Q fitted | P(red) | red wait s | approaches | reds |\n"
          "|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['light']} | {r['dist_ft']:.0f} | {r['room_ft']:.0f} | {r['prev_kind']} | {r['q_true_ft']:.0f} | "
              f"{r['q_fitted_ft']:.0f} | {r['p_red']:.2f} | {r['red_wait_s']:.0f} | {r['approaches']:.1f} | "
              f"{r['reds']:.1f} |")
    return {"rows": rows, "red_q_sigma": fitted.red_q_sigma, "qw_corr_within": within, "qw_corr_pooled": pooled}


def print_iterations(info: list[IterationInfo], burn_in: int) -> dict[str, float]:
    secs = np.array([i.seconds for i in info])
    ess = np.array([i.ess for i in info])
    changed = np.array([i.changed for i in info])
    out = {"seconds_per_iter": float(np.median(secs)), "mean_ess_frac": float(ess.mean()),
           "changed_frac_burnin": float(changed[:burn_in].mean()),
           "changed_frac_after": float(changed[burn_in:].mean()) if len(changed) > burn_in else float("nan"),
           "changed_frac_last10": float(changed[-10:].mean())}
    print(f"\nper iteration: {out['seconds_per_iter']:.2f} s; mean ESS/N at pings {out['mean_ess_frac']:.3f}; "
          f"share of path seconds changed: {out['changed_frac_burnin']:.3f} (burn-in), "
          f"{out['changed_frac_after']:.3f} (after), {out['changed_frac_last10']:.3f} (last 10)")
    return out


def scores_dict(scores: list[HorizonScore]) -> list[dict[str, float]]:
    return [asdict(s) for s in scores]


def print_forecasts(results: dict[str, list[HorizonScore]], every: int = 60) -> None:
    names = list(results)
    print("\nmean |forecast median − truth| (ft) (80% coverage), by horizon")
    print("| h (s) | n | " + " | ".join(names) + " |\n|---|---|" + "---|" * len(names))
    first = results[names[0]]
    for k, s0 in enumerate(first):
        if s0.horizon_s % every and k != len(first) - 1:
            continue
        cells = [f"{results[n][k].median_abs_ft:.0f} ({results[n][k].coverage:.2f})" for n in names]
        print(f"| {s0.horizon_s} | {s0.n} | " + " | ".join(cells) + " |")
    print("\nCRPS (ft) by horizon")
    for k, s0 in enumerate(first):
        if s0.horizon_s % every and k != len(first) - 1:
            continue
        print(f"| {s0.horizon_s} | " + " | ".join(f"{results[n][k].crps_ft:.0f}" for n in names) + " |")


def as_observations(trips: list[ParticleTrip]) -> list[TripObservations]:
    """For the shared scoring helpers (only steps, distances and the truth are used)."""
    return [TripObservations(t.steps, t.dist_ft, np.zeros(0, dtype=int), true_dist_ft=t.true_dist_ft) for t in trips]


def held_out_ll(params: ParticleParams, layout: ParticleLayout, trips: list[ParticleTrip], n: int, repeats: int,
                gen: torch.Generator, device: str, jx: "JaxBackend | None" = None) -> dict[str, float]:
    if jx is not None:
        ll, n_scored = jx.log_lik(params, layout, trips, n, repeats)
    else:
        batch = batch_of(trips, device)
        ll = estimate_log_lik(ParticleSmc(layout, params, device), batch, n, gen, repeats).cpu().numpy()  # [R, B]
        n_scored = batch.n_scored()
    per_repeat = ll.sum(1) / n_scored
    # On the likelihood scale: log of the mean estimate per trip.
    pooled = (np.logaddexp.reduce(ll, 0) - math.log(repeats)).sum() / n_scored
    return {"mean": float(per_repeat.mean()), "sd": float(per_repeat.std(ddof=1)) if repeats > 1 else float("nan"),
            "pooled": float(pooled), "repeats": repeats, "particles": n}


# ------------------------------------------------------------------ recovery


def run_saem(layout: ParticleLayout, trips: list[ParticleTrip], start: ParticleParams, args: argparse.Namespace,
             gen: torch.Generator, label: str) -> SaemResult:
    t0 = time.time()

    def progress(k: int, theta: ParticleParams, it: IterationInfo) -> None:
        if k == 1 or k % max(args.iters // 20, 1) == 0:
            print(f"  [{label}] iter {k}: {it.seconds:.2f} s, ESS/N {it.ess:.3f}, changed {it.changed:.3f}, "
                  f"γ {it.gamma:.3f}, σ {theta.sigma_ft:.1f} ft, r {theta.queue_exit:.3f}", flush=True)

    config = SaemConfig(args.particles, args.iters, args.burn_in, args.alpha)
    jx = jax_backend(args)
    if jx is not None:
        seed = args.seed if args.sampler_seed is None else args.sampler_seed
        res = jx.saem(layout, start, trips, config, seed + getattr(args, "start_offset", 0), progress)
    else:
        res = saem(ParticleFamily(layout, args.device_torch), start, batch_of(trips, args.device_torch), config, gen, progress)
    print(f"[{label}] SAEM: {args.iters} iterations in {time.time() - t0:.0f} s", flush=True)
    return res


def recovery(args: argparse.Namespace) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    study, rng = study_setup(args.seed, args.length_mi, args.sigma_ft)
    layout, true = study.layout, study.truth
    train = simulate_trips(study, true, args.trips, rng)
    test = simulate_trips(study, true, args.test_trips, rng)
    print(f"route: {args.length_mi:g} mi, {len(layout.stops)} stops, {len(layout.lights)} lights, "
          f"{layout.n_segments} segments; true p_hold {np.round(true.p_hold, 2).tolist()}")
    print(f"{len(train)} training trips ({sum(len(t.steps) for t in train)} observations, median "
          f"{np.median([t.steps[-1] for t in train]) / 60:.1f} min), {len(test)} held out")
    gen = torch.Generator(device=args.device_torch).manual_seed(args.seed if args.sampler_seed is None else args.sampler_seed)
    summary: dict[str, object] = {"args": {k: str(v) for k, v in vars(args).items()}}
    if args.fitted is not None:  # evaluate a saved fit only
        saved = dict(np.load(args.fitted))
        if not np.allclose(saved["true_seg_mu"], true.seg_mu):
            sys.exit(f"{args.fitted}: its true parameters don't match: check --seed, --length-mi, --sigma-ft")
        fitted = ParticleParams.from_dict(saved, "fitted_")
        summary["fitted_from"] = str(args.fitted)
        evaluate(study, train, test, fitted, args, gen, summary)
        return
    start = replace(uninformed_params(layout))
    res = run_saem(layout, train, start, args, gen, f"seed {args.seed} N {args.particles}")
    fitted = res.params
    summary["errors"] = error_table(start, fitted, true, layout)
    print_errors(summary["errors"])  # pyrefly: ignore[bad-argument-type]
    summary["p_hold"] = hold_table(fitted, true, res, study.timepoints)
    summary["queue"] = queue_table(fitted, true, res, layout)
    summary["iterations"] = print_iterations(res.info, args.burn_in)
    series = trace_series(res.trace, layout)
    summary["traces"] = {k: trace_stats(v, args.burn_in) for k, v in series.items()}
    print("\n| θ summary | settles by iter | lag-1 acf | IAT | ESS (burn-in window) | final | truth |\n|---|---|---|---|---|---|---|")
    true_series = trace_series([true], layout)
    for k, v in summary["traces"].items():  # pyrefly: ignore[missing-attribute]
        print(f"| {k} | {v['settle_iter']} | {v['lag1']:.2f} | {v['iat']:.1f} | {v['ess']:.0f} of {v['window']} | "
              f"{v['final']:.3f} | {true_series[k][0]:.3f} |")
    np.savez(out / "params.npz", allow_pickle=False,
             **{f"true_{k}": v for k, v in true.as_dict().items()},
             **{f"fitted_{k}": v for k, v in fitted.as_dict().items()},
             **{f"trace_{k}": v for k, v in series.items()},
             seconds=np.array([i.seconds for i in res.info]), ess=np.array([i.ess for i in res.info]),
             changed=np.array([i.changed for i in res.info]))

    if not args.no_eval:
        evaluate(study, train, test, fitted, args, gen, summary)
    else:
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
        print(f"\nwrote {out}/summary.json and params.npz")


def evaluate(study: Study, train: list[ParticleTrip], test: list[ParticleTrip], fitted: ParticleParams,
             args: argparse.Namespace, gen: torch.Generator, summary: dict[str, object]) -> None:
    """E3 (and E4 with --discrete): held-out likelihood and forecasts."""
    layout, true, out = study.layout, study.truth, args.out
    print("\nheld-out log-likelihood per observation (bootstrap filter)", flush=True)
    jx = jax_backend(args)
    lls = {name: held_out_ll(th, layout, test, args.ll_particles, args.ll_repeats, gen, args.device_torch, jx)
           for name, th in (("fitted", fitted), ("truth", true))}
    lls["fitted_train"] = held_out_ll(fitted, layout, train, args.ll_particles, max(args.ll_repeats // 2, 2), gen,
                                      args.device_torch, jx)
    lls["truth_train"] = held_out_ll(true, layout, train, args.ll_particles, max(args.ll_repeats // 2, 2), gen,
                                     args.device_torch, jx)
    for k, v in lls.items():
        print(f"  {k:<14} {v['mean']:.4f} ± {v['sd']:.4f} (pooled {v['pooled']:.4f})")
    summary["log_lik"] = lls

    fc_rng = np.random.default_rng([args.seed, 1])
    evals = simulate_trips(study, true, args.eval_trips, fc_rng)
    pilots = simulate_trips(study, true, 50, fc_rng)
    end_ft = layout.length_ft
    speed = float(np.median([
        (end_ft - p.true_dist_ft[0]) / np.argmax(p.true_dist_ft >= end_ft)  # pyrefly: ignore[unsupported-operation]
        for p in pilots
    ]))
    horizons = np.arange(0, args.max_horizon + 1, args.horizon_step)
    obs = as_observations(evals)
    results: dict[str, list[HorizonScore]] = {}
    t0 = time.time()
    for name, th in (("truth", true), ("fit", fitted)):
        if jx is not None:
            fc = jx.forecast(th, layout, evals, horizons.tolist(), args.forecast_particles, args.forecast_samples)
        else:
            fc = forecast(ParticleSmc(layout, th, args.device_torch), batch_of(evals, args.device_torch), horizons.tolist(),
                          args.forecast_particles, args.forecast_samples, gen)
        truth, scored = forecast_targets(obs, fc.trip, fc.origin_step, fc.horizons, end_ft, True)
        results[name] = score_samples(fc.samples, truth, scored, fc.horizons)
    results["constant speed"] = constant_speed_scores(list(obs), speed, horizons, end_ft)
    print(f"\nforecasts: {len(evals)} fresh trips, constant speed {speed / 5280 * 3600:.1f} mph "
          f"({time.time() - t0:.0f} s)")
    if args.discrete:
        results.update(discrete_comparison(study, train, test, evals, horizons, args, summary))
    print_forecasts(results)
    summary["forecasts"] = {k: scores_dict(v) for k, v in results.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwrote {out}/summary.json")


def discrete_comparison(study: Study, train: list[ParticleTrip], test: list[ParticleTrip], evals: list[ParticleTrip],
                        horizons: np.ndarray, args: argparse.Namespace, summary: dict[str, object]
                        ) -> dict[str, list[HorizonScore]]:
    """E4: the discrete model (holds at timepoints: stops with true p_hold >= 1/2)
    fitted by L-BFGS to the same trips; exact held-out log-likelihood and forecasts."""
    from aaata_gtfs.model.fit import fit_lbfgs, mean_log_likelihood
    from aaata_gtfs.model.forward import ForwardModel, Parameters

    dl, pl = study.discrete_layout, study.layout
    d_train = [t.to_discrete(pl, dl) for t in train]
    d_test = [t.to_discrete(pl, dl) for t in test]
    d_eval = [t.to_discrete(pl, dl) for t in evals]
    model = ForwardModel(dl)
    theta = Parameters(dl, n_phases=args.phases)
    with torch.no_grad():
        theta.log_sigma.fill_(math.log(48.0))
    t0 = time.time()
    history = fit_lbfgs(model, theta, d_train, max_iter=args.discrete_iter)
    ll = {"train": mean_log_likelihood(model, theta, d_train), "held_out": mean_log_likelihood(model, theta, d_test),
          "evaluations": len(history), "seconds": time.time() - t0}
    print(f"\ndiscrete model: L-BFGS {len(history)} evaluations in {ll['seconds']:.0f} s; log-lik per observation "
          f"train {ll['train']:.4f}, held out {ll['held_out']:.4f} (exact)")
    summary["discrete"] = ll
    # Score it as the discrete study does: against the true position's cell
    # centre (its forecasts are distributions over cell centres, so a
    # continuous truth would never fall on one of its point masses).
    centres = dl.cell_centers_ft()
    d_eval = [replace(t, true_dist_ft=centres[np.minimum((t.true_dist_ft // dl.cell_ft).astype(int), dl.end_cell)])
              for t in d_eval if t.true_dist_ft is not None]
    end_ft = float(centres[-1])
    np.savez(args.out / "discrete_params.npz", allow_pickle=False, **{k: np.asarray(v) for k, v in asdict(theta.to_params()).items()})
    parts = []
    for i in range(0, len(d_eval), 20):
        part = d_eval[i:i + 20]
        fc = model.forecast(theta, make_batch(part), horizons.tolist())
        truth, scored = forecast_targets(part, fc.trip, fc.origin_step, fc.horizons, end_ft, True)
        parts.append(score_forecasts(fc.probs, dl.cell_centers_ft(), truth, scored, fc.horizons))
    return {"discrete fit": _combine(parts)}


def _combine(parts: list[list[HorizonScore]]) -> list[HorizonScore]:
    """Scores over chunks of trips, weighted by the number scored."""
    out = []
    for scores in zip(*parts):
        n = sum(s.n for s in scores)

        def mean(field: str) -> float:
            return sum(getattr(s, field) * s.n for s in scores if s.n) / n if n else float("nan")

        out.append(HorizonScore(scores[0].horizon_s, n, mean("crps_ft"), mean("median_abs_ft"),
                                mean("median_bias_ft"), mean("coverage")))
    return out


# ------------------------------------------------------------------ real data


def load_real_trips(args: argparse.Namespace) -> tuple[ParticleLayout, list[ParticleTrip]]:
    """One shape's trimmed real trips: from `--load-trips` (a pickle this
    command wrote), else reconstructed from the database (and saved to the
    output directory as all_trips.pkl)."""
    import pickle

    if args.load_trips is not None:
        layout, trips = pickle.loads(args.load_trips.read_bytes())
        print(f"{len(trips)} trips of {layout.key} from {args.load_trips}")
        return layout, trips
    from aaata_gtfs import db
    from aaata_gtfs.config import db_path
    from aaata_gtfs.model.particle.data import particle_by_layout, trim_terminals
    from aaata_gtfs.osm import latest_signals_blob, load_signals
    from aaata_gtfs.queries import data_time_range
    from aaata_gtfs.shapes import GeometryResolver
    from aaata_gtfs.static_gtfs import StaticGtfs
    from aaata_gtfs.trips import reconstruct_from_db

    path = db_path(args.data_path)
    if not path.exists():
        sys.exit(f"no database at {path}")
    blob = latest_signals_blob(args.data_path)
    if blob is None:
        sys.exit("no OSM signals; run scripts/fetch_osm_signals.py first")
    session = db.connect(path, read_only=True)
    data_range = data_time_range(session)
    if data_range is None:
        sys.exit("no positions in the database")
    end = args.end if args.end is not None else data_range[1]
    start = args.start if args.start is not None else max(data_range[0], end - args.days * 86400)
    static = StaticGtfs(session)
    resolver = GeometryResolver(session, static, args.data_path)
    t0 = time.time()
    trajectories = reconstruct_from_db(session, resolver, start, end).trajectories
    groups = particle_by_layout(trajectories, load_signals(blob), static)
    print(f"{len(trajectories)} trajectories (detoured trips excluded) in {len(groups)} layouts, "
          f"{time.time() - t0:.0f} s")
    if args.shape_id is not None:
        groups = [g for g in groups if g[0].key.endswith(f":{args.shape_id}")]
    if not groups:
        sys.exit("no trajectories for that shape")
    layout, trips, _ = max(groups, key=lambda g: len(g[1]))
    if not args.keep_layovers:
        trimmed = [trim_terminals(t, layout.length_ft) for t in trips]
        trips = [t for t in trimmed if t is not None]
    (args.out / "all_trips.pkl").write_bytes(pickle.dumps((layout, trips)))
    return layout, trips


START_SIGMAS_FT = (15.0, 30.0, 60.0, 120.0)


def start_values(base: ParticleParams, k: int, seed: int) -> list[tuple[ParticleParams, dict[str, object]]]:
    """K starting values for a real fit, with a description of each. Start i
    has initial σ `START_SIGMAS_FT[i % 4]`; odd starts also begin with long,
    rare queued stops (r = 0.1, a = 0.02 on every segment; `base` otherwise,
    by default the uninformed values r = 0.5, a = 0.1); starts from the fifth
    on also multiply each segment's median moving speed by a factor
    log-normal(0, 0.2) (seeded by `seed` and i). Everything else is `base`."""
    out = []
    for i in range(k):
        p = replace(base, sigma_ft=START_SIGMAS_FT[i % len(START_SIGMAS_FT)])
        what: dict[str, object] = {"start": i, "sigma_ft": p.sigma_ft}
        if i % 2 == 1:
            p = replace(p, queue_exit=0.1, seg_queue=np.full_like(base.seg_queue, 0.02))
        if i >= len(START_SIGMAS_FT):
            factor = np.random.default_rng([seed, i]).lognormal(0.0, 0.2, len(p.seg_mu))
            p = replace(p, seg_mu=p.seg_mu + np.log(factor))
            what["speed_factor_sd_log"] = 0.2
        what.update(queue_exit=p.queue_exit, queue_entry=float(np.median(p.seg_queue)))
        out.append((p, what))
    return out


def split_trips(trips: list[ParticleTrip], args: argparse.Namespace
                ) -> tuple[list[ParticleTrip], list[ParticleTrip], list[ParticleTrip]]:
    """Train / validation / test, in one random order (seeded by --seed) of
    the trips observed at most --max-steps: the first --max-trips train, the
    next --test-trips test, then the next --val-trips validation (so the test
    trips are the ones a run without validation would hold out)."""
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(trips))
    eligible = [i for i in order if trips[i].steps[-1] <= args.max_steps]
    n, n_test = args.max_trips, args.test_trips
    train = [trips[i] for i in eligible[:n]]
    test = [trips[i] for i in eligible[n: n + n_test]]
    val = [trips[i] for i in eligible[n + n_test: n + n_test + args.val_trips]]
    return train, val, test


def fit_summary(layout: ParticleLayout, fitted: ParticleParams) -> dict[str, float]:
    """The key parameters of a real fit."""
    w = layout.segment_lengths_ft()
    w = w / w.sum()
    return {"sigma_ft": fitted.sigma_ft, "outlier": fitted.outlier, "queue_exit_r": fitted.queue_exit,
            "queue_entry_a_median": float(np.median(fitted.seg_queue[1:])), "red_tau": fitted.red_tau,
            "red_q_sigma": fitted.red_q_sigma, "median_q_ft": float(np.median(fitted.median_red_q_ft())),
            "moving_mph_lw": float(fitted.moving_speed_mph() @ w), "effective_mph_lw": float(fitted.effective_speed_mph() @ w),
            "p_red_median": float(np.median(fitted.p_red))}


def fit_start(layout: ParticleLayout, train: list[ParticleTrip], start: ParticleParams, i: int,
              args: argparse.Namespace, gen: torch.Generator) -> tuple[SaemResult, float]:
    """Start i's fit, from `<out>/start<i>/fit.pkl` if it exists."""
    import pickle

    d = args.out / f"start{i}"
    f = d / "fit.pkl"
    if f.exists():
        res, seconds = pickle.loads(f.read_bytes())
        print(f"start {i}: loaded {f}")
        return res, seconds
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    args.start_offset = 1000 * i  # each start its own sampler stream (JAX)
    res = run_saem(layout, train, start, args, gen, f"{layout.key} start {i}")
    seconds = time.time() - t0
    tmp = d / "fit.pkl.tmp"
    tmp.write_bytes(pickle.dumps((res, seconds)))
    tmp.rename(f)
    return res, seconds


def real(args: argparse.Namespace) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    layout, trips = load_real_trips(args)
    if args.prepare_only:
        print(f"{len(trips)} trips of {layout.key} written to {out}/all_trips.pkl")
        return
    trips, val, test = split_trips(trips, args)
    timepoint = np.mean([t.timepoint for t in trips], 0) >= 0.5
    days = sorted({t.service_date for t in trips if t.service_date})
    print(f"{layout.key}: {layout.length_ft:.0f} ft, {len(layout.stops)} stops ({int(timepoint.sum())} timepoints), "
          f"{len(layout.lights)} lights; {len(trips)} trips ({days[0] if days else '?'}–{days[-1] if days else '?'}), "
          f"{sum(len(t.steps) for t in trips)} observations, median {np.median([t.steps[-1] for t in trips]) / 60:.0f} "
          f"min; {len(val)} validation, {len(test)} test (held out)")
    gen = torch.Generator(device=args.device_torch).manual_seed(
        args.seed if args.sampler_seed is None else args.sampler_seed)
    start = uninformed_params(layout)
    if args.init is not None:  # a warm start from another fit of this layout
        start = ParticleParams.from_dict(dict(np.load(args.init)), "fitted_")
    if args.init_sigma is not None:
        start = replace(start, sigma_ft=args.init_sigma)
    split = {"train": len(trips), "validation": len(val), "test": len(test), "seed": args.seed,
             "train_observations": sum(len(t.steps) for t in trips),
             "validation_observations": sum(len(t.steps) for t in val),
             "test_observations": sum(len(t.steps) for t in test)}
    starts_summary: list[dict[str, object]] | None = None
    precomputed: dict[str, dict[str, float]] | None = None
    best = 0
    if args.starts > 1 or args.only_start is not None:
        if not val:
            sys.exit("--starts needs --val-trips (the starts are compared on the validation trips)")
        starts = start_values(start, max(args.starts, (args.only_start or 0) + 1), args.seed)
        todo = range(args.starts) if args.only_start is None else [args.only_start]
        fits = {i: fit_start(layout, trips, starts[i][0], i, args, gen) for i in todo}
        if args.only_start is not None:
            print(f"start {args.only_start} done")
            return
        print("\nheld-out log-likelihood per observation of each start (bootstrap filter)", flush=True)
        jx = jax_backend(args)
        starts_summary = []
        for i, (res, seconds) in fits.items():
            row: dict[str, object] = {**starts[i][1], "seconds": seconds,
                                      "validation": held_out_ll(res.params, layout, val, args.ll_particles,
                                                                args.ll_repeats, gen, args.device_torch, jx),
                                      "test": held_out_ll(res.params, layout, test, args.ll_particles,
                                                          args.ll_repeats, gen, args.device_torch, jx),
                                      "fitted": fit_summary(layout, res.params)}
            starts_summary.append(row)
        best = max(range(len(starts_summary)),
                   key=lambda i: starts_summary[i]["validation"]["mean"])  # pyrefly: ignore[bad-index]
        print("\n| start | initial σ | initial r / a | validation | test | σ ft | ε | r | a median | τ | s_Q |"
              "\n|---|---|---|---|---|---|---|---|---|---|---|")
        for i, r in enumerate(starts_summary):
            v, t, f = r["validation"], r["test"], r["fitted"]
            print(f"| {i}{' *' if i == best else ''} | {r['sigma_ft']:.0f} | {r['queue_exit']:.2f} / "  # pyrefly: ignore
                  f"{r['queue_entry']:.2f} | {v['mean']:.4f} ± {v['sd']:.4f} | {t['mean']:.4f} ± {t['sd']:.4f} | "  # pyrefly: ignore
                  f"{f['sigma_ft']:.1f} | {f['outlier']:.4f} | {f['queue_exit_r']:.3f} | "  # pyrefly: ignore
                  f"{f['queue_entry_a_median']:.4f} | {f['red_tau']:.3f} | {f['red_q_sigma']:.3f} |")  # pyrefly: ignore
        print(f"chosen by validation log-likelihood: start {best}")
        res = fits[best][0]
        precomputed = {"fit": starts_summary[best]["test"]}  # pyrefly: ignore[bad-assignment]
    else:
        res = run_saem(layout, trips, start, args, gen, layout.key)
    fitted = res.params
    print(f"\nσ {fitted.sigma_ft:.1f} ft, outliers {fitted.outlier:.3f}, τ {fitted.red_tau:.3f}, queue exit r "
          f"{fitted.queue_exit:.3f}, queue entry a: median {np.median(fitted.seg_queue[1:]):.3f} "
          f"(range {fitted.seg_queue[1:].min():.3f}–{fitted.seg_queue[1:].max():.3f})")
    w = layout.segment_lengths_ft()
    print(f"moving speed (length-weighted) {fitted.moving_speed_mph() @ (w / w.sum()):.1f} mph, effective "
          f"{fitted.effective_speed_mph() @ (w / w.sum()):.1f} mph; P(red) median {np.median(fitted.p_red):.2f}, "
          f"mean red wait median {np.median(fitted.mean_red_wait_s()):.0f} s; P(stop) median "
          f"{np.median(fitted.p_stop):.2f}, dwell median {np.median(fitted.mean_dwell_s()):.0f} s")
    rows = hold_table(fitted, None, res, timepoint)
    queue = queue_table(fitted, None, res, layout)
    iters = print_iterations(res.info, args.burn_in)
    ph = fitted.p_hold[1:]
    print(f"\np_hold (stops after the first): {np.mean(ph < 0.1):.0%} below 0.1, {np.mean(ph > 0.9):.0%} above 0.9; "
          f"timepoints mean {fitted.p_hold[timepoint][1:].mean() if timepoint[1:].any() else float('nan'):.2f}, "
          f"others mean {fitted.p_hold[~timepoint].mean() if (~timepoint).any() else float('nan'):.2f}")
    series = trace_series(res.trace, layout)
    summary: dict[str, object] = {
        "args": {k: str(v) for k, v in vars(args).items()}, "layout": layout.key, "trips": len(trips),
        "split": split,
        "params": {k: v.tolist() for k, v in fitted.as_dict().items()}, "p_hold": rows, "queue": queue,
        "iterations": iters, "traces": {k: trace_stats(v, args.burn_in) for k, v in series.items()},
        "trip_ids": [t.trip_id for t in trips], "service_dates": [t.service_date for t in trips],
        "test_trip_ids": [t.trip_id for t in test], "test_service_dates": [t.service_date for t in test],
        "val_trip_ids": [t.trip_id for t in val], "val_service_dates": [t.service_date for t in val],
    }
    if starts_summary is not None:
        summary["starts"] = starts_summary
        summary["chosen_start"] = best
    summary["fitted_summary"] = fit_summary(layout, fitted)
    import pickle

    (out / "trips.pkl").write_bytes(pickle.dumps((layout, trips, test, val) if val else (layout, trips, test)))
    np.savez(out / "params.npz", allow_pickle=False, **{f"fitted_{k}": v for k, v in fitted.as_dict().items()},
             **{f"trace_{k}": v for k, v in series.items()})
    np.savez_compressed(out / "path.npz", **{name: f.cpu().numpy() for name, f in res.path.tensors()})
    if test:
        evaluate_real(layout, trips, test, fitted, args, gen, summary, precomputed)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwrote {out}/summary.json, params.npz, path.npz and trips.pkl")


def evaluate_real(layout: ParticleLayout, train: list[ParticleTrip], test: list[ParticleTrip], fitted: ParticleParams,
                  args: argparse.Namespace, gen: torch.Generator, summary: dict[str, object],
                  precomputed: dict[str, dict[str, float]] | None = None) -> None:
    """Held-out log-likelihood per observation (`precomputed` ones reused),
    and forecasts of the held-out trips' later pings (predictive
    distributions of the observation) against a constant-speed baseline, by
    horizon. With `--compare`, also another fit."""
    from aaata_gtfs.model.particle.forecast import forecast_pings, score_ping_forecasts

    fits = {"fit": fitted}
    if args.compare is not None:
        fits["compare"] = ParticleParams.from_dict(dict(np.load(args.compare)), "fitted_")
    print("\nheld-out log-likelihood per observation (bootstrap filter)", flush=True)
    jx = jax_backend(args)
    lls = {name: (precomputed or {}).get(name)
           or held_out_ll(th, layout, test, args.ll_particles, args.ll_repeats, gen, args.device_torch, jx)
           for name, th in fits.items()}
    for k, v in lls.items():
        print(f"  {k:<10} {v['mean']:.4f} ± {v['sd']:.4f} (pooled {v['pooled']:.4f})")
    summary["log_lik"] = lls
    bins = list(range(0, args.max_horizon + 1, args.horizon_step)) + [args.max_horizon + args.horizon_step]
    bins = [1] + bins[1:]
    batch = batch_of(test, args.device_torch)
    results: dict[str, list[HorizonScore]] = {}
    t0 = time.time()
    pf = None
    for name, th in fits.items():
        if jx is not None:
            pf = jx.forecast_pings(th, layout, test, args.max_horizon, args.forecast_particles, args.forecast_samples)
        else:
            pf = forecast_pings(ParticleSmc(layout, th, args.device_torch), batch, args.max_horizon,
                                args.forecast_particles, args.forecast_samples, th.sigma_ft, th.outlier,
                                layout.length_ft, gen)
        results[name] = score_ping_forecasts(pf.samples, pf.observed_ft, pf.horizon, bins)
    assert pf is not None
    speed = float(np.median([(t.dist_ft[-1] - t.dist_ft[0]) / (t.steps[-1] - t.steps[0]) for t in train]))
    origin_y = np.array([test[b].dist_ft[np.searchsorted(test[b].steps, o)] for b, o in zip(pf.trip, pf.origin_step)])
    pred = np.minimum(origin_y + speed * pf.horizon, layout.length_ft)
    cs = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pf.horizon >= lo) & (pf.horizon < hi)
        err = pred[m] - pf.observed_ft[m]
        cs.append(HorizonScore(lo, int(m.sum()), float(np.abs(err).mean()), float(np.abs(err).mean()),
                               float(err.mean()), float("nan")))
    results["constant speed"] = cs
    print(f"\nforecasts of {len(test)} held-out trips' pings ({len(pf.horizon)} origin–ping pairs per fit), "
          f"constant speed {speed / 5280 * 3600:.1f} mph ({time.time() - t0:.0f} s); horizon bins of "
          f"{args.horizon_step} s, labelled by their start")
    print_forecasts(results, args.horizon_step * 2)
    summary["forecasts"] = {k: scores_dict(v) for k, v in results.items()}


def main() -> None:
    from aaata_gtfs.config import DATA_PATH

    parser = argparse.ArgumentParser(description="Experiments with the particle model (PGAS-SAEM).")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--sampler-seed", type=int,
                        help="Seed of the sampler, if not --seed (several chains on the same data)")
    common.add_argument("--particles", type=int, default=50, help="Particles per trip in PGAS (default: 50)")
    common.add_argument("--iters", type=int, default=60, help="SAEM iterations (default: 60)")
    common.add_argument("--burn-in", type=int, default=30, help="Iterations with γ = 1 (default: 30)")
    common.add_argument("--alpha", type=float, default=0.7, help="γ_k = (k - burn_in)^-alpha after (default: 0.7)")
    common.add_argument("--threads", type=int, default=4, help="torch CPU threads (default: 4)")
    common.add_argument("--backend", choices=("torch", "jax"), default="torch",
                        help="Filters in torch (default) or JAX (SAEM, log-likelihoods, forecasts)")
    common.add_argument("--device", choices=("cpu", "gpu"), default="cpu",
                        help="JAX: host CPU devices or the one GPU in CUDA_VISIBLE_DEVICES (default: cpu)")
    common.add_argument("--shards", type=int, default=1,
                        help="JAX on CPU: split the trips over this many host devices, one thread each (default: 1)")
    common.add_argument("--max-step-ft", type=float, default=300.0,
                        help="JAX: the longest one-second step the crossing passes allow for (default: 300)")
    common.add_argument("--out", type=Path, required=True, help="Output directory")

    rec = sub.add_parser("recovery", parents=[common], help="E1–E4 on simulated trips")
    rec.add_argument("--length-mi", type=float, default=2.0)
    rec.add_argument("--trips", type=int, default=20, help="Training trips (default: 20)")
    rec.add_argument("--test-trips", type=int, default=10, help="Held-out trips (default: 10)")
    rec.add_argument("--sigma-ft", type=float, default=20.0, help="True observation noise (default: 20 ft)")
    rec.add_argument("--no-eval", action="store_true", help="Skip held-out likelihood and forecasts")
    rec.add_argument("--fitted", type=Path, help="Evaluate this run's params.npz instead of fitting (same seed etc.)")
    rec.add_argument("--ll-particles", type=int, default=1000, help="Bootstrap particles for held-out likelihood")
    rec.add_argument("--ll-repeats", type=int, default=4, help="Independent bootstrap runs (default: 4)")
    rec.add_argument("--eval-trips", type=int, default=20, help="Fresh trips for forecasts (default: 20)")
    rec.add_argument("--forecast-particles", type=int, default=500)
    rec.add_argument("--forecast-samples", type=int, default=200)
    rec.add_argument("--max-horizon", type=int, default=600, help="Longest forecast horizon, s (default: 600)")
    rec.add_argument("--horizon-step", type=int, default=30)
    rec.add_argument("--discrete", action="store_true", help="Also fit the discrete model by L-BFGS (E4)")
    rec.add_argument("--discrete-iter", type=int, default=100, help="L-BFGS iterations (default: 100)")
    rec.add_argument("--phases", type=int, default=8, help="Discrete model phases (default: 8)")

    rl = sub.add_parser("real", parents=[common], help="E5: a small fit to one real shape")
    rl.add_argument("--data-path", type=Path, default=DATA_PATH, help=f"Data directory (default: {DATA_PATH})")
    rl.add_argument("--start", type=parse_time, help="ISO-8601 (local if naive)")
    rl.add_argument("--end", type=parse_time, help="ISO-8601 (local if naive; default: the latest data)")
    rl.add_argument("--days", type=float, default=3.0, help="Days before --end if no --start (default: 3)")
    rl.add_argument("--shape-id", help="GTFS shape id (default: the one with the most trajectories)")
    rl.add_argument("--max-trips", type=int, default=20)
    rl.add_argument("--max-steps", type=int, default=7200, help="Leave out trips observed longer (s)")
    rl.add_argument("--keep-layovers", action="store_true",
                    help="Keep each trip's initial and terminal layover (trim_terminals drops them by default)")
    rl.add_argument("--load-trips", type=Path, help="all_trips.pkl from an earlier run (skips reconstruction)")
    rl.add_argument("--test-trips", type=int, default=0, help="Held-out trips to evaluate on (default: 0)")
    rl.add_argument("--val-trips", type=int, default=0,
                    help="Validation trips, to choose between --starts (default: 0)")
    rl.add_argument("--starts", type=int, default=1, help="Fits from different starting values (default: 1)")
    rl.add_argument("--only-start", type=int, help="Only fit this start (saved in <out>/start<i>/), then stop")
    rl.add_argument("--prepare-only", action="store_true",
                    help="Only reconstruct the trips (writes all_trips.pkl for --load-trips)")
    rl.add_argument("--init", type=Path, help="Start from this fit's params.npz instead of uninformed values")
    rl.add_argument("--init-sigma", type=float, help="Starting σ (ft), overriding the start's")
    rl.add_argument("--compare", type=Path, help="Another fit's params.npz to evaluate on the held-out trips too")
    rl.add_argument("--ll-particles", type=int, default=2000, help="Bootstrap particles for held-out likelihood")
    rl.add_argument("--ll-repeats", type=int, default=3)
    rl.add_argument("--forecast-particles", type=int, default=500)
    rl.add_argument("--forecast-samples", type=int, default=200)
    rl.add_argument("--max-horizon", type=int, default=600, help="Longest forecast horizon, s (default: 600)")
    rl.add_argument("--horizon-step", type=int, default=30)

    args = parser.parse_args()
    if args.backend == "torch" and args.device == "gpu":
        parser.error("torch's particle filter is slower on a GPU than on one CPU core: use --backend jax")
    args.device_torch = "cpu"  # torch's filters (torch backend), statistics and M-step stay on the CPU
    configure_jax(args)
    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(args.threads)
    if args.command == "recovery":
        recovery(args)
    else:
        real(args)


if __name__ == "__main__":
    main()
