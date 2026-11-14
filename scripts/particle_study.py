"""
Fits of the particle bus position model by PGAS-SAEM (tasks/particle-model.md).

- `recovery`: simulate trips from random true parameters on a synthetic route
  (the grid model's study route for the seed), fit from uninformed values, and
  report errors in physical units, mixing and cost (seconds per iteration,
  ESS at pings, the share of each path that changes per iteration, θ trace
  autocorrelation), the held-out log-likelihood per observation at the fit
  and the truth (bootstrap filter, with its Monte Carlo SD), and forecasts of
  the true position against a constant-speed baseline.
- `real`: one real shape from the database, prepared and split exactly as
  `scripts/fit_shape.py` does (`particle.data.real_trips`: its layout choice
  and `--trim-terminals` stage; a seeded `--holdout` test split; validation
  days `--val-dates` as `fit_network.py`), so the test trips and the scores
  are comparable with the notebook's grid fits for the same data, seed and
  shape. Starting values are uninformed, or `--init`'s fit, changed by the
  `--init-*` options. With `--starts K`, K fits from different starting
  values (`saem.start_values`), the one with the best validation
  log-likelihood kept; every start is scored on everything (training,
  validation and test log-likelihood, test forecasts, saved in
  `start<i>.npz` with its θ traces and per-trip test scores), but only
  validation chooses. The test split is scored as `fit_shape.py` scores it
  (`evaluate.constant_speed_scores`, forecasts against the observed ping
  nearest each horizon, `print_forecast_table`), plus the held-out
  log-likelihood per observation, holds per stop, where buses wait for reds
  and the Q–W correlation. Optional parts of the speed law (E030):
  `--tod-offsets` (time-of-day offsets of every segment's mean log step),
  `--regimes` (a free / slow regime per segment visit) and `--shrink-steps eb`
  (hierarchical, empirical-Bayes shrinkage of the step laws).
- `network`: the shapes of `--routes` fitted together, with parameters
  shared through the street network as `scripts/fit_network.py` shares the
  grid model's (`particle.network`: speed and queue entry per parameter
  group, lights per light node, stops per (stop node, route), the rest
  global). Each shape's trips are prepared, trimmed and split exactly as
  `fit_network.py` does (same data range, seed and validation days: the
  same held-out trips per shape), and each shape is scored as `real` scores
  one. Saves the shared fit (`params.npz`) and each shape's own parameters
  and layout (`shapes/<shape_id>/params.npz`, `layout.json`), which
  `scripts/viz_app.py --models-dir` offers shape by shape.

The observation model (E028; each part off by default): `--held-fixes` adds
held fixes (a ping repeating the previous one exactly, `ParticleParams.held`;
starting at P(repeat | still) 0.5, P(repeat | moved) 0.01, both fitted),
`--obs-nu NU` Student-t errors with NU degrees of freedom (fixed), and
`--sigma-prior-ft S --sigma-prior-weight W` W pseudo-observations of σ at S ft
(an inverse-gamma prior on σ², MAP; default one at 20 ft). The held-out
log-likelihood is also reported over the pings that aren't repeats
(`log_lik_fresh`, per such ping: densities in feet under every observation
model, so fits with and without held fixes compare on it).

Persistent speed (E027; off by default): `--speed-trip-tau T` adds a per-trip
log speed factor, `--speed-ar-tau T --speed-ar-rho R` an AR(1) log speed
deviation (`ParticleParams.speed_trip` / `speed_ar`), starting at those
values and fitted with the rest (the starts of `--starts` share them).
`--test-trips N` scores only the first N test trips (a paired subset of the
grid fits' test set).

Each run prints and saves (`summary.json`, `params.npz`) its command, the git
commit (`-dirty` with uncommitted changes) and, for real data, the data range,
so a run from a clean commit can be a notebook experiment.

Devices: `--shards D` splits the trips over D host CPU devices (one thread
each; give the process D cores, e.g. with `taskset`); `--device gpu` uses the
one GPU in `CUDA_VISIBLE_DEVICES` (check it's free first: AGENTS.md) with the
plain masked step. The XLA flags are set here, before jax is imported.
`scripts/run_particle_study.sh` runs the study. Needs the `model` extra.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from aaata_gtfs.model.data import TripObservations
    from aaata_gtfs.model.particle.data import ParticleTrip
    from aaata_gtfs.model.particle.layout import ParticleLayout
    from aaata_gtfs.model.particle.params import ParticleParams
    from aaata_gtfs.model.particle.saem import FitOptions, IterationInfo, SaemResult
    from aaata_gtfs.model.particle.stats import SuffStats
    from aaata_gtfs.model.simulate import HorizonScore


def configure_jax(args: argparse.Namespace) -> None:
    """Environment for JAX, before it's imported."""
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
            sys.exit("--device gpu needs CUDA_VISIBLE_DEVICES set to exactly one (free) GPU")
        os.environ["JAX_PLATFORMS"] = "cuda"


#: z of the 1e-6 upper quantile of a normal: one-second steps above `exp(mu + Z * sigma)` happen once in 10⁶.
TAIL_Z = 4.753


def step_mean_bound(theta: ParticleParams) -> np.ndarray:
    """Each segment's largest mean log step over regimes and times of day."""
    up = max(float(theta.regime_shift), 0.0) if theta.regime_p is not None else 0.0
    if theta.tod_offset is not None:
        up += float(np.max(theta.tod_offset))
    return theta.seg_mu + up


def tail_step_ft(theta: ParticleParams) -> float:
    """The longest one-second step (ft) over segments at its 1e-6 upper quantile (cf. `--max-step-ft`)."""
    boost = max(float(theta.accel_log_factor.max()), 0.0) if theta.n_accel else 0.0
    return float(np.exp(step_mean_bound(theta) + boost + TAIL_Z * theta.seg_sigma).max())


def spread_summary(theta: ParticleParams) -> dict[str, float]:
    """The one-second step spreads (log sd) over segments: median, 90th percentile and the widest-step tail."""
    sig = np.asarray(theta.seg_sigma, dtype=float)
    return {"step_sigma_median": float(np.median(sig)), "step_sigma_p90": float(np.percentile(sig, 90)),
            "step_sigma_max": float(sig.max()), "tail_step_ft": tail_step_ft(theta)}


def tail_segment(theta: ParticleParams) -> int:
    return int(np.argmax(step_mean_bound(theta) + TAIL_Z * theta.seg_sigma))


def obs_text(theta: ParticleParams) -> str:
    """The step spread and the optional observation parts, for progress lines."""
    out = (f", ε {theta.outlier:.4f}, step sd median / 90% {np.median(theta.seg_sigma):.2f} / "
           f"{np.quantile(theta.seg_sigma, 0.9):.2f}")
    if theta.held:
        out += f", held still / moved {theta.held_still:.3f} / {theta.held_moved:.4f}"
    if theta.obs_nu > 0:
        out += f", ν {theta.obs_nu:g}"
    return out


def with_obs_start(p: ParticleParams, args: argparse.Namespace) -> ParticleParams:
    """`p` with the observation parts of `--held-fixes` / `--obs-nu` (starting values; unchanged if not given)."""
    if getattr(args, "held_fixes", False) and not p.held:
        p = replace(p, held_still=0.5, held_moved=0.01)
    if getattr(args, "obs_nu", None) is not None:
        p = replace(p, obs_nu=args.obs_nu)
    return p


def obs_prior(args: argparse.Namespace) -> Any:
    """The pseudo-counts, with `--sigma-prior-ft` / `--sigma-prior-weight`."""
    from aaata_gtfs.model.particle.stats import Prior

    prior = Prior()
    if getattr(args, "sigma_prior_ft", None) is not None:
        prior = replace(prior, sigma_ft=args.sigma_prior_ft)
    if getattr(args, "sigma_prior_weight", None) is not None:
        prior = replace(prior, sigma_weight=args.sigma_prior_weight)
    return prior


def speed_text(theta: ParticleParams) -> str:
    """The persistent speed parts, for progress lines ("" when off)."""
    out = []
    if theta.speed_trip:
        out.append(f"τ_u {theta.speed_trip_tau:.3f}")
    if theta.speed_ar:
        out.append(f"ρ {theta.speed_ar_rho:.4f} τ_z {theta.speed_ar_tau:.3f}")
    return (", " + ", ".join(out)) if out else ""


def parts_text(theta: ParticleParams) -> str:
    """The step law's optional parts for progress lines (empty when off)."""
    out = ""
    if theta.n_accel:
        out += f", accel factor {np.array2string(theta.accel_factor(), precision=2, separator=' ')}"
    if theta.tod_offset is not None:
        out += f", tod offsets {np.min(theta.tod_offset):+.2f} … {np.max(theta.tod_offset):+.2f}"
    if theta.regime_p is not None:
        out += f", regimes P(slow) median {np.median(theta.regime_p):.2f} shift {theta.regime_shift:.2f}"
    return out


def with_speed_start(p: ParticleParams, args: argparse.Namespace) -> ParticleParams:
    """`p` with the persistent speed parts of `--speed-*` (their starting values; unchanged if not given)."""
    if args.speed_trip_tau is not None:
        p = replace(p, speed_trip_tau=args.speed_trip_tau)
    if args.speed_ar_tau is not None:
        p = replace(p, speed_ar_tau=args.speed_ar_tau, speed_ar_rho=args.speed_ar_rho)
    return p


class Runner:
    """The filters' options and keys: one key per call, from one seed."""

    def __init__(self, args: argparse.Namespace) -> None:
        import jax

        from aaata_gtfs.model.particle.saem import FitOptions

        self.options: FitOptions = FitOptions.for_device(args.device, args.shards, args.max_step_ft)
        self.devices = jax.devices()
        if len(self.devices) < self.options.shards:
            raise RuntimeError(f"{len(self.devices)} JAX devices, but --shards {self.options.shards}")
        self.seed = args.seed if args.sampler_seed is None else args.sampler_seed
        self.key = jax.random.key(self.seed, impl=self.options.prng_impl)
        self.calls = 0
        print(f"JAX on {len(self.devices)} {self.devices[0].platform} device(s), {self.options.shards} shard(s)",
              flush=True)

    def next_key(self) -> Any:
        import jax

        self.calls += 1
        return jax.random.fold_in(self.key, self.calls)

    def model(self, layout: ParticleLayout, params: ParticleParams, max_step_ft: float | None = None) -> Any:
        from aaata_gtfs.model.particle.model import ParticleModel

        return ParticleModel.build(layout, params, max_step_ft or self.options.max_step_ft,
                                   compact=self.options.compact)

    def capped(self, fn: Any) -> Any:
        """`fn(max_step_ft)`, again with twice the step cap whenever a step crosses more elements than the
        cap's crossing passes allow (the cap only bounds the passes: the model is the same)."""
        from aaata_gtfs.model.particle.smc import CrossingCapExceeded

        cap = self.options.max_step_ft
        while True:
            try:
                return fn(cap)
            except CrossingCapExceeded:
                cap *= 2
                print(f"  (step cap raised to {cap:.0f} ft)", flush=True)

    def fit(self, layout: ParticleLayout, start: ParticleParams, trips: list[ParticleTrip], args: argparse.Namespace,
            label: str, seed_offset: int = 0) -> SaemResult:
        from aaata_gtfs.model.particle.data import batch_of
        from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig, saem

        from aaata_gtfs.model.particle.smc import CrossingCapExceeded

        t0 = time.time()
        trace: list[ParticleParams] = []

        def progress(k: int, theta: ParticleParams, it: IterationInfo) -> None:
            trace.append(theta)
            if k <= 20 or k % max(args.iters // 20, 1) == 0:
                sp = spread_summary(theta)
                extra = (f", accel factor {np.array2string(theta.accel_factor(), precision=2, separator=' ')}"
                         if theta.n_accel else "")
                print(f"  [{label}] iter {k}: {it.seconds:.2f} s, ESS/N {it.ess:.3f}, changed {it.changed:.3f}, "
                      f"γ {it.gamma:.3f}, σ {theta.sigma_ft:.1f} ft, r {theta.queue_exit:.3f}, step sd median "
                      f"{sp['step_sigma_median']:.2f} p90 {sp['step_sigma_p90']:.2f}, "
                      f"step 1e-6 quantile {tail_step_ft(theta):.0f} ft (segment {tail_segment(theta)}){extra}"
                      f"{obs_text(theta)}"
                      + (f", regimes P(slow) median {np.median(theta.regime_p):.2f} shift {theta.regime_shift:.2f}"
                         if theta.regime_p is not None else "")
                      + (f", tod offsets {np.min(theta.tod_offset):+.2f} … {np.max(theta.tod_offset):+.2f}"
                         if theta.tod_offset is not None else "") + speed_text(theta), flush=True)

        config = SaemConfig(args.particles, args.iters, args.burn_in, args.alpha)
        try:
            if args.fixed_sigma_ft is not None:
                start = replace(start, sigma_ft=args.fixed_sigma_ft)
            start = with_speed_start(with_obs_start(start, args), args)
            family = ParticleFamily(layout, obs_prior(args), fixed_sigma_ft=args.fixed_sigma_ft, obs_nu=start.obs_nu,
                                    early_dwell=start.early_dwell, speed_prior=speed_prior(args))
            res = saem(family, start, batch_of(trips), config, self.seed + seed_offset, progress, self.options)
        except CrossingCapExceeded:
            # Keep what the fit got to (θ after each iteration), for the record, then fail as before.
            crashed = args.out / f"crashed_{label.split()[-1]}.npz"
            np.savez(crashed, allow_pickle=False, iterations=np.array(len(trace)),
                     **{f"trace_{k}": v for k, v in trace_series(trace, layout.segment_lengths_ft()).items()} if trace else {},
                     **({f"last_{k}": v for k, v in trace[-1].as_dict().items()} if trace else {}))
            print(f"[{label}] CrossingCapExceeded after {len(trace)} iterations; traces in {crashed}", flush=True)
            raise
        print(f"[{label}] SAEM: {args.iters} iterations in {time.time() - t0:.0f} s", flush=True)
        return res

    def log_lik(self, params: ParticleParams, layout: ParticleLayout, trips: list[ParticleTrip], n: int,
                repeats: int, per_trip: bool = False) -> Any:
        """Held-out log-likelihood per observation (bootstrap filter, `repeats`
        independent runs), and its part over the pings that aren't repeats per
        such ping (`fresh_*`); with `per_trip`, also each trip's `[repeats, B]` estimates."""
        from aaata_gtfs.model.particle.data import batch_of
        from aaata_gtfs.model.particle.smc import estimate_log_lik_parts, filter_batch

        batch = batch_of(trips)
        key = self.next_key()
        ll, fresh = self.capped(lambda cap: estimate_log_lik_parts(  # [R, B] each
            self.model(layout, params, cap), filter_batch(batch, self.options.shards), n, key, repeats,
            skip_idle=self.options.skip_idle))
        n_scored = batch.n_scored()
        n_fresh = n_scored - int(batch.repeats().sum())
        per_repeat = ll.sum(1) / n_scored
        fresh_per_repeat = fresh.sum(1) / n_fresh
        # On the likelihood scale: the log of the mean estimate per trip.
        pooled = (np.logaddexp.reduce(ll, 0) - math.log(repeats)).sum() / n_scored
        out = {"mean": float(per_repeat.mean()), "sd": float(per_repeat.std(ddof=1)) if repeats > 1 else float("nan"),
               "pooled": float(pooled), "repeats": repeats, "particles": n,
               "fresh_mean": float(fresh_per_repeat.mean()),
               "fresh_sd": float(fresh_per_repeat.std(ddof=1)) if repeats > 1 else float("nan"),
               "n_scored": n_scored, "n_fresh": n_fresh}
        return (out, ll) if per_trip else out

    def forecast(self, params: ParticleParams, layout: ParticleLayout, trips: list[ParticleTrip],
                 ahead: Any, args: argparse.Namespace) -> np.ndarray:
        """`[R, H, samples]` positions `ahead[r, k]` steps after each ping (`forecast.forecast_origins`)."""
        from aaata_gtfs.model.particle.data import batch_of
        from aaata_gtfs.model.particle.forecast import forecast
        from aaata_gtfs.model.particle.smc import make_filter_batch

        key = self.next_key()
        return self.capped(lambda cap: forecast(
            self.model(layout, params, cap), make_filter_batch(batch_of(trips)), ahead, args.forecast_particles,
            args.forecast_samples, key, devices=self.devices, skip_idle=self.options.skip_idle))


def speed_prior(args: argparse.Namespace) -> Any:
    """`--shrink-steps`' `stats.SpeedPrior`, or None."""
    from aaata_gtfs.model.particle.stats import SpeedPrior

    if getattr(args, "shrink_steps", "none") != "eb":
        return None
    return SpeedPrior(nu0=args.shrink_nu0, kappa0=args.shrink_kappa0)


def provenance(summary: dict[str, Any], data_range: tuple[float, float] | None = None) -> dict[str, Any]:
    """Print and record the command, the code version and the data range (as `fit_shape.py`)."""
    from aaata_gtfs.config import LOCAL_TZ
    from aaata_gtfs.model.evaluate import code_version

    out: dict[str, Any] = {"command": shlex.join(sys.argv), "code_version": code_version()}
    print(f"command: {out['command']}")
    line = f"code: {out['code_version']}"
    if data_range is not None:
        out["data_range"] = list(data_range)
        line += (f"; data: {datetime.fromtimestamp(data_range[0], LOCAL_TZ).isoformat()} to "
                 f"{datetime.fromtimestamp(data_range[1], LOCAL_TZ).isoformat()}")
    print(line, flush=True)
    summary.update(out)
    return out


# ------------------------------------------------------------------ reporting


def trace_series(trace: list[ParticleParams], lengths: np.ndarray) -> dict[str, np.ndarray]:
    """Scalar summaries of θ at each iteration (segments weighted by `lengths`)."""
    w = lengths / lengths.sum()
    return {
        "sigma_ft": np.array([t.sigma_ft for t in trace]),
        "effective_speed_mph": np.array([t.effective_speed_mph() @ w for t in trace]),
        "moving_speed_mph": np.array([t.moving_speed_mph() @ w for t in trace]),
        "queue_a": np.array([t.seg_queue @ w for t in trace]),
        "queue_r": np.array([t.queue_exit for t in trace]),
        "p_red": np.array([t.p_red.mean() if len(t.p_red) else np.nan for t in trace]),
        "red_tau": np.array([t.red_tau for t in trace]),
        "red_wait_s": np.array([t.mean_red_wait_s().mean() if len(t.p_red) else np.nan for t in trace]),
        "median_red_q_ft": np.array([np.median(t.median_red_q_ft()) if len(t.p_red) else np.nan for t in trace]),
        "red_q_sigma": np.array([t.red_q_sigma for t in trace]),
        "p_stop": np.array([t.p_stop[1:].mean() for t in trace]),
        "dwell_s": np.array([t.mean_dwell_s()[1:].mean() for t in trace]),
        "p_hold": np.array([t.p_hold[1:].mean() for t in trace]),
        "outlier": np.array([t.outlier for t in trace]),
        "step_sd_median": np.array([np.median(t.seg_sigma) for t in trace]),
        "step_sd_q90": np.array([np.quantile(t.seg_sigma, 0.9) for t in trace]),
        "step_tail_ft": np.array([tail_step_ft(t) for t in trace]),
        "held_still": np.array([t.held_still for t in trace]),
        "held_moved": np.array([t.held_moved for t in trace]),
        "step_sigma_median": np.array([np.median(t.seg_sigma) for t in trace]),
        "step_sigma_p90": np.array([np.percentile(t.seg_sigma, 90) for t in trace]),
        "tail_step_ft": np.array([tail_step_ft(t) for t in trace]),
        **({f"accel_factor_{a}": np.array([t.accel_factor()[a] for t in trace]) for a in range(trace[-1].n_accel)}
           if trace and trace[-1].n_accel else {}),
        **({"p_stop_early": np.array([t.p_stop_early[1:].mean() for t in trace]),
            "dwell_s_early": np.array([t.mean_dwell_s(True)[1:].mean() for t in trace])}
           if trace and trace[-1].early_dwell else {}),
        "regime_p_median": np.array([np.median(t.regime_p) if t.regime_p is not None else np.nan for t in trace]),
        "regime_shift": np.array([t.regime_shift if t.regime_p is not None else np.nan for t in trace]),
        "tod_range": np.array([np.ptp(t.tod_offset) if t.tod_offset is not None else np.nan for t in trace]),
        "speed_trip_tau": np.array([t.speed_trip_tau for t in trace]),
        "speed_ar_rho": np.array([t.speed_ar_rho for t in trace]),
        "speed_ar_tau": np.array([t.speed_ar_tau for t in trace]),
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
    if len(b) < 4 or not np.isfinite(b).all():
        return {"settle_iter": float("nan"), "lag1": float("nan"), "iat": float("nan"), "ess": float("nan"),
                "window": len(b), "final": float(series[-1])}
    tail = b[len(b) // 2:]
    m, sd = tail.mean(), tail.std() + 1e-12
    outside = np.flatnonzero(np.abs(b - m) > 2 * sd)
    early = outside[outside < len(b) // 2]
    settle = int(early.max() + 1) if len(early) else 0
    window = b[settle:]
    lag1 = float(np.corrcoef(window[:-1], window[1:])[0, 1]) if len(window) > 3 and window.std() > 0 else float("nan")
    iat = autocorr_time(window)
    return {"settle_iter": settle + 1, "lag1": lag1, "iat": iat, "ess": len(window) / iat if iat == iat else float("nan"),
            "window": len(window), "final": float(series[-1])}


def hold_table(fitted: ParticleParams, true: ParticleParams | None, st: SuffStats, timepoint: np.ndarray
               ) -> list[dict[str, float]]:
    """Per stop: p_hold (fitted, true) against timepoint, with the sampled arrivals and early (informative) ones
    (from the statistics `st`)."""
    rows = []
    for j in range(len(fitted.p_hold)):
        rows.append({
            "stop": j, "timepoint": bool(timepoint[j]), "p_hold_fitted": float(fitted.p_hold[j]),
            "p_hold_true": float(true.p_hold[j]) if true is not None else float("nan"),
            "arrivals": float(st.stop_arrivals[j]), "early_arrivals": float(st.stop_early[j]),
            "p_stop_fitted": float(fitted.p_stop[j]), "dwell_s_fitted": float(fitted.mean_dwell_s()[j]),
            "early_dwells": float(st.stop_dwells_early[j]),
            **({"p_stop_early_fitted": float(fitted.p_stop_early[j]),
                "dwell_s_early_fitted": float(fitted.mean_dwell_s(True)[j])} if fitted.early_dwell else {}),
        })
    print("\n| stop | timepoint | p_hold true | p_hold fitted | arrivals | early (informative) |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['stop']} | {int(r['timepoint'])} | {r['p_hold_true']:.2f} | {r['p_hold_fitted']:.2f} | "
              f"{r['arrivals']:.1f} | {r['early_arrivals']:.1f} |")
    return rows


def queue_table(fitted: ParticleParams, true: ParticleParams | None, st: SuffStats, layout: ParticleLayout
                ) -> dict[str, Any]:
    """Per light: the median queue position Q (true, fitted), the room before
    it (to the previous element), P(red), the mean red wait, and the sampled
    approaches and reds; and the Q–W correlation diagnostic."""
    from aaata_gtfs.model.particle.stats import queue_wait_correlation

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


def iteration_stats(info: list[IterationInfo], burn_in: int) -> dict[str, float]:
    secs = np.array([i.seconds for i in info])
    filt = np.array([i.filter_seconds for i in info])
    ess = np.array([i.ess for i in info])
    changed = np.array([i.changed for i in info])
    out = {"seconds_per_iter": float(np.median(secs)), "filter_seconds_per_iter": float(np.median(filt)),
           "first_iter_seconds": float(secs[0]), "mean_ess_frac": float(ess.mean()),
           "changed_frac_burnin": float(changed[:burn_in].mean()),
           "changed_frac_after": float(changed[burn_in:].mean()) if len(changed) > burn_in else float("nan"),
           "changed_frac_last10": float(changed[-10:].mean())}
    print(f"\nper iteration: {out['seconds_per_iter']:.2f} s (filter {out['filter_seconds_per_iter']:.2f} s; first "
          f"{out['first_iter_seconds']:.1f} s); mean ESS/N at pings {out['mean_ess_frac']:.3f}; share of path "
          f"seconds changed: {out['changed_frac_burnin']:.3f} (burn-in), {out['changed_frac_after']:.3f} (after), "
          f"{out['changed_frac_last10']:.3f} (last 10)")
    return out


def fit_summary(layout: ParticleLayout, fitted: ParticleParams) -> dict[str, Any]:
    """The key parameters of a fit."""
    w = layout.segment_lengths_ft()
    w = w / w.sum()
    return {"sigma_ft": fitted.sigma_ft, "outlier": fitted.outlier, "queue_exit_r": fitted.queue_exit,
            "queue_entry_a_median": float(np.median(fitted.seg_queue[1:])), "red_tau": fitted.red_tau,
            "red_q_sigma": fitted.red_q_sigma,
            "median_q_ft": float(np.median(fitted.median_red_q_ft())) if len(fitted.p_red) else float("nan"),
            "moving_mph_lw": float(fitted.moving_speed_mph() @ w), "effective_mph_lw": float(fitted.effective_speed_mph() @ w),
            "p_red_median": float(np.median(fitted.p_red)) if len(fitted.p_red) else float("nan"),
            "p_stop_median": float(np.median(fitted.p_stop[1:])) if len(fitted.p_stop) > 1 else float("nan"),
            "dwell_s_median": float(np.median(fitted.mean_dwell_s()[1:])) if len(fitted.p_stop) > 1 else float("nan"),
            "step_sd_median": float(np.median(fitted.seg_sigma)), "step_sd_q90": float(np.quantile(fitted.seg_sigma, 0.9)),
            "step_tail_ft": tail_step_ft(fitted), "held_still": fitted.held_still, "held_moved": fitted.held_moved,
            "obs_nu": fitted.obs_nu, "speed_trip_tau": fitted.speed_trip_tau,
            "speed_ar_rho": fitted.speed_ar_rho, "speed_ar_tau": fitted.speed_ar_tau,
            **spread_summary(fitted),
            **({"accel_factor": fitted.accel_factor().tolist()} if fitted.n_accel else {}),
            **({"p_stop_early_median": float(np.median(fitted.p_stop_early[1:])),
                "dwell_s_early_median": float(np.median(fitted.mean_dwell_s(True)[1:]))}
               if fitted.early_dwell and len(fitted.p_stop) > 1 else {}),
            "step_sigma_lw": float(fitted.seg_sigma @ w),
            "regime_p_median": float(np.median(fitted.regime_p)) if fitted.regime_p is not None else float("nan"),
            "regime_p_lw": float(fitted.regime_p @ w) if fitted.regime_p is not None else float("nan"),
            "regime_shift": fitted.regime_shift if fitted.regime_p is not None else float("nan"),
            "tod_offset": [float(v) for v in fitted.tod_offset] if fitted.tod_offset is not None else []}


def print_log_lik(lls: dict[str, dict[str, float]]) -> None:
    for k, v in lls.items():
        fresh = (f"; fresh pings {v['fresh_mean']:.4f} ± {v['fresh_sd']:.4f} ({v['n_fresh']} of {v['n_scored']})"
                 if "fresh_mean" in v else "")
        print(f"  {k:<14} {v['mean']:.4f} ± {v['sd']:.4f} (pooled {v['pooled']:.4f}){fresh}")


def scores_dict(scores: list[HorizonScore]) -> list[dict[str, float]]:
    return [asdict(s) for s in scores]


def save(out: Path, summary: dict[str, Any], arrays: dict[str, Any]) -> None:
    np.savez(out / "params.npz", allow_pickle=False, **arrays)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwrote {out}/summary.json and params.npz")


def provenance_arrays(prov: dict[str, Any]) -> dict[str, np.ndarray]:
    out = {"command": np.array(prov["command"]), "code_version": np.array(prov["code_version"])}
    if "data_range" in prov:
        out["data_range"] = np.array(prov["data_range"])
    return out


# ------------------------------------------------------------------ recovery


def recovery(args: argparse.Namespace) -> None:
    from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params
    from aaata_gtfs.model.particle.study import recovery_errors, simulate_trips, study_setup

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"args": {k: str(v) for k, v in vars(args).items()}}
    prov = provenance(summary)
    runner = Runner(args)
    study, rng = study_setup(args.seed, args.length_mi, args.sigma_ft)
    layout, true = study.layout, study.truth
    train = simulate_trips(study, true, args.trips, rng)
    test = simulate_trips(study, true, args.test_trips, rng)
    print(f"route: {args.length_mi:g} mi, {len(layout.stops)} stops, {len(layout.lights)} lights, "
          f"{layout.n_segments} segments; true p_hold {np.round(true.p_hold, 2).tolist()}")
    print(f"{len(train)} training trips ({sum(len(t.steps) for t in train)} observations, median "
          f"{np.median([t.steps[-1] for t in train]) / 60:.1f} min), {len(test)} held out")
    arrays: dict[str, Any] = {**{f"true_{k}": v for k, v in true.as_dict().items()}, **provenance_arrays(prov)}
    if args.fitted is not None:  # evaluate a saved fit only
        saved = dict(np.load(args.fitted))
        if not np.allclose(saved["true_seg_mu"], true.seg_mu):
            sys.exit(f"{args.fitted}: its true parameters don't match: check --seed, --length-mi, --sigma-ft")
        fitted = ParticleParams.from_dict(saved, "fitted_")
        summary["fitted_from"] = str(args.fitted)
        arrays.update({f"fitted_{k}": v for k, v in fitted.as_dict().items()})
    else:
        start = uninformed_params(layout)
        res = runner.fit(layout, start, train, args, f"seed {args.seed} N {args.particles}")
        fitted = res.params
        before, after = recovery_errors(start, true, layout), recovery_errors(fitted, true, layout)
        errors = {k: {"n": after[k].n, "rmse_start": before[k].rmse, "rmse_fitted": after[k].rmse,
                      "bias_fitted": after[k].bias, "mae_fitted": after[k].mae} for k in after}
        print("\n| | n | RMSE start | RMSE fitted | bias fitted |\n|---|---|---|---|---|")
        for k, v in errors.items():
            print(f"| {k} | {v['n']} | {v['rmse_start']:.3f} | {v['rmse_fitted']:.3f} | {v['bias_fitted']:+.3f} |")
        summary["errors"] = errors
        summary["p_hold"] = hold_table(fitted, true, res.stats, study.timepoints)
        summary["queue"] = queue_table(fitted, true, res.stats, layout)
        summary["iterations"] = iteration_stats(res.info, args.burn_in)
        series = trace_series(res.trace, layout.segment_lengths_ft())
        summary["traces"] = {k: trace_stats(v, args.burn_in) for k, v in series.items()}
        true_series = trace_series([true], layout.segment_lengths_ft())
        print("\n| θ summary | settles by iter | lag-1 acf | IAT | ESS (burn-in window) | final | truth |\n"
              "|---|---|---|---|---|---|---|")
        for k, v in summary["traces"].items():
            print(f"| {k} | {v['settle_iter']} | {v['lag1']:.2f} | {v['iat']:.1f} | {v['ess']:.0f} of {v['window']} | "
                  f"{v['final']:.3f} | {true_series[k][0]:.3f} |")
        arrays.update({f"fitted_{k}": v for k, v in fitted.as_dict().items()})
        arrays.update({f"trace_{k}": v for k, v in series.items()})
        arrays.update(seconds=np.array([i.seconds for i in res.info]), ess=np.array([i.ess for i in res.info]),
                      changed=np.array([i.changed for i in res.info]))
    if not args.no_eval:
        evaluate_recovery(runner, layout, true, study, train, test, fitted, args, summary)
    save(out, summary, arrays)


def evaluate_recovery(runner: Runner, layout: ParticleLayout, true: ParticleParams, study: Any,
                      train: list[ParticleTrip], test: list[ParticleTrip], fitted: ParticleParams,
                      args: argparse.Namespace, summary: dict[str, Any]) -> None:
    """Held-out log-likelihood at the fit and the truth, and forecasts of the
    true position on fresh trips (arrived buses scored at the end) against a
    constant-speed baseline."""
    from aaata_gtfs.model.data import TripObservations
    from aaata_gtfs.model.evaluate import constant_speed_scores, print_forecast_table
    from aaata_gtfs.model.particle.data import batch_of
    from aaata_gtfs.model.particle.forecast import forecast_origins, score_samples
    from aaata_gtfs.model.particle.smc import make_filter_batch
    from aaata_gtfs.model.particle.study import simulate_trips
    from aaata_gtfs.model.simulate import forecast_targets

    print("\nheld-out log-likelihood per observation (bootstrap filter)", flush=True)
    lls = {name: runner.log_lik(th, layout, test, args.ll_particles, args.ll_repeats)
           for name, th in (("fitted", fitted), ("truth", true))}
    for name, th in (("fitted_train", fitted), ("truth_train", true)):
        lls[name] = runner.log_lik(th, layout, train, args.ll_particles, max(args.ll_repeats // 2, 2))
    print_log_lik(lls)
    summary["log_lik"] = lls

    fc_rng = np.random.default_rng([args.seed, 1])
    evals = simulate_trips(study, true, args.eval_trips, fc_rng)
    pilots = simulate_trips(study, true, 50, fc_rng)
    end_ft = layout.length_ft
    true_ft = [np.asarray(p.true_dist_ft) for p in pilots]
    speed = float(np.median([(end_ft - x[0]) / np.argmax(x >= end_ft) for x in true_ft]))
    horizons = np.arange(0, args.max_horizon + 1, args.horizon_step)
    obs = [TripObservations(t.steps, t.dist_ft, np.zeros(0, dtype=int), true_dist_ft=t.true_dist_ft) for t in evals]
    trip, origin = forecast_origins(make_filter_batch(batch_of(evals)))
    truth, scored = forecast_targets(obs, trip, origin, horizons, end_ft, True)
    ahead = np.broadcast_to(horizons[None], truth.shape)
    t0 = time.time()
    results: dict[str, list[HorizonScore]] = {}
    for name, th in (("truth", true), ("fit", fitted)):
        samples = runner.forecast(th, layout, evals, ahead, args)
        results[name] = score_samples(samples, np.nan_to_num(truth), scored, horizons)
    results["constant speed"] = constant_speed_scores(obs, speed, horizons, end_ft)
    print(f"\nforecasts of the true position: {len(evals)} fresh trips, constant speed "
          f"{speed / 5280 * 3600:.1f} mph ({time.time() - t0:.0f} s)")
    print_forecast_table(results)
    summary["forecasts"] = {k: scores_dict(v) for k, v in results.items()}


# ------------------------------------------------------------------ real data


def prepare_real(args: argparse.Namespace, start: float, end: float) -> Any:
    """One shape's trips (`particle.data.real_trips`), cached in
    `<data>/cache/trips/` by database, settings and the code that builds them."""
    import hashlib

    from aaata_gtfs import db
    from aaata_gtfs.config import db_path
    from aaata_gtfs.model.particle.data import real_trips
    from aaata_gtfs.model.trip_cache import PACKAGE, cache_key, cache_path, load_cached, save_cached
    from aaata_gtfs.osm import latest_signals_blob, load_signals
    from aaata_gtfs.shapes import GeometryResolver
    from aaata_gtfs.static_gtfs import StaticGtfs
    from aaata_gtfs.trips import reconstruct_from_db

    blob = latest_signals_blob(args.data_path)
    if blob is None:
        sys.exit("no OSM signals; run scripts/fetch_osm_signals.py first")
    particle_code = hashlib.sha256(b"".join((PACKAGE / "model" / "particle" / f).read_bytes()
                                            for f in ("data.py", "layout.py"))).hexdigest()
    cache_file = cache_path(args.data_path, cache_key(db_path(args.data_path), {
        "kind": "particle", "start": start, "end": end, "shape_id": args.shape_id, "signals": blob.name,
        "trim": not args.keep_layovers, "particle_code": particle_code,
    }))
    prepared = None if args.no_trip_cache else load_cached(cache_file)
    if prepared is not None:
        print(f"trips: loaded from {cache_file}", flush=True)
        return prepared
    t0 = time.time()
    session = db.connect(db_path(args.data_path), read_only=True)
    static = StaticGtfs(session)
    resolver = GeometryResolver(session, static, args.data_path)
    trajectories = reconstruct_from_db(session, resolver, start, end).trajectories
    prepared = real_trips(trajectories, load_signals(blob), static, args.shape_id, trim=not args.keep_layovers)
    if prepared is None:
        sys.exit("no trajectories for that shape")
    print(f"trips: {len(trajectories)} trajectories reconstructed, {len(prepared.trips)} on {prepared.layout.key} "
          f"({time.time() - t0:.0f} s)", flush=True)
    if not args.no_trip_cache:
        save_cached(cache_file, prepared)
    return prepared


def with_model_parts(p: ParticleParams, args: argparse.Namespace, what: dict[str, Any]) -> ParticleParams:
    """`p` with the optional parts of the step law and stops that `args` turn on (E029's acceleration and
    early-aware stops, E030's time-of-day offsets and regimes), at their starting values (parts already on in
    `p`, e.g. from `--init`, are kept); `what` records them. Works for a shape's or a network's shared rows."""
    from aaata_gtfs.model.particle.params import with_speed_parts

    if getattr(args, "accel_steps", 0) and not p.n_accel:
        rate = args.accel_start_ftps2 if args.accel_start_ftps2 > 0 else None  # None: every factor 1
        p = p.with_accel(args.accel_steps, rate)
        what["accel_steps"] = args.accel_steps
        what["accel_start_ftps2"] = rate if rate is not None else 0.0
    if getattr(args, "early_dwell", False) and not p.early_dwell:
        p = p.with_early_dwell()
        what["early_dwell"] = True
    tod, regimes = getattr(args, "tod_offsets", False), getattr(args, "regimes", False)
    p = with_speed_parts(p, tod=tod, regimes=regimes)
    what.update(speed_parts=",".join(n for n, on in (("tod", tod), ("regimes", regimes),
                                                     ("shrink", getattr(args, "shrink_steps", "none") == "eb"))
                                     if on) or "none")
    return p


def start_list(base: ParticleParams, args: argparse.Namespace) -> list[tuple[ParticleParams, dict[str, float]]]:
    """The starts of a real or network fit: `--seed-starts K` copies of `base` (they differ only in the
    sampler seed: start i runs with --seed + 1000 i), or `--starts`' `saem.start_values`, or `base` alone."""
    from aaata_gtfs.model.particle.saem import START_SIGMAS_FT, start_values

    if args.seed_starts and args.starts > 1:
        sys.exit("--seed-starts and --starts are alternatives")
    if args.seed_starts:
        return [(base, {"start": float(i), "sigma_ft": base.sigma_ft, "sampler_seed": float(args.seed + 1000 * i),
                        "queue_exit": base.queue_exit, "queue_entry": float(np.median(base.seg_queue))})
                for i in range(args.seed_starts)]
    sigmas = tuple(float(v) for v in args.start_sigmas.split(",")) if args.start_sigmas else START_SIGMAS_FT
    if args.starts > 1 or args.start_sigmas:
        return start_values(base, args.starts, args.seed, sigmas)
    return [(base, {"start": 0.0, "sigma_ft": base.sigma_ft, "queue_exit": base.queue_exit,
                    "queue_entry": float(np.median(base.seg_queue))})]


def select_horizons(args: argparse.Namespace, horizons: np.ndarray) -> np.ndarray:
    """`[H]` bool: the forecast horizons `--select-horizons` names."""
    spec = args.select_horizons.strip()
    if "-" in spec:
        lo, hi = (float(v) for v in spec.split("-"))
        return (horizons >= lo) & (horizons <= hi)
    return np.isin(horizons, [int(v) for v in spec.split(",")])


def mean_crps(scores: list[dict[str, float]], horizons: np.ndarray, use: np.ndarray) -> float:
    """The mean of the CRPS (ft) at the horizons `use` picks (each horizon's CRPS over its forecasts)."""
    by = {int(sc["horizon_s"]): sc["crps_ft"] for sc in scores}
    vals = [by[int(h)] for h, u in zip(horizons, use) if u and int(h) in by and np.isfinite(by[int(h)])]
    return float(np.mean(vals)) if vals else float("nan")


def choose_start(rows: list[dict[str, Any]], args: argparse.Namespace) -> tuple[int, dict[str, int]]:
    """The start `--select-by` chooses (highest validation log-likelihood, or lowest validation CRPS), and
    what each criterion would choose (`rows[i]["validation"]` / `["validation_crps"]`)."""
    def pick(key: Any, lowest: bool) -> int:
        vals = [key(r) for r in rows]
        ok = [i for i, v in enumerate(vals) if np.isfinite(v)]
        if not ok:
            return 0
        return min(ok, key=lambda i: vals[i]) if lowest else max(ok, key=lambda i: vals[i])

    by = {"loglik": pick(lambda r: r.get("validation", {}).get("mean", float("nan")), lowest=False),
          "crps": pick(lambda r: r.get("validation_crps", float("nan")), lowest=True)}
    return by[args.select_by], by


def initial_params(args: argparse.Namespace, layout: ParticleLayout, train: list[ParticleTrip]
                   ) -> tuple[ParticleParams, dict[str, Any]]:
    """The starting values: `--init`'s fit or uninformed values, then the
    `--init-*` changes, in that order; with what was set."""
    from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params
    from aaata_gtfs.model.particle.saem import observed_speed_start

    what: dict[str, Any] = {"base": "uninformed"}
    p = uninformed_params(layout)
    if args.init is not None:  # a warm start from another fit of this layout
        p = ParticleParams.from_dict(dict(np.load(args.init)), "fitted_")
        what["base"] = str(args.init)
    if args.init_speeds == "observed":
        p = observed_speed_start(p, layout, train)
    elif args.init_speeds == "perturbed":
        factor = np.random.default_rng([args.seed, 7]).lognormal(0.0, args.init_speed_sd, len(p.seg_mu))
        p = replace(p, seg_mu=p.seg_mu + np.log(factor))
    if args.init_speeds != "base":
        what["speeds"] = args.init_speeds
    if args.init_queue == "long":
        p = replace(p, queue_exit=0.1, seg_queue=np.full_like(p.seg_queue, 0.02))
        what["queue"] = "long"
    if args.init_sigma_ft is not None:
        p = replace(p, sigma_ft=args.init_sigma_ft)
    p = with_model_parts(p, args, what)
    what.update(sigma_ft=p.sigma_ft, queue_exit=p.queue_exit, queue_entry=float(np.median(p.seg_queue)),
                effective_mph_lw=float(p.effective_speed_mph() @ (layout.segment_lengths_ft() / layout.length_ft)))
    return p, what


@dataclass
class RealSetup:
    """What every start of a real fit is scored on."""

    layout: ParticleLayout
    train: list[ParticleTrip]
    val: list[ParticleTrip]
    test: list[ParticleTrip]
    train_ll: list[ParticleTrip]  # the training trips whose likelihood is reported
    test_obs: list[TripObservations]
    end_ft: float
    horizons: np.ndarray
    origin_trip: np.ndarray
    lags: np.ndarray
    truth: np.ndarray
    scored: np.ndarray
    origin_class: np.ndarray | None = None  # [R] ORIGIN_CLASSES index of each forecast origin
    val_lags: np.ndarray | None = None  # the validation trips' forecast targets (for --select-by crps)
    val_truth: np.ndarray | None = None
    val_scored: np.ndarray | None = None


#: Forecast origins by where the bus is at the origin ping (`classify_origins`).
ORIGIN_CLASSES = ("at_stop", "light_queue", "moving")


def classify_origins(layout: ParticleLayout, trips: list[ParticleTrip], trip: np.ndarray, step: np.ndarray,
                     stop_ft: float = 60.0, light_ft: float = 400.0, still_ft: float = 15.0) -> np.ndarray:
    """Each forecast origin's class (index into `ORIGIN_CLASSES`), from its ping and the one before: standing
    (moved less than `still_ft` since the previous ping) within `stop_ft` of a stop, standing within `light_ft`
    before a light, else moving (or the trip's first ping)."""
    pos, is_light = layout.positions(), layout.is_light()
    stops, lights = pos[~is_light], pos[is_light]
    out = np.full(len(trip), 2, dtype=int)
    for r, (b, t) in enumerate(zip(trip, step)):
        tr = trips[int(b)]
        i = int(np.searchsorted(tr.steps, t))
        if i == 0 or i >= len(tr.steps) or tr.steps[i] != t:
            continue
        y = float(tr.dist_ft[i])
        if abs(y - float(tr.dist_ft[i - 1])) >= still_ft:
            continue
        if len(stops) and np.abs(stops - y).min() <= stop_ft:
            out[r] = 0
        elif len(lights) and ((lights - y >= 0) & (lights - y <= light_ft)).any():
            out[r] = 1
    return out


def fit_and_score(runner: Runner, setup: RealSetup, p0: ParticleParams, what: dict[str, Any], i: int,
                  args: argparse.Namespace) -> tuple[SaemResult, dict[str, Any], dict[str, np.ndarray]]:
    """One start: the fit, then (all reported; only validation may choose
    between starts) the log-likelihood per observation of training, validation
    and test trips and the test forecasts, with per-trip test scores for
    paired comparisons."""
    from aaata_gtfs.model.particle.forecast import score_samples, trip_scores

    layout = setup.layout
    res = runner.fit(layout, p0, setup.train, args, f"{layout.key} start {i}", seed_offset=1000 * i)
    fitted = res.params
    if args.shrink_steps == "eb":
        from aaata_gtfs.model.particle.stats import _shrunk_step_law

        hyper = _shrunk_step_law(res.stats.seg_n, res.stats.seg_sum, res.stats.seg_sumsq, speed_prior(args))[2]
        print(f"step-law shrinkage hyperparameters: {hyper}", flush=True)
        what = {**what, "shrink_hyper": hyper}
    series = trace_series(res.trace, layout.segment_lengths_ft())
    row: dict[str, Any] = {**what, "fitted": fit_summary(layout, fitted),
                           "iterations": iteration_stats(res.info, args.burn_in),
                           "traces": {k: trace_stats(v, args.burn_in) for k, v in series.items()}}
    t0 = time.time()
    lls: dict[str, dict[str, float]] = {}
    per_trip: dict[str, np.ndarray] = {}
    for name, part in (("train", setup.train_ll), ("validation", setup.val), ("test", setup.test)):
        if part:
            n_ll = args.val_ll_particles if name == "validation" and args.val_ll_particles else args.ll_particles
            lls[name], per_trip[f"{name}_ll"] = runner.log_lik(fitted, layout, part, n_ll, args.ll_repeats,
                                                               per_trip=True)
    row["log_lik"] = lls
    if "validation" in lls:
        row["validation"] = lls["validation"]
    print(f"start {i}: log-lik per observation ({time.time() - t0:.0f} s)", flush=True)
    print_log_lik(lls)
    if setup.val and setup.val_truth is not None and setup.val_lags is not None and setup.val_scored is not None:
        t0 = time.time()
        v_samples = np.minimum(runner.forecast(fitted, layout, setup.val, np.where(setup.val_scored, setup.val_lags, -1),
                                               args), setup.end_ft)
        row["validation_forecasts"] = scores_dict(score_samples(v_samples, np.nan_to_num(setup.val_truth),
                                                                setup.val_scored, setup.horizons))
        row["validation_crps"] = mean_crps(row["validation_forecasts"], setup.horizons,
                                           select_horizons(args, setup.horizons))
        print(f"start {i}: validation forecasts ({time.time() - t0:.0f} s): mean CRPS over {args.select_horizons} s "
              f"{row['validation_crps']:.1f} ft", flush=True)
    t0 = time.time()
    samples = np.minimum(runner.forecast(fitted, layout, setup.test, np.where(setup.scored, setup.lags, -1), args),
                         setup.end_ft)
    truth = np.nan_to_num(setup.truth)
    row["forecasts"] = scores_dict(score_samples(samples, truth, setup.scored, setup.horizons))
    if setup.origin_class is not None:
        row["forecasts_by_origin"] = {
            name: scores_dict(score_samples(samples, truth, setup.scored & (setup.origin_class == c)[:, None],
                                            setup.horizons))
            for c, name in enumerate(ORIGIN_CLASSES)}
        for name, sc in row["forecasts_by_origin"].items():
            print(f"  origins {name}: " + ", ".join(f"{s['horizon_s']} s {s['crps_ft']:.0f} ({s['n']})"
                                                  for s in sc if s["horizon_s"] in (60, 300, 600, 900)), flush=True)
    by_trip = trip_scores(samples, truth, setup.scored, setup.origin_trip, len(setup.test))
    print(f"start {i}: test forecasts ({time.time() - t0:.0f} s): CRPS at "
          + ", ".join(f"{s['horizon_s']} s {s['crps_ft']:.0f}" for s in row["forecasts"]
                      if s["horizon_s"] in (60, 300, 600, 900)) + " ft", flush=True)
    arrays = {**{f"fitted_{k}": v for k, v in fitted.as_dict().items()},
              **{f"start_{k}": v for k, v in p0.as_dict().items()},
              **{f"trace_{k}": v for k, v in series.items()},
              **{f"test_trip_{k}": v for k, v in by_trip.items()}, **per_trip,
              "test_n_obs": np.array([len(t.steps) - 1 for t in setup.test]), "horizons": setup.horizons,
              "seconds": np.array([it.seconds for it in res.info]), "ess": np.array([it.ess for it in res.info]),
              "changed": np.array([it.changed for it in res.info])}
    return res, row, arrays


def real(args: argparse.Namespace) -> None:
    from aaata_gtfs import db
    from aaata_gtfs.config import db_path
    from aaata_gtfs.model.chain import FTPS_PER_MPH
    from aaata_gtfs.model.evaluate import constant_speed_scores, print_forecast_table
    from aaata_gtfs.model.particle.data import batch_of, split_trips
    from aaata_gtfs.model.particle.forecast import forecast_origins
    from aaata_gtfs.model.particle.smc import make_filter_batch
    from aaata_gtfs.model.simulate import HorizonScore, ping_targets
    from aaata_gtfs.queries import data_time_range

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = db_path(args.data_path)
    if not path.exists():
        sys.exit(f"no database at {path}")
    data_range = data_time_range(db.connect(path, read_only=True))
    if data_range is None:
        sys.exit("no positions in the database")
    start = args.start if args.start is not None else data_range[0]
    end = args.end if args.end is not None else data_range[1]
    summary: dict[str, Any] = {"args": {k: str(v) for k, v in vars(args).items()}}
    prov = provenance(summary, (start, end))
    runner = Runner(args)
    prepared = prepare_real(args, start, end)
    if args.merge_lights_ft:  # (the trips don't depend on the lights)
        from aaata_gtfs.model.particle.layout import with_merged_lights

        prepared = replace(prepared, layout=with_merged_lights(prepared.layout, args.merge_lights_ft))
        print(f"lights within {args.merge_lights_ft:.0f} ft after a light folded into it: "
              f"{len(prepared.layout.lights)} lights left", flush=True)
    layout = prepared.layout
    idx = list(range(len(prepared.trips)))
    train_i, val_i, test_i = split_trips(idx, [t.service_date for t in prepared.trips], args.holdout, args.seed,
                                         args.val_dates, args.max_trips)
    long = [i for i in train_i if prepared.trips[i].steps[-1] > args.max_steps]
    train_i = [i for i in train_i if i not in long]
    if args.test_trips is not None:
        test_i = test_i[:args.test_trips]
    train, val, test = ([prepared.trips[i] for i in part] for part in (train_i, val_i, test_i))
    test_obs: list[TripObservations] = [prepared.observations[i] for i in test_i]
    if not train or not test:
        sys.exit(f"{len(idx)} trips: too few to split")
    timepoint = np.mean([t.timepoint for t in train], 0) >= 0.5
    print(f"{layout.key}: {layout.length_ft:.0f} ft, {len(layout.stops)} stops ({int(timepoint.sum())} timepoints), "
          f"{len(layout.lights)} lights; {len(train)} training trips ({sum(len(t.steps) for t in train)} "
          f"observations; {len(long)} longer than {args.max_steps} s left out), {len(val)} validation, "
          f"{len(test)} held out ({sum(len(t.steps) for t in test)})")
    summary.update(layout=layout.key, split={
        "seed": args.seed, "holdout": args.holdout, "val_dates": sorted(args.val_dates), "train": len(train),
        "validation": len(val), "test": len(test), "train_left_out_long": len(long),
        "train_observations": sum(len(t.steps) for t in train),
        "validation_observations": sum(len(t.steps) for t in val),
        "test_observations": sum(len(t.steps) for t in test)})

    # The test targets (as fit_shape.py scores them) and the constant-speed baseline, shared by every start.
    end_ft = float(prepared.grid_layout.cell_centers_ft()[-1])
    train_obs = [prepared.observations[i] for i in train_i]
    speed = float(np.median([(t.dist_ft[-1] - t.dist_ft[0]) / t.steps[-1] for t in train_obs if t.steps[-1] > 0]))
    horizons = np.arange(0, args.max_horizon + 1, args.horizon_step)
    trip, origin = forecast_origins(make_filter_batch(batch_of(test)))
    lags, truth, scored = ping_targets(test_obs, trip, origin, horizons, end_ft)
    origin_class = classify_origins(layout, test, trip, origin)
    n_ll = len(train) if args.train_ll_trips is None else min(args.train_ll_trips, len(train))
    setup = RealSetup(layout, train, val, test, train[:n_ll], test_obs, end_ft, horizons, trip, lags, truth, scored,
                      origin_class)
    if val:  # the validation trips' targets, for choosing starts by forecasts
        v_trip, v_origin = forecast_origins(make_filter_batch(batch_of(val)))
        setup.val_lags, setup.val_truth, setup.val_scored = ping_targets(
            [prepared.observations[i] for i in val_i], v_trip, v_origin, horizons, end_ft)
    summary["origin_classes"] = {name: int((origin_class == c).sum()) for c, name in enumerate(ORIGIN_CLASSES)}
    baseline = constant_speed_scores(test_obs, speed, horizons, end_ft)
    summary["constant_speed"] = {"mph": speed / FTPS_PER_MPH, "forecasts": scores_dict(baseline)}

    base, base_what = initial_params(args, layout, train)
    if (args.starts > 1 or args.seed_starts > 1) and not val:
        sys.exit("--starts / --seed-starts need validation trips (--val-dates): the starts are compared on them")
    starts = start_list(base, args)
    starts = [(with_speed_start(p, args), w) for p, w in starts]
    fits, rows = [], []
    for i, (p0, what) in enumerate(starts):
        res, row, arrays = fit_and_score(runner, setup, p0, {**base_what, **what}, i, args)
        np.savez(out / f"start{i}.npz", allow_pickle=False, **arrays)
        fits.append(res)
        rows.append(row)
    best, chosen_by = choose_start(rows, args) if val else (0, {"loglik": 0, "crps": 0})
    if len(fits) > 1:
        print("\n| start | initial σ | initial r / a | validation log-lik | validation CRPS | test (reported only) | "
              "CRPS 600 s (test) | σ ft | ε | r | a median | τ | s_Q |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for i, r in enumerate(rows):
            v, t, f = r["log_lik"]["validation"], r["log_lik"]["test"], r["fitted"]
            c600 = next((s["crps_ft"] for s in r["forecasts"] if s["horizon_s"] == 600), float("nan"))
            print(f"| {i}{' *' if i == best else ''} | {r['sigma_ft']:.0f} | {r['queue_exit']:.2f} / "
                  f"{r['queue_entry']:.2f} | {v['mean']:.4f} ± {v['sd']:.4f} | "
                  f"{r.get('validation_crps', float('nan')):.1f} | {t['mean']:.4f} | {c600:.0f} | "
                  f"{f['sigma_ft']:.1f} | {f['outlier']:.4f} | {f['queue_exit_r']:.3f} | "
                  f"{f['queue_entry_a_median']:.4f} | {f['red_tau']:.3f} | {f['red_q_sigma']:.3f} |")
        print(f"chosen by validation {args.select_by}: start {best} (by log-likelihood: start {chosen_by['loglik']}; "
              f"by CRPS over {args.select_horizons} s: start {chosen_by['crps']})")
    res, p0 = fits[best], starts[best][0]
    fitted = res.params
    chosen = rows[best]
    summary.update(starts=rows, chosen_start=best, chosen_by=chosen_by, select_by=args.select_by,
                   fitted_summary=chosen["fitted"])
    print(f"\nσ {fitted.sigma_ft:.1f} ft, outliers {fitted.outlier:.3f}, τ {fitted.red_tau:.3f}, queue exit r "
          f"{fitted.queue_exit:.3f}, queue entry a: median {np.median(fitted.seg_queue[1:]):.3f}")
    summary["p_hold"] = hold_table(fitted, None, res.stats, timepoint)
    summary["queue"] = queue_table(fitted, None, res.stats, layout)
    ph = fitted.p_hold[1:]
    print(f"\np_hold (stops after the first): {np.mean(ph < 0.1):.0%} below 0.1, {np.mean(ph > 0.9):.0%} above 0.9; "
          f"timepoints mean {fitted.p_hold[timepoint][1:].mean() if timepoint[1:].any() else float('nan'):.2f}, "
          f"others mean {fitted.p_hold[~timepoint].mean() if (~timepoint).any() else float('nan'):.2f}")
    summary["traces"] = chosen["traces"]

    print("\nlog-likelihood per observation of the chosen start (bootstrap filter)")
    print_log_lik(chosen["log_lik"])
    summary["log_lik"] = chosen["log_lik"]
    results = {"particle": [HorizonScore(**s) for s in chosen["forecasts"]], "constant speed": baseline}
    print(f"\nheld-out forecasts of the chosen start; constant-speed baseline {speed / FTPS_PER_MPH:.1f} mph "
          f"(median over training trips)")
    print_forecast_table(results)
    summary["forecasts"] = {"particle": chosen["forecasts"], "constant speed": scores_dict(baseline)}

    arrays: dict[str, Any] = {**{f"fitted_{k}": v for k, v in fitted.as_dict().items()},
                              **{f"start_{k}": v for k, v in p0.as_dict().items()},
                              **{f"trace_{k}": v for k, v in trace_series(res.trace, layout.segment_lengths_ft()).items()},
                              **provenance_arrays(prov), "layout_key": np.array(layout.key),
                              "chosen_start": np.array(best)}
    for prefix, part in (("train", train), ("val", val), ("test", test)):
        arrays[f"{prefix}_trip_id"] = np.array([t.trip_id or "" for t in part])
        arrays[f"{prefix}_service_date"] = np.array([t.service_date or "" for t in part])
    if args.save_path:
        np.savez_compressed(out / "path.npz", x=np.asarray(res.path.x), k=np.asarray(res.path.k),
                            mode=np.asarray(res.path.mode), kind=np.asarray(res.path.kind),
                            entry=np.asarray(res.path.entry))
    save(out, summary, arrays)


# ------------------------------------------------------------------ network (shared parameters)


def prepare_network(args: argparse.Namespace, start: float, end: float) -> dict[str, Any]:
    """`--routes`' network, each shape's particle layout on it
    (`particle.network.particle_network_layouts`) and its trips, chosen and
    trimmed exactly as `fit_network.py` does (the trajectories on the shape's
    static geometry with its usual stop list; `trim_terminal_waits` with the
    end of the grid layout `network_layouts` builds), each with its grid
    `TripObservations` for scoring. Cached in `<data>/cache/trips/`."""
    import hashlib

    from aaata_gtfs import db
    from aaata_gtfs.config import db_path
    from aaata_gtfs.model.data import trim_terminal_waits, trip_observations
    from aaata_gtfs.model.network import NetworkSettings, build_network, network_layouts, static_shapes
    from aaata_gtfs.model.particle.data import particle_trip, trimmed_like
    from aaata_gtfs.model.particle.network import particle_network_layouts
    from aaata_gtfs.model.trip_cache import PACKAGE, cache_key, cache_path, load_cached, save_cached
    from aaata_gtfs.osm import latest_signals_blob, load_signals
    from aaata_gtfs.shapes import GeometryResolver
    from aaata_gtfs.static_gtfs import StaticGtfs
    from aaata_gtfs.trips import reconstruct_from_db

    blob = latest_signals_blob(args.data_path)
    if blob is None:
        sys.exit("no OSM signals; run scripts/fetch_osm_signals.py first")
    particle_code = hashlib.sha256(b"".join((PACKAGE / "model" / "particle" / f).read_bytes()
                                            for f in ("data.py", "layout.py", "network.py"))).hexdigest()
    session = db.connect(db_path(args.data_path), read_only=True)
    static = StaticGtfs(session)
    version = args.static_version or static.latest_version()
    if version is None:
        sys.exit("no static GTFS loaded")
    cache_file = cache_path(args.data_path, cache_key(db_path(args.data_path), {
        "kind": "particle-network", "start": start, "end": end, "routes": args.routes, "static_version": version,
        "signals": blob.name, "node_ft": args.node_ft, "match_ft": args.match_ft,
        "match_angle_deg": args.match_angle_deg, "group_ft": args.group_ft,
        "min_boundary_gap_ft": args.min_boundary_gap_ft, "trim": not args.keep_layovers,
        "particle_code": particle_code, **({"merge_lights_ft": args.merge_lights_ft} if args.merge_lights_ft else {}),
    }))
    prepared = None if args.no_trip_cache else load_cached(cache_file)
    if prepared is not None:
        print(f"network and trips: loaded from {cache_file}", flush=True)
        return prepared
    t0 = time.time()
    resolver = GeometryResolver(session, static, args.data_path)
    shapes = static_shapes(static, resolver, version, None if args.routes == "all" else args.routes.split(","))
    settings = NetworkSettings(args.node_ft, args.match_ft, args.match_angle_deg)
    net = build_network(shapes, load_signals(blob), settings)
    _, grid = network_layouts(net, max_group_ft=args.group_ft)
    rows, layouts = particle_network_layouts(net, max_group_ft=args.group_ft, min_gap_ft=args.min_boundary_gap_ft,
                                             merge_lights_ft=args.merge_lights_ft)
    usual = {s.key: tuple(st.stop_id for st in s.geometry.stops) for s in shapes}
    trajectories = reconstruct_from_db(session, resolver, start, end).trajectories
    per_shape: dict[str, list[tuple[ParticleTrip, TripObservations]]] = {k: [] for k in layouts}
    for t in trajectories:
        key = t.geometry.key
        if key in per_shape and tuple(s.stop_id for s in t.geometry.stops) == usual[key]:
            per_shape[key].append((particle_trip(t, layouts[key].layout, static),
                                   trip_observations(t, grid[key].layout, static)))
    shape_info: dict[str, dict[str, Any]] = {}
    for key, pairs in per_shape.items():
        g = grid[key].layout
        trips, observations = [p for p, _ in pairs], [o for _, o in pairs]
        if not args.keep_layovers:  # as fit_network.py --trim-terminals, trip by trip
            kept_t, kept_o = [], []
            for trip, obs in zip(trips, observations):
                kept = trim_terminal_waits([obs], end_ft=g.n_cells * g.cell_ft)
                if kept:
                    kept_t.append(trimmed_like(trip, kept[0], obs))
                    kept_o.append(kept[0])
            trips, observations = kept_t, kept_o
        path = net.paths[key]
        shape_info[key] = {"trips": trips, "observations": observations, "end_ft": float(g.cell_centers_ft()[-1]),
                           "route_id": path.route_id, "shape_id": path.shape_id, "stop_ids": usual[key],
                           "shared_fraction": net.shared_fraction(path)}
    prepared = {"static_version": version, "settings": [args.node_ft, args.match_ft, args.match_angle_deg],
                "rows": rows, "layouts": layouts, "shapes": shape_info, "network_stats": net.stats()}
    print(f"network and trips: {len(trajectories)} trajectories reconstructed ({time.time() - t0:.0f} s)", flush=True)
    if not args.no_trip_cache:
        save_cached(cache_file, prepared)
    return prepared


def expected_time_s(layout: ParticleLayout, p: ParticleParams) -> float:
    """Expected seconds end to end without holds: each speed segment at its
    effective speed, plus every light's and stop's mean delay."""
    from aaata_gtfs.model.chain import FTPS_PER_MPH

    lengths = layout.segment_lengths_ft()
    return float((lengths / (p.effective_speed_mph() * FTPS_PER_MPH)).sum() + p.light_delay_s().sum()
                 + p.stop_delay_s().sum())


def network(args: argparse.Namespace) -> None:
    """Several shapes with parameters shared through the street network (P002)."""
    from aaata_gtfs import db
    from aaata_gtfs.config import db_path
    from aaata_gtfs.model.chain import FTPS_PER_MPH
    from aaata_gtfs.model.evaluate import constant_speed_scores, print_forecast_table
    from aaata_gtfs.model.particle.data import batch_of, split_trips
    from aaata_gtfs.model.particle.forecast import forecast_origins, score_samples, trip_scores
    from aaata_gtfs.model.particle.network import (
        NetworkFamily, gather, network_saem, observed_group_speeds, observed_start, uninformed_shared,
    )
    from aaata_gtfs.model.particle.params import ParticleParams
    from aaata_gtfs.model.particle.saem import SaemConfig
    from aaata_gtfs.model.particle.smc import make_filter_batch
    from aaata_gtfs.model.simulate import combine_scores, ping_targets
    from aaata_gtfs.queries import data_time_range

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = db_path(args.data_path)
    if not path.exists():
        sys.exit(f"no database at {path}")
    data_range = data_time_range(db.connect(path, read_only=True))
    if data_range is None:
        sys.exit("no positions in the database")
    start = args.start if args.start is not None else data_range[0]
    end = args.end if args.end is not None else data_range[1]
    summary: dict[str, Any] = {"args": {k: str(v) for k, v in vars(args).items()}}
    prov = provenance(summary, (start, end))
    runner = Runner(args)
    prepared = prepare_network(args, start, end)
    rows, layouts = prepared["rows"], prepared["layouts"]
    print(f"network (static {prepared['static_version']}, routes {args.routes}): {rows.n_groups} parameter groups "
          f"(median {np.median(rows.group_length_ft):.0f} ft), {len(rows.lights)} lights, {len(rows.stops)} "
          f"(stop, route) rows", flush=True)

    # Each shape's split, as fit_network.py's (`split_trips`), then the trips the particle filter can't use.
    wanted = set(args.shapes.split(",")) if args.shapes else None
    shapes: list[dict[str, Any]] = []
    for key, info in prepared["shapes"].items():
        if wanted is not None and info["shape_id"] not in wanted:
            continue
        trips, observations = info["trips"], info["observations"]
        if len(trips) < args.min_trips:
            print(f"  {key}: {len(trips)} trips, left out")
            continue
        idx = list(range(len(trips)))
        train_i, val_i, test_i = split_trips(idx, [t.service_date for t in trips], args.holdout, args.seed,
                                             args.val_dates, args.max_trips)
        dropped = {i for i in idx if len(trips[i].steps) < 2}  # pings in one second only (the grid keeps them)
        long = {i for i in train_i if trips[i].steps[-1] > args.max_steps}
        train_i = [i for i in train_i if i not in dropped and i not in long]
        val_i = [i for i in val_i if i not in dropped]
        test_i = [i for i in test_i if i not in dropped]
        if not train_i or not test_i:
            print(f"  {key}: too few trips to split, left out")
            continue
        sl = layouts[key]
        lay = sl.layout
        train = [trips[i] for i in train_i]
        timepoint = np.mean([t.timepoint for t in train], 0) >= 0.5 if len(lay.stops) else np.zeros(0, dtype=bool)
        print(f"  {key}: {lay.length_ft:.0f} ft, {lay.n_segments} speed segments ({len(lay.boundaries)} boundaries, "
              f"{len(set(sl.segment_row.tolist()))} groups), {len(lay.stops)} stops ({int(timepoint.sum())} "
              f"timepoints), {len(lay.lights)} lights; shared {info['shared_fraction']:.0%}; {len(train)} training "
              f"trips ({sum(len(t.steps) for t in train)} observations; {len(long)} longer than {args.max_steps} s "
              f"left out), {len(val_i)} validation, {len(test_i)} held out; {len(dropped)} with pings in one second "
              f"dropped", flush=True)
        shapes.append({"key": key, "info": info, "sl": sl, "train": train, "val": [trips[i] for i in val_i],
                       "test": [trips[i] for i in test_i], "test_obs": [observations[i] for i in test_i],
                       "val_obs": [observations[i] for i in val_i],
                       "train_obs": [observations[i] for i in train_i], "timepoint": timepoint,
                       "long": len(long), "dropped": len(dropped)})
    if not shapes:
        sys.exit("no shapes with enough trips")
    if args.early_dwell or args.shrink_steps != "none":
        sys.exit("--early-dwell and --shrink-steps aren't implemented for network fits")
    family = NetworkFamily(tuple(s["sl"] for s in shapes), rows, obs_prior(args), fixed_sigma_ft=args.fixed_sigma_ft,
                           obs_nu=args.obs_nu or 0.0)
    batches = [batch_of(s["train"]) for s in shapes]
    summary["network"] = {"static_version": prepared["static_version"], "settings": prepared["settings"],
                          "group_ft": args.group_ft, "groups": rows.n_groups, "lights": len(rows.lights),
                          "stop_rows": len(rows.stops), "stats": prepared["network_stats"]}

    def val_log_lik(theta: ParticleParams) -> dict[str, float]:
        """Validation log-likelihood per observation, pooled over the shapes."""
        total = n = var = 0.0
        for s in shapes:
            if not s["val"]:
                continue
            sl = s["sl"]
            r = runner.log_lik(gather(theta, sl), sl.layout, s["val"], args.val_ll_particles or args.ll_particles,
                               args.ll_repeats)
            k = batch_of(s["val"]).n_scored()
            total += r["mean"] * k
            n += k
            var += (r["sd"] * k) ** 2
        return {"mean": total / n if n else float("nan"), "sd": math.sqrt(var) / n if n else float("nan"),
                "observations": n}

    horizons = np.arange(0, args.max_horizon + 1, args.horizon_step)

    def val_forecasts(theta: ParticleParams) -> list[dict[str, float]]:
        """Validation forecast scores, pooled over the shapes (as the test scores)."""
        parts = []
        for s in shapes:
            if not s["val"]:
                continue
            sl, end_ft = s["sl"], s["info"]["end_ft"]
            v_trip, v_origin = forecast_origins(make_filter_batch(batch_of(s["val"])))
            v_lags, v_truth, v_scored = ping_targets(s["val_obs"], v_trip, v_origin, horizons, end_ft)
            v_samples = np.minimum(runner.forecast(gather(theta, sl), sl.layout, s["val"],
                                                   np.where(v_scored, v_lags, -1), args), end_ft)
            parts.append(score_samples(v_samples, np.nan_to_num(v_truth), v_scored, horizons))
        return scores_dict(combine_scores(parts)) if parts else []

    base = uninformed_shared(rows)
    if args.init_speeds == "observed":  # each group's moving speed from the pings, as fit_network.py starts
        speeds = observed_group_speeds([(s["sl"], s["train"]) for s in shapes], rows.n_groups,
                                       min_speed_ftps=args.start_min_mph * FTPS_PER_MPH)
        base = observed_start(base, speeds)
        print(f"starting speeds observed per group: median {np.median(speeds) / FTPS_PER_MPH:.1f} mph "
              f"(10–90%: {np.percentile(speeds, 10) / FTPS_PER_MPH:.1f}–{np.percentile(speeds, 90) / FTPS_PER_MPH:.1f})")
    if args.init is not None:  # a warm start from another network fit on the same rows
        base = ParticleParams.from_dict(dict(np.load(args.init)), "fitted_")
    parts_what: dict[str, Any] = {}
    base = with_model_parts(base, args, parts_what)
    summary["model_parts"] = parts_what
    has_val = any(s["val"] for s in shapes)
    if (args.starts > 1 or args.seed_starts > 1) and not has_val:
        sys.exit("--starts / --seed-starts need validation trips (--val-dates): the starts are compared on them")
    starts = start_list(base, args)
    if args.fixed_sigma_ft is not None:  # σ is held, so every start begins there too
        starts = [(replace(p, sigma_ft=args.fixed_sigma_ft), {**w, "sigma_ft": args.fixed_sigma_ft})
                  for p, w in starts]
    starts = [(with_speed_start(with_obs_start(p, args), args), w) for p, w in starts]
    config = SaemConfig(args.particles, args.iters, args.burn_in, args.alpha)
    fits, fit_rows = [], []
    for i, (p0, what) in enumerate(starts):
        t0 = time.time()

        def progress(k: int, theta: ParticleParams, it: IterationInfo, i: int = i) -> None:
            if k <= 3 or k % max(args.iters // 20, 1) == 0:
                print(f"  [start {i}] iter {k}: {it.seconds:.2f} s (filters {it.filter_seconds:.2f} s), ESS/N "
                      f"{it.ess:.3f}, changed {it.changed:.3f}, γ {it.gamma:.3f}, σ {theta.sigma_ft:.1f} ft, "
                      f"ε {theta.outlier:.4f}, r {theta.queue_exit:.3f}, widest step (1e-6 quantile) "
                      f"{float(np.exp(theta.seg_mu + 4.75 * theta.seg_sigma).max()):.0f} ft, step sd median / p90 "
                      f"{np.median(theta.seg_sigma):.2f} / {np.percentile(theta.seg_sigma, 90):.2f}{parts_text(theta)}"
                      f"{obs_text(theta)}{speed_text(theta)}", flush=True)

        if args.score_only:  # one sweep at θ = --init for the diagnostics' statistics; θ itself unchanged
            res = network_saem(family, p0, batches, replace(config, n_iter=1, burn_in=1), runner.seed + 1000 * i,
                               None, runner.options)
            res = replace(res, params=p0, trace=[p0])
        else:
            res = network_saem(family, p0, batches, config, runner.seed + 1000 * i, progress, runner.options)
        print(f"[start {i}] SAEM: {args.iters} iterations in {time.time() - t0:.0f} s", flush=True)
        row: dict[str, Any] = {**what, "iterations": iteration_stats(res.info, args.burn_in),
                               "fitted": {"sigma_ft": res.params.sigma_ft, "outlier": res.params.outlier,
                                          "queue_exit_r": res.params.queue_exit, "red_tau": res.params.red_tau,
                                          "red_q_sigma": res.params.red_q_sigma,
                                          "queue_entry_a_median": float(np.median(res.params.seg_queue))}}
        if has_val:
            t1 = time.time()
            row["validation"] = val_log_lik(res.params)
            row["validation_forecasts"] = val_forecasts(res.params)
            row["validation_crps"] = mean_crps(row["validation_forecasts"], horizons, select_horizons(args, horizons))
            print(f"start {i}: validation log-lik {row['validation']['mean']:.4f} ± {row['validation']['sd']:.4f}, "
                  f"mean CRPS over {args.select_horizons} s {row['validation_crps']:.1f} ft "
                  f"({time.time() - t1:.0f} s)", flush=True)
        np.savez(out / f"start{i}.npz", allow_pickle=False, **{f"fitted_{k}": v for k, v in res.params.as_dict().items()},
                 **{f"start_{k}": v for k, v in p0.as_dict().items()})
        fits.append(res)
        fit_rows.append(row)
    best, chosen_by = choose_start(fit_rows, args) if has_val else (0, {"loglik": 0, "crps": 0})
    if len(fits) > 1:
        print("\n| start | initial σ | initial r / a | validation log-lik | validation CRPS | σ ft | ε | r | a median "
              "| τ | s_Q |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for i, r in enumerate(fit_rows):
            v, f = r["validation"], r["fitted"]
            print(f"| {i}{' *' if i == best else ''} | {r['sigma_ft']:.0f} | {r['queue_exit']:.2f} / "
                  f"{r['queue_entry']:.2f} | {v['mean']:.4f} ± {v['sd']:.4f} | {r['validation_crps']:.1f} | "
                  f"{f['sigma_ft']:.1f} | {f['outlier']:.4f} | {f['queue_exit_r']:.3f} | "
                  f"{f['queue_entry_a_median']:.4f} | {f['red_tau']:.3f} | {f['red_q_sigma']:.3f} |")
        print(f"chosen by validation {args.select_by}: start {best} (by log-likelihood: start {chosen_by['loglik']}; "
              f"by CRPS over {args.select_horizons} s: start {chosen_by['crps']})")
    res, p0 = fits[best], starts[best][0]
    fitted = res.params
    summary.update(starts=fit_rows, chosen_start=best, chosen_by=chosen_by, select_by=args.select_by)
    print(f"\nshared: σ {fitted.sigma_ft:.1f} ft, outliers {fitted.outlier:.4f}, τ {fitted.red_tau:.3f}, s_Q "
          f"{fitted.red_q_sigma:.3f}, queue exit r {fitted.queue_exit:.3f} (mean queue {1 / fitted.queue_exit:.0f} s)")
    series = trace_series(res.trace, np.asarray(rows.group_length_ft, dtype=float))
    summary["traces"] = {k: trace_stats(v, args.burn_in) for k, v in series.items()}

    # Per shape: its parameters, held-out likelihood and forecasts (scored as fit_network.py scores them).
    shape_dir = out / "shapes"
    shape_dir.mkdir(exist_ok=True)
    fitted_scores, baseline_scores = [], []
    ll_total = n_total = 0.0
    summary["shapes"] = []
    for i, s in enumerate(shapes):
        sl, info = s["sl"], s["info"]
        lay = sl.layout
        name = info["shape_id"]
        theta = gather(fitted, sl)
        tp = s["timepoint"]
        print(f"\n===== {name} (route {info['route_id']}) =====", flush=True)
        holds = hold_table(theta, None, res.shape_stats[i], tp)
        queue = queue_table(theta, None, res.shape_stats[i], lay)
        ph, tp1 = theta.p_hold[1:], tp[1:]
        print(f"p_hold (stops after the first): {np.mean(ph < 0.1):.0%} below 0.1, {np.mean(ph > 0.9):.0%} above 0.9;"
              f" timepoints mean {ph[tp1].mean() if tp1.any() else float('nan'):.2f}, others mean "
              f"{ph[~tp1].mean() if (~tp1).any() else float('nan'):.2f}")
        own = res.shape_stats[i]
        out_share = float(own.obs_outliers) / max(float(own.obs_n), 1.0)
        rms = math.sqrt(float(own.obs_sumsq) / max(float(own.obs_n - own.obs_outliers), 1.0))
        print(f"last sampled paths: {out_share:.1%} of training pings labelled outliers, rms residual of the rest "
              f"{rms:.1f} ft")
        full = [t for t in s["train_obs"] if t.dist_ft[-1] - t.dist_ft[0] > 0.5 * lay.length_ft]
        observed_s = float(np.median([t.steps[-1] * lay.length_ft / (t.dist_ft[-1] - t.dist_ft[0]) for t in full]))
        model_s = expected_time_s(lay, theta)
        fs = fit_summary(lay, theta)
        print(f"end to end: model {model_s / 60:.1f} min without holds (effective speed {fs['effective_mph_lw']:.1f} "
              f"mph length-weighted); training trips {observed_s / 60:.1f} min (median, scaled to the full length)")
        ll, ll_trips = runner.log_lik(theta, lay, s["test"], args.ll_particles, args.ll_repeats, per_trip=True)
        k_obs = batch_of(s["test"]).n_scored()
        ll_total += ll["mean"] * k_obs
        n_total += k_obs
        print(f"held-out log-likelihood per observation: {ll['mean']:.4f} ± {ll['sd']:.4f} ({len(s['test'])} trips)",
              flush=True)
        end_ft = info["end_ft"]
        speed = float(np.median([(t.dist_ft[-1] - t.dist_ft[0]) / t.steps[-1] for t in s["train_obs"]
                                 if t.steps[-1] > 0]))
        trip, origin = forecast_origins(make_filter_batch(batch_of(s["test"])))
        lags, truth, scored = ping_targets(s["test_obs"], trip, origin, horizons, end_ft)
        t0 = time.time()
        # Beyond the grid's last cell centre counts as there, as the grid model scores it.
        samples = np.minimum(runner.forecast(theta, lay, s["test"], np.where(scored, lags, -1), args), end_ft)
        results = {"particle": score_samples(samples, np.nan_to_num(truth), scored, horizons),
                   "constant speed": constant_speed_scores(s["test_obs"], speed, horizons, end_ft)}
        print(f"{name}: held-out forecasts ({time.time() - t0:.0f} s); constant-speed baseline "
              f"{speed / FTPS_PER_MPH:.1f} mph")
        print_forecast_table(results)
        fitted_scores.append(results["particle"])
        baseline_scores.append(results["constant speed"])
        summary["shapes"].append({
            "key": s["key"], "shape_id": name, "route_id": info["route_id"], "stop_ids": list(info["stop_ids"]),
            "shared_fraction": info["shared_fraction"], "speed_segments": lay.n_segments,
            "boundaries": len(lay.boundaries), "stops": len(lay.stops), "lights": len(lay.lights),
            "split": {"train": len(s["train"]), "validation": len(s["val"]), "test": len(s["test"]),
                      "train_left_out_long": s["long"], "one_second_dropped": s["dropped"],
                      "test_observations": sum(len(t.steps) for t in s["test"])},
            "fitted_summary": fs, "expected_time_s": model_s, "observed_time_s": observed_s,
            "train_outlier_share": out_share, "train_rms_residual_ft": rms,
            "p_hold": holds, "queue": queue, "log_lik": {"test": ll},
            "forecasts": {k: scores_dict(v) for k, v in results.items()},
            "params": f"shapes/{name}/params.npz", "layout": f"shapes/{name}/layout.json",
        })
        d = shape_dir / name
        d.mkdir(exist_ok=True)
        np.savez(d / "params.npz", allow_pickle=False, **{f"fitted_{k}": v for k, v in theta.as_dict().items()},
                 **{f"start_{k}": v for k, v in gather(p0, sl).as_dict().items()}, layout_key=np.array(s["key"]),
                 timepoint=tp)
        (d / "layout.json").write_text(json.dumps(lay.to_dict(), indent=1))
        # Per test trip, for paired comparisons: log-likelihood ([repeats, trips]) and forecast scores ([trips, H]).
        by_trip = trip_scores(samples, np.nan_to_num(truth), scored, trip, len(s["test"]))
        np.savez(d / "test_scores.npz", allow_pickle=False, log_lik=ll_trips,
                 n_obs=np.array([len(t.steps) - 1 for t in s["test"]]), horizons=horizons,
                 trip_id=np.array([t.trip_id or "" for t in s["test"]]),
                 service_date=np.array([t.service_date or "" for t in s["test"]]), **by_trip)
    overall = {"particle": combine_scores(fitted_scores), "constant speed": combine_scores(baseline_scores)}
    print(f"\n===== all shapes =====\nheld-out log-likelihood per observation: {ll_total / n_total:.4f}")
    print("held-out forecasts, all shapes (weighted by forecasts)")
    print_forecast_table(overall)
    summary["log_lik_all"] = ll_total / n_total
    summary["forecasts_all"] = {k: scores_dict(v) for k, v in overall.items()}

    arrays: dict[str, Any] = {**{f"fitted_{k}": v for k, v in fitted.as_dict().items()},
                              **{f"start_{k}": v for k, v in p0.as_dict().items()},
                              **{f"trace_{k}": v for k, v in series.items()},
                              **provenance_arrays(prov), "chosen_start": np.array(best),
                              "group_length_ft": rows.group_length_ft, "light_nodes": np.array(rows.lights, dtype=int),
                              "stop_nodes": np.array([n for n, _ in rows.stops], dtype=int),
                              "stop_routes": np.array([r for _, r in rows.stops]),
                              "shape_keys": np.array([s["key"] for s in shapes]),
                              "static_version": np.array(prepared["static_version"])}
    for s in shapes:
        name = s["info"]["shape_id"]
        arrays[f"{name}_segment_row"] = s["sl"].segment_row
        arrays[f"{name}_light_row"] = s["sl"].light_row
        arrays[f"{name}_stop_row"] = s["sl"].stop_row
        for prefix, part in (("train", s["train"]), ("val", s["val"]), ("test", s["test"])):
            arrays[f"{name}_{prefix}_trip_id"] = np.array([t.trip_id or "" for t in part])
            arrays[f"{name}_{prefix}_service_date"] = np.array([t.service_date or "" for t in part])
    save(out, summary, arrays)


def main() -> None:
    from aaata_gtfs.config import DATA_PATH
    from aaata_gtfs.model.evaluate import parse_time

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0,
                        help="Seed: the simulated study (recovery) or the split (real), and the sampler (default: 0)")
    common.add_argument("--sampler-seed", type=int,
                        help="Seed of the sampler, if not --seed (several chains on the same data)")
    common.add_argument("--particles", type=int, default=100, help="Particles per trip in PGAS (default: 100)")
    common.add_argument("--iters", type=int, default=400, help="SAEM iterations (default: 400)")
    common.add_argument("--burn-in", type=int, default=200, help="Iterations with γ = 1 (default: 200)")
    common.add_argument("--alpha", type=float, default=0.7, help="γ_k = (k - burn_in)^-alpha after (default: 0.7)")
    common.add_argument("--device", choices=("cpu", "gpu"), default="cpu",
                        help="Host CPU devices, or the one GPU in CUDA_VISIBLE_DEVICES (default: cpu)")
    common.add_argument("--shards", type=int, default=1,
                        help="On CPU: split the trips over this many host devices, one thread each (default: 1)")
    common.add_argument("--max-step-ft", type=float, default=300.0,
                        help="The longest one-second step the crossing passes allow for (default: 300)")
    common.add_argument("--forecast-particles", type=int, default=500, help="Bootstrap particles for forecasts")
    common.add_argument("--forecast-samples", type=int, default=200, help="Simulated futures per forecast origin")
    common.add_argument("--fixed-sigma-ft", type=float,
                        help="Hold the observation noise σ at this value (ft) instead of fitting it; the outlier "
                             "share ε is still fitted (default: fit σ)")
    common.add_argument("--held-fixes", action="store_true",
                        help="Observation model with held fixes: a ping may repeat the previous one exactly (E028)")
    common.add_argument("--obs-nu", type=float,
                        help="Student-t observation errors with these degrees of freedom (fixed; E028; default: normal)")
    common.add_argument("--sigma-prior-ft", type=float,
                        help="Centre of σ's pseudo-observations (ft; default 20, Prior.sigma_ft)")
    common.add_argument("--sigma-prior-weight", type=float,
                        help="How many pseudo-observations of σ (an inverse-gamma prior on σ², MAP; default 1)")
    common.add_argument("--speed-trip-tau", type=float,
                        help="Add the per-trip log speed factor, starting with this sd (E027; default: off)")
    common.add_argument("--speed-ar-tau", type=float,
                        help="Add the AR(1) log speed deviation, starting with this sd (E027; default: off)")
    common.add_argument("--speed-ar-rho", type=float, default=0.99,
                        help="... and this per-second autocorrelation (default: 0.99)")
    common.add_argument("--out", type=Path, required=True, help="Output directory")

    rec = sub.add_parser("recovery", parents=[common], help="Parameter recovery and forecasts on simulated trips")
    rec.add_argument("--length-mi", type=float, default=2.0)
    rec.add_argument("--trips", type=int, default=40, help="Training trips (default: 40)")
    rec.add_argument("--test-trips", type=int, default=20, help="Held-out trips (default: 20)")
    rec.add_argument("--sigma-ft", type=float, default=20.0, help="True observation noise (default: 20 ft)")
    rec.add_argument("--no-eval", action="store_true", help="Skip held-out likelihood and forecasts")
    rec.add_argument("--fitted", type=Path, help="Evaluate this run's params.npz instead of fitting (same seed etc.)")
    rec.add_argument("--ll-particles", type=int, default=5000, help="Bootstrap particles for held-out likelihood")
    rec.add_argument("--ll-repeats", type=int, default=10, help="Independent bootstrap runs (default: 10)")
    rec.add_argument("--eval-trips", type=int, default=100, help="Fresh trips for forecasts (default: 100)")
    rec.add_argument("--max-horizon", type=int, default=600, help="Longest forecast horizon, s (default: 600)")
    rec.add_argument("--horizon-step", type=int, default=60, help="Between forecast horizons, s (default: 60)")

    data = argparse.ArgumentParser(add_help=False)  # real data: the trips, their split, starts and scoring
    data.add_argument("--data-path", type=Path, default=DATA_PATH, help=f"Data directory (default: {DATA_PATH})")
    data.add_argument("--start", type=parse_time, help="ISO-8601 (local if naive; default: the earliest data)")
    data.add_argument("--end", type=parse_time, help="ISO-8601 (local if naive; default: the latest data)")
    data.add_argument("--holdout", type=float, default=0.25, help="Share of trips held out for test (default: 0.25)")
    data.add_argument("--val-dates", type=lambda v: set(v.split(",")), default=set(),
                      help="Comma-separated service dates (YYYYMMDD) of the non-test trips held apart for validation")
    data.add_argument("--test-trips", type=int, help="Score only the first N test trips (default: all)")
    data.add_argument("--max-trips", type=int, help="Use at most this many training trips (per shape; default: all)")
    data.add_argument("--max-steps", type=int, default=7200,
                      help="Leave training trips observed longer than this out (s; the filters pad to the longest)")
    data.add_argument("--keep-layovers", action="store_true",
                      help="Don't trim terminal waits (by default the trips are trimmed as fit_shape.py "
                           "--trim-terminals)")
    data.add_argument("--no-trip-cache", action="store_true",
                      help="Rebuild the trips instead of using <data>/cache/trips")
    data.add_argument("--starts", type=int, default=1,
                      help="Fits from different starting values (saem.start_values), the best by validation "
                           "log-likelihood (default: 1)")
    data.add_argument("--start-sigmas",
                      help="Comma-separated initial σ (ft) the starts cycle through (default: 15,30,60,120; with one "
                           "start and no value, the uninformed 50 ft or --init's)")
    data.add_argument("--init", type=Path, help="Start from this fit's params.npz instead of uninformed values")
    data.add_argument("--ll-particles", type=int, default=2000, help="Bootstrap particles for held-out likelihood")
    data.add_argument("--ll-repeats", type=int, default=3)
    data.add_argument("--max-horizon", type=int, default=900, help="Longest forecast horizon, s (default: 900)")
    data.add_argument("--horizon-step", type=int, default=60, help="Between forecast horizons, s (default: 60)")
    data.add_argument("--accel-steps", type=int, default=0,
                    help="Acceleration from standstill: the first K steps after a standstill get their own speed "
                         "factor, starting at 1 (E029; default 0: off)")
    data.add_argument("--accel-start-ftps2", type=float, default=4.0,
                    help="Start the acceleration factors at a constant acceleration from rest to 30 ft/s, in ft/s² "
                         "(default 4; 0 or less: every factor 1, the plain model's law)")
    data.add_argument("--early-dwell", action="store_true",
                    help="Early-aware stops: arrivals before the scheduled departure get their own P(dwell) and "
                         "dwell law, starting equal to the late ones (E029)")
    data.add_argument("--tod-offsets", action="store_true",
                    help="Time-of-day offsets of the mean log step, shared by the segments (E030)")
    data.add_argument("--regimes", action="store_true",
                    help="A free / slow regime per segment visit, P(slow) per segment, one shared shift (E030)")
    data.add_argument("--shrink-steps", choices=("none", "eb"), default="none",
                    help="eb: shrink the segments' step laws to shared values, strength by empirical Bayes (E030)")
    data.add_argument("--shrink-nu0", type=float, help="With --shrink-steps eb: fix the prior's ν0 (pseudo-steps)")
    data.add_argument("--shrink-kappa0", type=float, help="With --shrink-steps eb: fix the prior's κ0 (pseudo-steps)")
    data.add_argument("--merge-lights-ft", type=float,
                      help="Fold a light within this distance after another light into it (one signal at the first; "
                           "E031's segment 44: default: keep every light)")
    data.add_argument("--seed-starts", type=int, default=0,
                      help="K starts from the same starting values that differ only in the sampler seed (start i "
                           "uses --seed + 1000 i), chosen on the validation days (instead of --starts)")
    data.add_argument("--select-by", choices=("loglik", "crps"), default="loglik",
                      help="Choose among starts by validation log-likelihood per observation, or by validation "
                           "forecast CRPS (the mean over --select-horizons); the other is reported (default: loglik)")
    data.add_argument("--select-horizons", default="60-900",
                      help="Horizons (s) whose validation CRPS is averaged for --select-by crps: 'A-B' for every "
                           "forecast horizon from A to B, or a comma-separated list (default: 60-900)")
    data.add_argument("--val-ll-particles", type=int,
                      help="Bootstrap particles for the validation log-likelihood (default: --ll-particles)")

    rl = sub.add_parser("real", parents=[common, data], help="One real shape, prepared and split as fit_shape.py")
    rl.add_argument("--shape-id", help="GTFS shape id (default: the one with the most trajectories)")
    rl.add_argument("--init-sigma-ft", type=float, help="Then set the starting observation noise σ (ft)")
    rl.add_argument("--init-queue", choices=("base", "long"), default="base",
                    help="Then 'long': start with long, rare queued stops (r 0.1, a 0.02 on every segment)")
    rl.add_argument("--init-speeds", choices=("base", "observed", "perturbed"), default="base",
                    help="Then set each segment's moving speed to its observed one (saem.observed_speed_start), "
                         "or multiply it by a seeded log-normal factor (--init-speed-sd)")
    rl.add_argument("--init-speed-sd", type=float, default=0.3, help="sd of log of --init-speeds perturbed's factor")
    rl.add_argument("--train-ll-trips", type=int,
                    help="Report the training log-likelihood on the first this many training trips (default: all)")
    rl.add_argument("--save-path", action="store_true", help="Also save the chosen fit's last sampled paths (path.npz)")

    nw = sub.add_parser("network", parents=[common, data],
                        help="Several shapes sharing parameters through the street network, as fit_network.py")
    nw.add_argument("--routes", default="4,104", help="Comma-separated route ids, or \"all\" (default: 4,104)")
    nw.add_argument("--shapes", help="Comma-separated shape ids to fit (default: every shape of --routes with "
                                     "--min-trips trips); the network is still --routes'")
    nw.add_argument("--static-version", help="Static GTFS version id (default: the latest fetched)")
    nw.add_argument("--min-trips", type=int, default=8,
                    help="Leave out shapes with fewer (trimmed) trajectories than this (default: 8, as fit_network.py)")
    nw.add_argument("--node-ft", type=float, default=25.0, help="Network node spacing, ft (default: 25)")
    nw.add_argument("--match-ft", type=float, default=30.0, help="Shape matching distance, ft (default: 30)")
    nw.add_argument("--match-angle-deg", type=float, default=45.0, help="Shape matching angle (default: 45)")
    nw.add_argument("--group-ft", type=float,
                    help="Cut parameter groups longer than this into equal pieces (default: no limit)")
    nw.add_argument("--min-boundary-gap-ft", type=float, default=25.0,
                    help="Drop group boundaries closer than this to an element, an end or each other (default: 25)")
    nw.add_argument("--init-speeds", choices=("uninformed", "observed"), default="uninformed",
                    help="Starting moving speeds: 25 mph everywhere, or each group's mean speed between pings "
                         "(as fit_network.py's starting values; default: uninformed)")
    nw.add_argument("--score-only", action="store_true",
                    help="Don't fit: score --init's shared parameters (one sweep at them gives the diagnostics' "
                         "statistics); for rescoring an earlier fit on the same rows and trips")
    nw.add_argument("--start-min-mph", type=float, default=8.0,
                    help="With --init-speeds observed, only ping intervals at least this fast (default: 8, as E019)")

    args = parser.parse_args()
    configure_jax(args)
    if args.command == "recovery":
        recovery(args)
    elif args.command == "real":
        real(args)
    else:
        network(args)


if __name__ == "__main__":
    main()
