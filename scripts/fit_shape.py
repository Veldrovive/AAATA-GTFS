"""
Fits the bus position model to the clean trajectories of one shape (by MLE,
full-batch L-BFGS, no covariates) and evaluates it on held-out trips.

Trips are split at random into training and held-out sets (`--holdout`).
Segment speeds start from the speeds observed in the training trips
(`model.data.starting_params`). The fit is scored by the held-out
log-likelihood and by position forecasts: from every held-out ping, the
forecast h seconds ahead against the observed later ping nearest h (a bus that
has reached the end is scored there), compared with the starting values and a
constant-speed baseline. The observed pings are noisy, so the scores include
the observation noise. Needs the `model` extra (`uv sync --extra model`) and an
OSM signals blob (`scripts/fetch_osm_signals.py`).
"""
import argparse
import logging
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, LOCAL_TZ, db_path
from aaata_gtfs.model.chain import FTPS_PER_MPH, NO_HOLD, ModelParams
from aaata_gtfs.model.data import (
    TripObservations, by_layout, keep_elements, make_batch, starting_params, trim_terminal_waits,
)
from aaata_gtfs.model.fit import fit_adam, fit_lbfgs, mean_log_likelihood
from aaata_gtfs.model.forward import ForwardModel, Parameters
from aaata_gtfs.model.layout import CELL_FT, MAX_ADVANCE
from aaata_gtfs.model.simulate import (
    HorizonScore, combine_scores, mean_phase_duration_s, ping_targets, score_forecasts, segment_speeds_mph,
)
from aaata_gtfs.model.summary import KINDS as ELEMENT_CHOICES
from aaata_gtfs.osm import latest_signals_blob, load_signals
from aaata_gtfs.queries import data_time_range
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs
from aaata_gtfs.trips import reconstruct_from_db


def parse_time(value: str) -> float:
    t = datetime.fromisoformat(value)
    return (t if t.tzinfo else t.replace(tzinfo=LOCAL_TZ)).timestamp()


def code_version() -> str:
    """The git commit this ran from, with "-dirty" if the tree had changes."""
    repo = Path(__file__).resolve().parents[1]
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


def model_scores(model: ForwardModel, theta: Parameters, trips: list[TripObservations], horizons: np.ndarray,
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


def load_params(path: Path, prefix: str = "fitted") -> dict[str, Any]:
    """The `ModelParams` fields saved in an `--out` file (those present)."""
    f = np.load(path)
    return {field.name: f[f"{prefix}_{field.name}"] for field in fields(ModelParams) if f"{prefix}_{field.name}" in f}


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the bus position model to one shape's trajectories.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help=f"Data directory (default: {DATA_PATH})")
    parser.add_argument("--start", type=parse_time, help="ISO-8601 (local if naive; default: the earliest data)")
    parser.add_argument("--end", type=parse_time, help="ISO-8601 (local if naive; default: the latest data)")
    parser.add_argument("--shape-id", help="GTFS shape id (default: the one with the most trajectories)")
    parser.add_argument("--holdout", type=float, default=0.25, help="Share of trips held out (default: 0.25)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the train / held-out split (default: 0)")
    parser.add_argument("--fit-seed", type=int,
                        help="Seed for the Adam minibatches (default: --seed), to rerun a fit on the same split")
    parser.add_argument("--max-trips", type=int, help="Use at most this many training trips (default: all)")
    parser.add_argument("--cell-ft", type=float, default=CELL_FT, help=f"Cell length, ft (default: {CELL_FT:g})")
    parser.add_argument("--max-advance", type=int, default=MAX_ADVANCE,
                        help=f"Most cells advanced per second (default: {MAX_ADVANCE})")
    parser.add_argument("--elements", choices=sorted(ELEMENT_CHOICES), default="all",
                        help="Which elements the model has; the others become plain segment boundaries, so the "
                        "segments stay the same (default: all)")
    parser.add_argument("--segments-only", action="store_true", help="Same as --elements none")
    parser.add_argument("--no-holds", action="store_true", help="Stops never hold at timepoints")
    parser.add_argument("--queue", action="store_true", help="Add the queued state (stopped in traffic)")
    parser.add_argument("--light-queue-ft", type=float, default=0.0,
                        help="With --queue: each light's approach zone (ft) gets its own queue entry (default: 0, none)")
    parser.add_argument("--soft-holds", action="store_true",
                        help="Learn the probability that an early bus holds at a timepoint (else it always does)")
    parser.add_argument("--crawl", action="store_true", help="With --queue: queued buses creep forward")
    parser.add_argument("--start-min-mph", type=float, default=0.0,
                        help="Start segment speeds from ping intervals at least this fast (default: 0, all)")
    parser.add_argument("--max-iter", type=int, default=100, help="L-BFGS iterations (default: 100)")
    parser.add_argument("--adam-iters", type=int, default=0,
                        help="Minibatch Adam steps before L-BFGS (default: 0, L-BFGS only)")
    parser.add_argument("--batch-size", type=int, default=8, help="Trips per Adam minibatch (default: 8)")
    parser.add_argument("--lr", type=float, default=0.05, help="Adam learning rate (default: 0.05)")
    parser.add_argument("--lbfgs-chunk", type=int,
                        help="Trips per forward / backward pass in L-BFGS, accumulating the gradient (the same fit "
                             "in less GPU memory: ~0.6 GB per trip; default: all at once)")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cuda:0 (default: cpu)")
    parser.add_argument("--threads", type=int, help="torch CPU threads")
    parser.add_argument("--max-gpu-gb", type=float,
                        help="Cap this process's GPU memory (GB): on a shared GPU, we fail with out-of-memory "
                             "instead of pushing out the others (default: no cap)")
    parser.add_argument("--max-horizon", type=int, default=900, help="Longest forecast horizon, s (default: 900)")
    parser.add_argument("--horizon-step", type=int, default=60, help="Between forecast horizons, s (default: 60)")
    parser.add_argument("--chunk", type=int, default=2, help="Held-out trips forecast at once (default: 2)")
    parser.add_argument("--out", type=Path, help="Save the starting and fitted parameters and the split (.npz)")
    parser.add_argument("--trim-terminals", action="store_true",
                        help="Drop stationary pings before departure and after coming to rest (model.data.trim_terminal_waits)")
    parser.add_argument("--init", type=Path,
                        help="Start from a saved fit (--out file of the same shape); new parameters start as usual")
    args = parser.parse_args()
    if args.segments_only:
        args.elements = "none"
    kinds = ELEMENT_CHOICES[args.elements]
    holds = "stop" in kinds and not args.no_holds
    if args.light_queue_ft > 0 and "light" not in kinds:
        parser.error("--light-queue-ft needs lights")
    if args.soft_holds and not holds:
        parser.error("--soft-holds needs stops with holds")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.max_gpu_gb is not None:
        if not args.device.startswith("cuda"):
            parser.error("--max-gpu-gb needs a cuda --device")
        device = torch.device(args.device)
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gpu_gb * 1e9 / total), device)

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
    start = args.start if args.start is not None else data_range[0]
    end = args.end if args.end is not None else data_range[1]
    version = code_version()
    print(f"command: {shlex.join(sys.argv)}")
    print(f"code: {version}; data: {datetime.fromtimestamp(start, LOCAL_TZ).isoformat()} to "
          f"{datetime.fromtimestamp(end, LOCAL_TZ).isoformat()}")
    static = StaticGtfs(session)
    resolver = GeometryResolver(session, static, args.data_path)
    trajectories = reconstruct_from_db(session, resolver, start, end).trajectories
    groups = by_layout(trajectories, load_signals(blob), static, cell_ft=args.cell_ft, max_advance=args.max_advance)
    if args.shape_id is not None:
        groups = [g for g in groups if g[0].key.endswith(f":{args.shape_id}")]
    if not groups:
        sys.exit("no trajectories for that shape")
    layout, trips = max(groups, key=lambda g: len(g[1]))
    if args.trim_terminals:
        trips = trim_terminal_waits(trips, end_ft=layout.n_cells * layout.cell_ft)
    if args.elements != "all" or not holds:
        layout, trips = keep_elements(layout, trips, kinds, holds)
    order = np.random.default_rng(args.seed).permutation(len(trips))
    n_test = round(args.holdout * len(trips))
    test = [trips[i] for i in order[:n_test]]
    train = [trips[i] for i in order[n_test:]][: args.max_trips]
    if not train or not test:
        sys.exit(f"{len(trips)} trips: too few to split")
    print(f"{layout.key}: {layout.n_cells} cells of {layout.cell_ft:g} ft, {layout.n_segments} segments, "
          f"{len(layout.stops)} stops, {len(layout.lights)} lights")
    print(f"{len(train)} training trips ({sum(len(t.steps) for t in train)} observations), "
          f"{len(test)} held out ({sum(len(t.steps) for t in test)})")

    model = ForwardModel(layout, device=args.device)
    initial = starting_params(layout, train, min_speed_mph=args.start_min_mph, queue=args.queue,
                              light_queue_ft=args.light_queue_ft, crawl=args.crawl, soft_holds=args.soft_holds)
    if args.init is not None:
        saved = load_params(args.init)
        floats = {"sigma_ft", "outlier", "queue_exit", "light_queue_exit", "light_queue_ft"}
        saved = {k: float(v) if k in floats else v for k, v in saved.items()}
        # Keep the new model's structure: only take what it has.
        keep: dict[str, Any] = {k: v for k, v in saved.items() if getattr(initial, k) is not None and k != "light_queue_ft"}
        if saved.get("light_queue_ft", 0.0) != initial.light_queue_ft:
            keep = {k: v for k, v in keep.items() if not k.startswith("light_queue")}
        initial = replace(initial, **keep)
        print(f"starting from {args.init}: {', '.join(sorted(keep))}")

    def parameters(params: ModelParams) -> Parameters:
        theta = Parameters(layout, queue=args.queue, light_queue_ft=args.light_queue_ft, crawl=args.crawl,
                           soft_holds=args.soft_holds)
        return theta.set_from(params).to(args.device)

    theta = parameters(initial)
    timepoints = sorted({int(j) for t in train for j in np.flatnonzero(t.sched_steps != NO_HOLD)})
    summarise("start", initial, model, timepoints)
    lls = {"start": (mean_log_likelihood(model, theta, train), mean_log_likelihood(model, theta, test))}
    t0 = time.time()
    if args.adam_iters:
        fit_adam(model, theta, train, n_iter=args.adam_iters, lr=args.lr, batch_size=args.batch_size,
                 seed=args.seed if args.fit_seed is None else args.fit_seed)
        print(f"Adam: {args.adam_iters} minibatches of {args.batch_size} trips in {time.time() - t0:.0f} s; "
              f"mean log-lik {mean_log_likelihood(model, theta, train):.4f}")
    history = fit_lbfgs(model, theta, train, max_iter=args.max_iter, chunk=args.lbfgs_chunk) if args.max_iter else []
    print(f"fit: {len(history)} L-BFGS evaluations, {time.time() - t0:.0f} s in all")
    lls["fitted"] = (mean_log_likelihood(model, theta, train), mean_log_likelihood(model, theta, test))
    print("\nmean log-likelihood per observation   train   held-out")
    for name, (a, b) in lls.items():
        print(f"  {name:<34}{a:8.3f} {b:9.3f}")
    fitted = theta.to_params()
    summarise("\nfitted", fitted, model, timepoints)

    # Forecasts on the held-out trips.
    end_ft = float(layout.cell_centers_ft()[-1])
    speed = float(np.median([(t.dist_ft[-1] - t.dist_ft[0]) / t.steps[-1] for t in train if t.steps[-1] > 0]))
    horizons = np.arange(0, args.max_horizon + 1, args.horizon_step)
    t0 = time.time()
    results = {"fitted": model_scores(model, theta, test, horizons, args.chunk),
               "start": model_scores(model, parameters(initial), test, horizons, args.chunk),
               "constant speed": constant_speed_scores(test, speed, horizons, end_ft)}
    print(f"\nheld-out forecasts ({time.time() - t0:.0f} s); constant-speed baseline {speed / FTPS_PER_MPH:.1f} mph "
          f"(median over training trips)")
    print("mean |forecast median − observed| (ft), 80% interval coverage, CRPS (ft)")
    print(f"{'h (s)':>6} {'n':>6}  " + "  ".join(f"{n:>24}" for n in results))
    for k, h in enumerate(horizons):
        row = [results[n][k] for n in results]
        cells = "  ".join(f"{s.median_abs_ft:7.0f} ({s.coverage:4.2f}) {s.crps_ft:7.0f}".rjust(24) for s in row)
        print(f"{h:6d} {row[0].n:6d}  {cells}")
    if args.device.startswith("cuda"):
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated(torch.device(args.device)) / 1e9:.1f} GB allocated, "
              f"{torch.cuda.max_memory_reserved(torch.device(args.device)) / 1e9:.1f} GB reserved")

    if args.out is not None:
        arrays: dict[str, np.ndarray] = {}
        for prefix, params in (("start", initial), ("fitted", fitted)):
            arrays.update({f"{prefix}_{k}": np.asarray(v) for k, v in asdict(params).items() if v is not None})
        for prefix, part in (("train", train), ("test", test)):
            arrays[f"{prefix}_trip_id"] = np.array([t.trip_id or "" for t in part])
            arrays[f"{prefix}_service_date"] = np.array([t.service_date or "" for t in part])
        arrays["layout_key"] = np.array(layout.key)
        arrays["command"] = np.array(shlex.join(sys.argv))
        arrays["code_version"] = np.array(version)
        arrays["data_range"] = np.array([start, end])
        arrays["cell_ft"] = np.array(layout.cell_ft)
        arrays["trim_terminals"] = np.array(args.trim_terminals)
        arrays["elements"] = np.array(args.elements)
        arrays["holds"] = np.array(holds)
        arrays["history"] = np.array(history)
        np.savez(args.out, allow_pickle=False, **arrays)
        print(f"saved the parameters and split to {args.out}")


if __name__ == "__main__":
    main()
