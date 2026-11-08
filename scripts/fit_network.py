"""
Fits the bus position model to several routes at once, with parameters shared
through the street network (notebook plan P002): movement and queue entry per
network stretch, lights per light node, dwell and holds per (stop, route).

The network is built from a static version's shapes of `--routes`
(`model.network`). Each shape's trips are prepared and split exactly as
`fit_shape.py` does (same `--seed`, same data range: the same held-out trips),
so the two can be compared shape by shape. Fitting is minibatch Adam over all
the shapes' trips, then L-BFGS; the fit is scored per shape and overall by
held-out log-likelihood and position forecasts against a constant-speed
baseline. Needs the `model` extra and an OSM signals blob.

With `--val-dates`, training trips on those days are held apart for validation
and both optimisers stop on forecast error there (`--val-horizon`): Adam halves
its rate at a plateau and hands over to L-BFGS after `--lr-halvings` halvings;
L-BFGS stops at the next plateau; `--adam-iters` and `--max-iter` are budgets.

Progress goes to Weights & Biases (`--wandb-project`; `--no-wandb` to skip), and
the run's link is printed at the top of the log.

    uv run scripts/fit_network.py --routes 4,104 --trim-terminals --queue --soft-holds \\
        --adam-iters 300 --batch-size 16 --lbfgs-chunk 20 --device cuda:0 --out runs/net
"""
import argparse
import logging
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, LOCAL_TZ, db_path
from aaata_gtfs.model.chain import FTPS_PER_MPH, NO_HOLD
from aaata_gtfs.model.data import starting_params, trim_terminal_waits, trip_observations
from aaata_gtfs.model.evaluate import (
    code_version, constant_speed_scores, model_scores, parse_time, print_forecast_table, summarise,
)
from aaata_gtfs.model.fit import n_scored
from aaata_gtfs.model.forward import ForwardModel
from aaata_gtfs.model.layout import CELL_FT, MAX_ADVANCE
from aaata_gtfs.model.network import (
    MATCH_ANGLE_DEG, MATCH_FT, NODE_FT, NetworkSettings, build_network, network_layouts, static_shapes,
)
from aaata_gtfs.model.network_params import (
    NetworkParameters, ShapeData, Validator, fit_network_adam, fit_network_lbfgs, network_log_likelihood,
    split_validation_days,
)
from aaata_gtfs.model.simulate import HorizonScore, combine_scores
from aaata_gtfs.model.trip_cache import cache_key, cache_path, load_cached, save_cached
from aaata_gtfs.osm import latest_signals_blob, load_signals
from aaata_gtfs.queries import data_time_range
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs
from aaata_gtfs.trips import reconstruct_from_db


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help=f"Data directory (default: {DATA_PATH})")
    parser.add_argument("--start", type=parse_time, help="ISO-8601 (local if naive; default: the earliest data)")
    parser.add_argument("--end", type=parse_time, help="ISO-8601 (local if naive; default: the latest data)")
    parser.add_argument("--routes", default="4,104", help="Comma-separated route ids, or \"all\" (default: 4,104, Washtenaw)")
    parser.add_argument("--static-version", help="Static GTFS version id (default: the latest fetched)")
    parser.add_argument("--min-trips", type=int, default=8,
                        help="Leave out shapes with fewer trajectories than this (default: 8)")
    # The network.
    parser.add_argument("--node-ft", type=float, default=NODE_FT, help=f"Node spacing, ft (default: {NODE_FT:g})")
    parser.add_argument("--match-ft", type=float, default=MATCH_FT, help=f"Shape matching distance, ft (default: {MATCH_FT:g})")
    parser.add_argument("--match-angle-deg", type=float, default=MATCH_ANGLE_DEG,
                        help=f"Shape matching angle (default: {MATCH_ANGLE_DEG:g})")
    parser.add_argument("--group-ft", type=float,
                        help="Cut parameter groups (stretches between stops, lights and junctions) longer than this "
                             "into equal pieces (default: no limit, like a shape's segments)")
    # Data and split, as fit_shape.py.
    parser.add_argument("--holdout", type=float, default=0.25, help="Share of each shape's trips held out (default: 0.25)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the train / held-out split (default: 0)")
    parser.add_argument("--fit-seed", type=int, help="Seed for the Adam minibatches (default: --seed)")
    parser.add_argument("--max-trips", type=int, help="Use at most this many training trips per shape (default: all)")
    parser.add_argument("--cell-ft", type=float, default=CELL_FT, help=f"Cell length, ft (default: {CELL_FT:g})")
    parser.add_argument("--max-advance", type=int, default=MAX_ADVANCE,
                        help=f"Most cells advanced per second (default: {MAX_ADVANCE})")
    parser.add_argument("--trim-terminals", action="store_true",
                        help="Drop stationary pings before departure and after coming to rest")
    # The model.
    parser.add_argument("--queue", action="store_true", help="Add the queued state (stopped in traffic)")
    parser.add_argument("--soft-holds", action="store_true",
                        help="Learn the probability that an early bus holds at a timepoint (else it always does)")
    parser.add_argument("--start-min-mph", type=float, default=0.0,
                        help="Start segment speeds from ping intervals at least this fast (default: 0, all)")
    # Fitting.
    parser.add_argument("--max-iter", type=int, default=100, help="L-BFGS iterations, at most (default: 100)")
    parser.add_argument("--adam-iters", type=int, default=0, help="Minibatch Adam steps before L-BFGS, at most (default: 0)")
    parser.add_argument("--init", type=Path, help="Start from these saved parameters (best.pt, after_adam.pt)")
    # Validation.
    parser.add_argument("--val-dates", type=lambda v: set(v.split(",")), default=set(),
                        help="Comma-separated service dates (YYYYMMDD) held apart for validation (default: none, "
                             "the optimisers run their full budgets)")
    parser.add_argument("--val-trips", type=int, default=500, help="Validation trips scored at each check (default: 500)")
    parser.add_argument("--val-every", type=int, default=100, help="Adam steps between checks (default: 100)")
    parser.add_argument("--val-horizon", type=int, default=600,
                        help="Forecast horizon whose CRPS decides when to stop, s (default: 600)")
    parser.add_argument("--patience", type=int, default=3, help="Checks without improvement that make a plateau (default: 3)")
    parser.add_argument("--min-improvement", type=float, default=0.002,
                        help="Smallest relative fall in CRPS that counts as improvement (default: 0.002)")
    parser.add_argument("--lr-halvings", type=int, default=2,
                        help="Adam learning-rate halvings before handing over to L-BFGS (default: 2)")
    parser.add_argument("--no-trip-cache", action="store_true",
                        help="Rebuild the trips instead of using <data>/cache/trips (and don't store them)")
    parser.add_argument("--wandb-project", default="aaata-gtfs", help="Weights & Biases project (default: aaata-gtfs)")
    parser.add_argument("--wandb-name", help="Weights & Biases run name (default: the --out folder's path)")
    parser.add_argument("--no-wandb", action="store_true", help="Don't log to Weights & Biases")
    parser.add_argument("--batch-size", type=int, default=16, help="Trips per Adam minibatch (default: 16)")
    parser.add_argument("--adam-shapes", type=int,
                        help="Draw each Adam minibatch from this many shapes (in proportion to their observations), "
                             "--batch-size / this many trips each: faster with many shapes (default: trips at random)")
    parser.add_argument("--lr", type=float, default=0.05, help="Adam learning rate (default: 0.05)")
    parser.add_argument("--lbfgs-chunk", type=int,
                        help="Trips per forward / backward pass in L-BFGS (~0.6 GB per trip; default: each shape at once)")
    parser.add_argument("--max-cell-seconds", type=float,
                        help="At most this many cells × seconds (summed over a batch's trips) per forward / backward "
                             "pass, in Adam and L-BFGS: bounds GPU memory on long routes (~117 bytes each; "
                             "1e8 ≈ 12 GB; default: no limit)")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cuda:0 (default: cpu)")
    parser.add_argument("--threads", type=int, help="torch CPU threads")
    parser.add_argument("--max-gpu-gb", type=float, help="Cap this process's GPU memory, GB (default: no cap)")
    # Scoring.
    parser.add_argument("--max-horizon", type=int, default=900, help="Longest forecast horizon, s (default: 900)")
    parser.add_argument("--horizon-step", type=int, default=60, help="Between forecast horizons, s (default: 60)")
    parser.add_argument("--chunk", type=int, default=2, help="Held-out trips forecast at once (default: 2)")
    parser.add_argument("--out", type=Path, help="Folder for the fitted parameters, network and split")
    args = parser.parse_args()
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
    print(f"command: {shlex.join(sys.argv)}", flush=True)
    print(f"code: {version}; data: {datetime.fromtimestamp(start, LOCAL_TZ).isoformat()} to "
          f"{datetime.fromtimestamp(end, LOCAL_TZ).isoformat()}", flush=True)
    run = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.wandb_name or (str(args.out) if args.out else None),
                         config={**{k: v if not isinstance(v, (set, Path)) else str(sorted(v) if isinstance(v, set) else v)
                                    for k, v in vars(args).items()}, "code": version, "command": shlex.join(sys.argv)})
        run.define_metric("opt_step")
        run.define_metric("*", step_metric="opt_step")
        print(f"wandb run: {run.url}", flush=True)

    def log_metrics(metrics: dict[str, float]) -> None:
        if run is not None:
            run.log(metrics)

    # The network and each shape's layout on it.
    static = StaticGtfs(session)
    static_version = args.static_version or static.latest_version()
    if static_version is None:
        sys.exit("no static GTFS loaded")
    resolver = GeometryResolver(session, static, args.data_path)
    shapes = static_shapes(static, resolver, static_version, None if args.routes == "all" else args.routes.split(","))
    settings = NetworkSettings(args.node_ft, args.match_ft, args.match_angle_deg)
    net = build_network(shapes, load_signals(blob), settings)
    rows, layouts = network_layouts(net, max_group_ft=args.group_ft, cell_ft=args.cell_ft, max_advance=args.max_advance)
    print(f"network (static {static_version}, routes {args.routes}): {len(net.nodes):,} nodes, "
          f"{len(net.edges):,} edges; {rows.n_groups} parameter groups (median {np.median(rows.group_length_ft):.0f} ft), "
          f"{len(rows.lights)} lights, {len(rows.stops)} (stop, route) rows", flush=True)

    # Each shape's trips: those on its static geometry with its usual stop list (as fit_shape.py's group).
    usual = {s.key: tuple(st.stop_id for st in s.geometry.stops) for s in shapes}
    # The slow part, and the same for the same database, settings and code.
    cache_file = cache_path(args.data_path, cache_key(path, {
        "start": start, "end": end, "static_version": static_version, "routes": args.routes, "signals": blob.name,
        "node_ft": args.node_ft, "match_ft": args.match_ft, "match_angle_deg": args.match_angle_deg,
        "group_ft": args.group_ft, "cell_ft": args.cell_ft, "max_advance": args.max_advance,
    }))
    prepared_trips = None if args.no_trip_cache else load_cached(cache_file)
    if prepared_trips is not None:
        print(f"trips: loaded from {cache_file}", flush=True)
    else:
        prepared_at = time.time()
        trajectories = reconstruct_from_db(session, resolver, start, end).trajectories
        by_shape_built: dict[str, list] = {k: [] for k in layouts}
        other_built = 0
        for t in trajectories:
            key = t.geometry.key
            if key in by_shape_built and tuple(s.stop_id for s in t.geometry.stops) == usual[key]:
                by_shape_built[key].append(trip_observations(t, layouts[key].layout, static))
            elif key in by_shape_built:
                other_built += 1
        prepared_trips = (by_shape_built, other_built)
        print(f"trips: built in {time.time() - prepared_at:.0f} s", flush=True)
        if not args.no_trip_cache:
            save_cached(cache_file, prepared_trips)
            print(f"trips: cached in {cache_file}", flush=True)
    by_shape, other = prepared_trips
    if other:
        print(f"left out {other} trajectories of these shapes with another stop list")

    torch_device = torch.device(args.device)
    prepared: list[tuple[str, ForwardModel, list, list, list]] = []
    starts = []
    for key, trips in by_shape.items():
        nl = layouts[key]
        if args.trim_terminals:
            trips = trim_terminal_waits(trips, end_ft=nl.layout.n_cells * nl.layout.cell_ft)
        if len(trips) < args.min_trips:
            print(f"  {key}: {len(trips)} trips, left out")
            continue
        order = np.random.default_rng(args.seed).permutation(len(trips))
        n_test = round(args.holdout * len(trips))
        test = [trips[i] for i in order[:n_test]]
        train, val = split_validation_days([trips[i] for i in order[n_test:]], args.val_dates)
        train = train[: args.max_trips]
        if not train:
            print(f"  {key}: no training trips outside the validation days, left out")
            continue
        lay = nl.layout
        print(f"  {key}: {lay.n_cells} cells, {lay.n_segments} segments ({len(set(nl.segment_group))} groups), "
              f"{len(lay.stops)} stops, {len(lay.lights)} lights; {len(train)} training trips "
              f"({n_scored(train)} observations), {len(val)} validation, {len(test)} held out", flush=True)
        starts.append((nl, starting_params(lay, train, min_speed_mph=args.start_min_mph, queue=args.queue,
                                           soft_holds=args.soft_holds), float(len(train))))
        prepared.append((key, ForwardModel(lay, device=torch_device), train, test, val))
    if not prepared:
        sys.exit("no shapes with enough trips")

    params = NetworkParameters(rows, args.max_advance, queue=args.queue, soft_holds=args.soft_holds)
    params.set_from_layouts(starts)
    initial_state = {k: v.detach().clone() for k, v in params.state_dict().items()}
    params = params.to(torch_device)
    if args.init is not None:
        params.load_state_dict(torch.load(args.init, map_location=torch_device))
    data = [ShapeData(key, model, params.view(layouts[key]), train, test, val) for key, model, train, test, val in prepared]
    validate = None
    if args.val_dates:
        validate = Validator(data, [60, 300, 900], args.val_horizon, args.val_trips, args.chunk, args.max_cell_seconds,
                             args.seed, log_metrics)
        print(f"validation: {sum(len(d.val) for d in data)} trips on {','.join(sorted(args.val_dates))}; "
              f"{validate.n_trips} scored at each check, stopping on CRPS at {args.val_horizon} s", flush=True)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "best.pt" if args.out is not None and validate is not None else None
    timepoints = {d.key: sorted({int(j) for t in d.train for j in np.flatnonzero(t.sched_steps != NO_HOLD)})
                  for d in data}

    def per_shape_ll() -> dict[str, tuple[float, float]]:
        return {d.key: (network_log_likelihood([d], "train"), network_log_likelihood([d], "test")) for d in data}

    lls = {"start": (network_log_likelihood(data, "train"), network_log_likelihood(data, "test"))}
    shape_lls = {"start": per_shape_ll()}
    t0 = time.time()
    adam_steps = 0
    if args.adam_iters:
        adam_steps = len(fit_network_adam(
            params, data, n_iter=args.adam_iters, lr=args.lr, batch_size=args.batch_size,
            seed=args.seed if args.fit_seed is None else args.fit_seed, shapes_per_batch=args.adam_shapes,
            max_cost=args.max_cell_seconds, validate=validate, validate_every=args.val_every, patience=args.patience,
            min_improvement=args.min_improvement, lr_halvings=args.lr_halvings, checkpoint=checkpoint,
            log_metrics=log_metrics))
        print(f"Adam: {adam_steps} minibatches of {args.batch_size} trips in {time.time() - t0:.0f} s; "
              f"mean log-lik {network_log_likelihood(data):.4f}", flush=True)
        if args.out is not None:
            # A long run can be stopped during L-BFGS; keep what Adam found.
            torch.save(params.state_dict(), args.out / "after_adam.pt")
    history = (fit_network_lbfgs(params, data, max_iter=args.max_iter, chunk=args.lbfgs_chunk,
                                 max_cost=args.max_cell_seconds, validate=validate, patience=args.patience,
                                 min_improvement=args.min_improvement, checkpoint=checkpoint, log_metrics=log_metrics,
                                 step_offset=adam_steps) if args.max_iter else [])
    print(f"fit: {len(history)} L-BFGS evaluations, {time.time() - t0:.0f} s in all")
    lls["fitted"] = (network_log_likelihood(data, "train"), network_log_likelihood(data, "test"))
    shape_lls["fitted"] = per_shape_ll()

    print("\nmean log-likelihood per observation   train   held-out")
    for name, (a, b) in lls.items():
        print(f"  all shapes, {name:<22}{a:8.3f} {b:9.3f}")
    for d in data:
        for name in ("start", "fitted"):
            a, b = shape_lls[name][d.key]
            print(f"  {d.key.rsplit(':', 1)[-1]}, {name:<22}{a:8.3f} {b:9.3f}")

    c = {k: v.detach().cpu().numpy() for k, v in params.constrained().items()}
    print(f"\nshared: noise σ {float(c['sigma_ft']):.1f} ft, outliers {float(c['outlier']):.2%}"
          + (f", mean queue {1 / float(c['queue_exit']):.0f} s" if args.queue else ""))

    # Per shape: the parameters it sees, and forecasts on its held-out trips.
    horizons = np.arange(0, args.max_horizon + 1, args.horizon_step)
    start_params = NetworkParameters(rows, args.max_advance, queue=args.queue, soft_holds=args.soft_holds)
    start_params.load_state_dict(initial_state)
    start_params = start_params.to(torch_device)
    fitted_scores: list[list[HorizonScore]] = []
    baseline_scores: list[list[HorizonScore]] = []
    for d in data:
        name = d.key.rsplit(":", 1)[-1]
        summarise(f"\n{name} fitted", d.view.to_params(), d.model, timepoints[d.key])
        lay = d.model.layout
        end_ft = float(lay.cell_centers_ft()[-1])
        speed = float(np.median([(t.dist_ft[-1] - t.dist_ft[0]) / t.steps[-1] for t in d.train if t.steps[-1] > 0]))
        t0 = time.time()
        results = {"fitted": model_scores(d.model, d.view, d.test, horizons, args.chunk),
                   "start": model_scores(d.model, start_params.view(layouts[d.key]), d.test, horizons, args.chunk),
                   "constant speed": constant_speed_scores(d.test, speed, horizons, end_ft)}
        print(f"{name}: held-out forecasts ({time.time() - t0:.0f} s); constant-speed baseline "
              f"{speed / FTPS_PER_MPH:.1f} mph", flush=True)
        print_forecast_table(results)
        fitted_scores.append(results["fitted"])
        baseline_scores.append(results["constant speed"])
    print("\nheld-out forecasts, all shapes (weighted by forecasts)")
    overall = {"fitted": combine_scores(fitted_scores), "constant speed": combine_scores(baseline_scores)}
    print_forecast_table(overall)
    if run is not None:
        run.summary.update({"test/log_lik": lls["fitted"][1], "train/log_lik": lls["fitted"][0]})
        for name, scores in overall.items():
            tag = name.replace(" ", "_")
            run.summary.update({f"test/{tag}/crps_{f.horizon_s}s": f.crps_ft for f in scores}
                               | {f"test/{tag}/coverage_{f.horizon_s}s": f.coverage for f in scores})
    if args.device.startswith("cuda"):
        dev = torch.device(args.device)
        print(f"\npeak GPU memory: {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB allocated, "
              f"{torch.cuda.max_memory_reserved(dev) / 1e9:.1f} GB reserved")

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {f"fitted_{k}": np.asarray(v) for k, v in c.items()}
        arrays.update({f"start_{k}": v.detach().cpu().numpy() for k, v in start_params.constrained().items()})
        arrays["group_length_ft"] = rows.group_length_ft
        arrays["light_nodes"] = np.array(rows.lights, dtype=int)
        arrays["stop_nodes"] = np.array([n for n, _ in rows.stops], dtype=int)
        arrays["stop_routes"] = np.array([r for _, r in rows.stops])
        for d in data:
            name = d.key.rsplit(":", 1)[-1]
            nl = layouts[d.key]
            arrays[f"{name}_segment_group"] = nl.segment_group
            arrays[f"{name}_light_row"] = nl.light_row
            arrays[f"{name}_stop_row"] = nl.stop_row
            arrays[f"{name}_boundaries"] = np.array(nl.layout.boundaries, dtype=int)
            for part, trips in (("train", d.train), ("val", d.val), ("test", d.test)):
                arrays[f"{name}_{part}_trip_id"] = np.array([t.trip_id or "" for t in trips])
                arrays[f"{name}_{part}_service_date"] = np.array([t.service_date or "" for t in trips])
        arrays["shape_keys"] = np.array([d.key for d in data])
        arrays["command"] = np.array(shlex.join(sys.argv))
        arrays["code_version"] = np.array(version)
        arrays["data_range"] = np.array([start, end])
        arrays["network_settings"] = np.array([settings.node_ft, settings.match_ft, settings.match_angle_deg])
        arrays["group_ft"] = np.array(args.group_ft if args.group_ft is not None else np.nan)
        arrays["static_version"] = np.array(static_version)
        arrays["history"] = np.array(history)
        np.savez(args.out / "network_fit.npz", allow_pickle=False, **arrays)
        print(f"saved the parameters, network rows and split to {args.out / 'network_fit.npz'}")
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
