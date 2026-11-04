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
    NetworkParameters, ShapeData, fit_network_adam, fit_network_lbfgs, network_log_likelihood,
)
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
    parser.add_argument("--max-iter", type=int, default=100, help="L-BFGS iterations (default: 100)")
    parser.add_argument("--adam-iters", type=int, default=0, help="Minibatch Adam steps before L-BFGS (default: 0)")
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
    trajectories = reconstruct_from_db(session, resolver, start, end).trajectories
    by_shape: dict[str, list] = {k: [] for k in layouts}
    other = 0
    for t in trajectories:
        key = t.geometry.key
        if key in by_shape and tuple(s.stop_id for s in t.geometry.stops) == usual[key]:
            by_shape[key].append(trip_observations(t, layouts[key].layout, static))
        elif key in by_shape:
            other += 1
    if other:
        print(f"left out {other} trajectories of these shapes with another stop list")

    torch_device = torch.device(args.device)
    prepared: list[tuple[str, ForwardModel, list, list]] = []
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
        train = [trips[i] for i in order[n_test:]][: args.max_trips]
        lay = nl.layout
        print(f"  {key}: {lay.n_cells} cells, {lay.n_segments} segments ({len(set(nl.segment_group))} groups), "
              f"{len(lay.stops)} stops, {len(lay.lights)} lights; {len(train)} training trips "
              f"({n_scored(train)} observations), {len(test)} held out", flush=True)
        starts.append((nl, starting_params(lay, train, min_speed_mph=args.start_min_mph, queue=args.queue,
                                           soft_holds=args.soft_holds), float(len(train))))
        prepared.append((key, ForwardModel(lay, device=torch_device), train, test))
    if not prepared:
        sys.exit("no shapes with enough trips")

    params = NetworkParameters(rows, args.max_advance, queue=args.queue, soft_holds=args.soft_holds)
    params.set_from_layouts(starts)
    initial_state = {k: v.detach().clone() for k, v in params.state_dict().items()}
    params = params.to(torch_device)
    data = [ShapeData(key, model, params.view(layouts[key]), train, test) for key, model, train, test in prepared]
    timepoints = {d.key: sorted({int(j) for t in d.train for j in np.flatnonzero(t.sched_steps != NO_HOLD)})
                  for d in data}

    def per_shape_ll() -> dict[str, tuple[float, float]]:
        return {d.key: (network_log_likelihood([d], "train"), network_log_likelihood([d], "test")) for d in data}

    lls = {"start": (network_log_likelihood(data, "train"), network_log_likelihood(data, "test"))}
    shape_lls = {"start": per_shape_ll()}
    t0 = time.time()
    if args.adam_iters:
        fit_network_adam(params, data, n_iter=args.adam_iters, lr=args.lr, batch_size=args.batch_size,
                         seed=args.seed if args.fit_seed is None else args.fit_seed, shapes_per_batch=args.adam_shapes,
                         max_cost=args.max_cell_seconds)
        print(f"Adam: {args.adam_iters} minibatches of {args.batch_size} trips in {time.time() - t0:.0f} s; "
              f"mean log-lik {network_log_likelihood(data):.4f}", flush=True)
        if args.out is not None:
            # A long run can be stopped during L-BFGS; keep what Adam found.
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(params.state_dict(), args.out / "after_adam.pt")
    history = (fit_network_lbfgs(params, data, max_iter=args.max_iter, chunk=args.lbfgs_chunk,
                                 max_cost=args.max_cell_seconds) if args.max_iter else [])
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
            for part, trips in (("train", d.train), ("test", d.test)):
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


if __name__ == "__main__":
    main()
