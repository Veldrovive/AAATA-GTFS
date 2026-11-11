"""E022: E019 and E020's time-of-day offsets, forecasting days after all of their data.

E019 was fitted, and E020's offsets estimated, on data to 2026-11-08 06:20. This scores
them on every trip of the 79 shapes from 2026-11-08 06:20 to 2026-11-10 18:20 (Sunday to
Tuesday, pulled 2026-11-10), prepared exactly as E019's (usual stop lists, terminal
trimming), with no split: none of these trips was seen by either. Models: E019 (zero
offsets), E019 + the global time-of-day curve (`global_fourier3`), E019 + E020's
recommended offsets (`route_group_1e4`), both in mode `half`, κ 1, and constant speed
(each shape's median training speed). Paired bootstrap over trips, overall and per day.

    uv run python notebook/experiments/E022-forward-in-time/forward.py cuda:0
"""

import argparse
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E020-time-of-day-offsets"))

from aaata_gtfs import db  # noqa: E402
from aaata_gtfs.config import db_path  # noqa: E402
from aaata_gtfs.model.data import trim_terminal_waits, trip_observations  # noqa: E402
from aaata_gtfs.model.evaluate import code_version, parse_time  # noqa: E402
from aaata_gtfs.model.network import static_shapes  # noqa: E402
from aaata_gtfs.model.trip_cache import cache_key, cache_path, load_cached, save_cached  # noqa: E402
from aaata_gtfs.shapes import GeometryResolver  # noqa: E402
from aaata_gtfs.static_gtfs import StaticGtfs  # noqa: E402
from aaata_gtfs.trips import reconstruct_from_db  # noqa: E402
from e020_common import (  # noqa: E402  # pyrefly: ignore[missing-import]
    HEADER, HORIZONS, Prepared, TripTable, all_trips, constant_speed_records, load_parameters, paired_bootstrap,
    prepare, save_records, score_trips, table_row, trip_table,
)
from glm_offsets import build_exposure, centre, fit_glm, group_eta, offsets_from  # noqa: E402  # pyrefly: ignore[missing-import]
from run_options import options  # noqa: E402  # pyrefly: ignore[missing-import]
from tv_forward import Offsets  # noqa: E402  # pyrefly: ignore[missing-import]

R = HERE / "runs"
NEW_DATA = Path("/scratch4/home/adempst/projects/AAATA-GTFS/data")  # pulled 2026-11-10, to 18:16
START, END = parse_time("2026-11-08T06:20"), parse_time("2026-11-10T18:20")
MODE, KAPPA = "half", 1.0


def new_trips(prepared: Prepared) -> list[list]:
    """Per prepared shape, its trips in the new period (as E019's preparation, no split)."""
    path = db_path(NEW_DATA)
    session = db.connect(path, read_only=True)
    static = StaticGtfs(session)
    version = static.latest_version()
    assert version == "18b3288bc4f1", version  # E019's static version: same network and layouts
    resolver = GeometryResolver(session, static, NEW_DATA)
    usual = {s.key: tuple(st.stop_id for st in s.geometry.stops) for s in static_shapes(static, resolver, version, None)}
    file = cache_path(NEW_DATA, cache_key(path, {"e022": "forward", "start": START, "end": END, "static_version": version}))
    by_shape = load_cached(file)
    if by_shape is None:
        layouts = {s.key: s.nl for s in prepared.shapes}
        by_shape = {k: [] for k in layouts}
        for t in reconstruct_from_db(session, resolver, START, END).trajectories:
            k = t.geometry.key
            if k in layouts and tuple(s.stop_id for s in t.geometry.stops) == usual[k]:
                by_shape[k].append(trip_observations(t, layouts[k].layout, static))
        save_cached(file, by_shape)
    return [trim_terminal_waits(by_shape[s.key], end_ft=s.nl.layout.n_cells * s.nl.layout.cell_ft)
            for s in prepared.shapes]


def subset(t: TripTable, rows: np.ndarray) -> TripTable:
    return TripTable(*(getattr(t, f.name)[rows] for f in fields(TripTable)))


def report(label: str, a: TripTable, b: TripTable) -> None:
    point, lo, hi = paired_bootstrap(a, b)
    base = b.sum_crps.sum(0) / b.count.sum(0)
    cells = "; ".join(f"{h}s {100 * point[k] / base[k]:+.1f}% ({100 * lo[k] / base[k]:+.1f}, {100 * hi[k] / base[k]:+.1f})"
                      for k, h in enumerate(HORIZONS))
    print(f"  {label}: {cells}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("device")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 20e9 / torch.cuda.get_device_properties(device).total_memory), device)
    print(f"code: {code_version()}", flush=True)
    prepared = prepare()
    per_shape = new_trips(prepared)
    trips = all_trips(per_shape)
    dates = np.array([t.service_date for t in trips])
    print(f"new period: {len(trips)} trips on {sorted(set(dates))} "
          f"({', '.join(f'{d}: {int((dates == d).sum())}' for d in sorted(set(dates)))})", flush=True)
    exp = build_exposure(prepared)
    params = load_parameters(prepared, device)
    c = {k: v.detach().cpu().numpy() for k, v in params.constrained().items()}
    models: dict[str, Offsets] = {"E019": Offsets.zeros(prepared.rows.n_groups, device)}
    for name in ("global_fourier3", "route_group_1e4"):
        opt = options(prepared, exp, name)[0]
        _, coefs = fit_glm(exp, opt.components)
        eta = centre(group_eta(opt.components, coefs, prepared.rows.n_groups), exp)
        models[name] = offsets_from(eta, c["move_probs"], c["queue_entry"], float(c["queue_exit"]), MODE, KAPPA, device)
    print(HEADER)
    tables: dict[str, TripTable] = {"constant speed": constant_speed_records(prepared, per_shape)}
    print(table_row("constant speed", tables["constant speed"]), flush=True)
    for name, off in models.items():
        t0 = time.time()
        records, ll, nobs = score_trips(prepared, params, per_shape, off, device, chunk=16)
        tables[name] = trip_table(records, len(trips))
        print(table_row(name, tables[name], float(ll.sum() / nobs.sum())), f"[{time.time() - t0:.0f} s]", flush=True)
        save_records(R / f"records_{name}.npz", records, ll, nobs, {"name": np.array(name), "service_date": dates})
    print("\nCRPS change, % (95% bootstrap interval over trips)")
    for d in [None, *sorted(set(dates))]:
        rows = np.ones(len(trips), bool) if d is None else dates == d
        print(f"{'all days' if d is None else d} ({int(rows.sum())} trips)")
        for name in ("constant speed", "E019", "global_fourier3", "route_group_1e4"):
            if d is not None:
                print("  " + table_row(name, subset(tables[name], rows)), flush=True)
        report("global curve vs E019", subset(tables["global_fourier3"], rows), subset(tables["E019"], rows))
        report("recommended vs E019", subset(tables["route_group_1e4"], rows), subset(tables["E019"], rows))
        report("recommended vs global curve", subset(tables["route_group_1e4"], rows), subset(tables["global_fourier3"], rows))


if __name__ == "__main__":
    main()
