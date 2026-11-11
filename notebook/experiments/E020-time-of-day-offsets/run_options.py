"""E020 stage 2: GLM-estimated time-of-day offsets scored on the fixed validation sample.

Each option is a set of GLM components (`glm_offsets.Component`); the fitted
relative pace by group and time bin becomes `Offsets` (mode, damping `kappa`), and
forecasts and log-likelihood are computed on E019's 533 validation trips exactly as
for the reference (`e020_common.score_trips`). Differences from the reference are
bootstrapped over trips.

Usage (from the repo root):
    uv run python notebook/experiments/E020-time-of-day-offsets/run_options.py DEVICE OPTION_SET
"""

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs.model.evaluate import code_version
from e020_common import (  # pyrefly: ignore[missing-import]
    HEADER, HORIZONS, Prepared, TripTable, all_trips, load_parameters, load_records, paired_bootstrap, prepare,
    save_records, score_trips, table_row, trip_table, val_sample,
)
from glm_offsets import (  # pyrefly: ignore[missing-import]
    Component, Exposure, build_exposure, centre, fit_glm, group_eta, offsets_from, time_basis,
)
R = Path(__file__).parent / "runs"

# Hand-listed points of interest (lat, lon); `distance_check` prints the nearest group.
POIS: dict[str, tuple[float, float]] = {
    "Blake TC / downtown AA": (42.2793, -83.7426),
    "UM central campus": (42.2766, -83.7382),
    "UM hospital": (42.2838, -83.7290),
    "UM north campus": (42.2914, -83.7173),
    "Michigan Stadium": (42.2658, -83.7487),
    "Briarwood Mall": (42.2424, -83.7393),
    "Arborland": (42.2578, -83.6880),
    "St Joseph Mercy": (42.2577, -83.6562),
    "Ypsilanti Transit Center": (42.2414, -83.6129),
    "EMU": (42.2506, -83.6242),
    "WCC": (42.2625, -83.6630),
    "Pioneer HS": (42.2640, -83.7445),
    "Huron HS": (42.2820, -83.7054),
    "Carpenter Rd Meijer": (42.2470, -83.6830),
}


def poi_kernels(prepared: Prepared, length_m: float, label: bool = True) -> tuple[np.ndarray, list[str]]:
    """Gaussian kernels of each group centroid's distance to each POI `[G, P]`."""
    lat, lon = prepared.group_lat, prepared.group_lon
    km_lat, km_lon = 111.0, 111.0 * np.cos(np.radians(42.27))
    z, names = [], []
    for name, (la, lo) in POIS.items():
        d = np.hypot((lat - la) * km_lat * 1000, (lon - lo) * km_lon * 1000)
        if label:
            print(f"  {name:<24} nearest group {d.min():6.0f} m; groups within 1 km: {(d < 1000).sum()}")
        z.append(np.exp(-0.5 * (d / length_m) ** 2))
        names.append(name)
    return np.stack(z, 1), names


def rbf_grid(prepared: Prepared, spacing_km: float, length_m: float) -> np.ndarray:
    """Gaussian bumps of width `length_m` on a grid over the network, `[G, K]`, keeping covered centres."""
    lat, lon = prepared.group_lat, prepared.group_lon
    km_lat, km_lon = 111.0, 111.0 * np.cos(np.radians(42.27))
    ys = np.arange(lat.min(), lat.max() + spacing_km / km_lat, spacing_km / km_lat)
    xs = np.arange(lon.min(), lon.max() + spacing_km / km_lon, spacing_km / km_lon)
    bumps = []
    for la in ys:
        for lo in xs:
            d = np.hypot((lat - la) * km_lat * 1000, (lon - lo) * km_lon * 1000)
            z = np.exp(-0.5 * (d / length_m) ** 2)
            if z.max() > 0.3:
                bumps.append(z)
    return np.stack(bumps, 1)


def element_density(prepared: Prepared) -> np.ndarray:
    """Z-scored stops and lights per mile per group (a density proxy): `[G, 2]`."""
    G = prepared.rows.n_groups
    stops, lights = np.zeros(G), np.zeros(G)
    for s in prepared.shapes:
        lay = s.nl.layout
        seg_of_cell = lay.segment_of_cell()
        st, li = np.zeros(G), np.zeros(G)
        for e in lay.elements:
            g = s.nl.segment_group[seg_of_cell[e.cell]]
            (st if e.kind == "stop" else li)[g] += 1
        stops, lights = np.maximum(stops, st), np.maximum(lights, li)
    length_mi = np.maximum(prepared.rows.group_length_ft / 5280.0, 0.05)
    out = np.stack([stops / length_mi, lights / length_mi], 1)
    return (out - out.mean(0)) / np.maximum(out.std(0), 1e-9)


def dominant_routes(exp: Exposure) -> np.ndarray:
    """Each group's dominant route (by training feet), as an index."""
    return exp.route_ft.argmax(1)


@dataclass
class Option:
    name: str
    components: list[Component]
    mode: str = "tilt"
    kappa: float = 1.0
    extras: dict[str, str] = field(default_factory=dict)


def options(prepared: Prepared, exp: Exposure, which: str) -> list[Option]:
    G = prepared.rows.n_groups
    all_one = np.zeros(G, dtype=int)
    routes = dominant_routes(exp)
    each = np.arange(G)
    hourly2 = time_basis("hourly", 2)
    four2 = time_basis("fourier-2", 2)
    four3 = time_basis("fourier-3", 2)
    spline8 = time_basis("spline-8", 2)
    hourly3 = time_basis("hourly", 3)
    glob = Component("global", hourly2, all_one, None, lam=1.0, smooth=100.0)
    glob3 = Component("global_day3", hourly3, all_one, None, lam=1.0, smooth=100.0)

    def group_dev(lam: float, basis: np.ndarray = four2) -> Component:
        return Component("group", basis, each, None, lam=lam)

    def route_dev(lam: float, basis: np.ndarray = hourly2) -> Component:
        return Component("route", basis, routes, None, lam=lam, smooth=lam / 2)

    opts: dict[str, Option] = {
        "global_hourly": Option("global hourly×day", [glob]),
        "global_fourier3": Option("global fourier3×day", [Component("g", four3, all_one, None, lam=1.0)]),
        "global_hourly_day3": Option("global hourly×3day", [glob3]),
        "route_1e3": Option("glob + route×hour λ1e3", [glob, route_dev(1e3)]),
        "route_1e4": Option("glob + route×hour λ1e4", [glob, route_dev(1e4)]),
        "route_1e5": Option("glob + route×hour λ1e5", [glob, route_dev(1e5)]),
    }
    for lam in (1e2, 1e3, 1e4, 1e5):
        tag = f"{lam:.0e}".replace("+0", "").replace("+", "")
        opts[f"group_{tag}"] = Option(f"glob + group×fourier2 λ{tag}", [glob, group_dev(lam)])
        opts[f"route_group_{tag}"] = Option(f"glob+route(1e4)+group λ{tag}", [glob, route_dev(1e4), group_dev(lam)])
    opts["spline_global"] = Option("global spline8×day", [Component("g", spline8, all_one, None, lam=1.0)])
    opts["spline_route_group"] = Option(
        "route(spline)+group(spline) 1e4", [Component("r", spline8, routes, None, lam=1e4),
                                            Component("gr", spline8, each, None, lam=1e4)])
    z, _names = poi_kernels(prepared, 500.0, label=False)
    z_all = np.hstack([z, element_density(prepared)])
    rbf = rbf_grid(prepared, 1.5, 1000.0)
    for lam in (1e2, 1e3, 1e4):
        tag = f"{lam:.0e}".replace("+0", "").replace("+", "")
        opts[f"poi_{tag}"] = Option(f"glob + POI×fourier3 λ{tag}", [glob, Component("poi", four3, None, z_all, lam=lam)])
        opts[f"rbf_{tag}"] = Option(f"glob + RBF×fourier3 λ{tag}", [glob, Component("rbf", four3, None, rbf, lam=lam)])
    sets: dict[str, list[str]] = {
        "ladder": ["global_hourly", "global_fourier3", "global_hourly_day3", "spline_global", "route_1e3", "route_1e4",
                    "route_1e5", "group_1e2", "group_1e3", "group_1e4", "group_1e5",
                    "route_group_1e2", "route_group_1e3", "route_group_1e4", "poi_1e2", "poi_1e3", "poi_1e4",
                    "rbf_1e2", "rbf_1e3", "rbf_1e4", "spline_route_group"],
    }
    return [opts[n] for n in sets[which]] if which in sets else [opts[which]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("device")
    parser.add_argument("which", help="an option set (e.g. `ladder`) or one option name, or `poi_check`")
    parser.add_argument("--mode", default="tilt", help="tilt, queue, or half")
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--out", default="", help="suffix of the saved results name")
    parser.add_argument("--val-all", action="store_true", help="Score all validation trips, not the 533 sample")
    args = parser.parse_args()
    prepared = prepare()
    exp = build_exposure(prepared)
    if args.which == "poi_check":
        poi_kernels(prepared, 500.0)
        print("element densities", element_density(prepared)[:3])
        print("RBF centres:", rbf_grid(prepared, 1.5, 1000.0).shape)
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 20e9 / torch.cuda.get_device_properties(device).total_memory), device)
    print(f"code: {code_version()}", flush=True)
    print(f"train exposure: {exp.y_s.sum() / 3600:.0f} bus-hours, {exp.x_ft.sum() / 5280:.0f} miles", flush=True)
    which = options(prepared, exp, args.which)
    params = load_parameters(prepared, device)
    constrained = {k: v.detach().cpu().numpy() for k, v in params.constrained().items()}
    per_shape = [s.val for s in prepared.shapes] if args.val_all else val_sample(prepared)
    n_trips = len(all_trips(per_shape))
    label = "val_all" if args.val_all else "val533"
    reference, base_ll, base_nobs, ref_z = load_records(R / f"reference_{label}.npz")
    ref_table = trip_table(reference, n_trips)
    ref_ll = float(base_ll.sum() / base_nobs.sum())
    print(HEADER)
    print(table_row("E019 reference", ref_table, ref_ll), flush=True)
    ref_constant = TripTable(ref_z["constant_sum_crps"], ref_z["constant_sum_crps"], ref_z["constant_sum_err"],
                             np.full_like(ref_z["constant_count"], np.nan), ref_z["constant_count"])
    print(table_row("constant speed", ref_constant), flush=True)
    results: dict[str, np.ndarray] = {}
    for opt in which:
        opt_mode = args.mode
        kappa = args.kappa
        t0 = time.time()
        _, coefs = fit_glm(exp, opt.components, verbose=False)
        eta = centre(group_eta(opt.components, coefs, prepared.rows.n_groups), exp)
        offsets = offsets_from(eta, constrained["move_probs"], constrained["queue_entry"],
                               float(constrained["queue_exit"]), opt_mode, kappa, device)
        t1 = time.time()
        records, ll, nobs = score_trips(prepared, params, per_shape, offsets, device, chunk=16)
        table = trip_table(records, n_trips)
        mean_ll = float(ll.sum() / nobs.sum())
        name = f"{opt.name} [{opt_mode} κ{kappa:g}]"
        print(table_row(name, table, mean_ll), f"[fit {t1 - t0:.0f} s, score {time.time() - t1:.0f} s]", flush=True)
        pct = []
        for k, h in enumerate(HORIZONS):
            point, lo, hi = paired_bootstrap(table, ref_table, n_boot=1000)
            base = ref_table.sum_crps[:, k].sum() / ref_table.count[:, k].sum()
            pct.append(f"{h}s {100 * point[k] / base:+.1f}% ({100 * lo[k] / base:+.1f}, {100 * hi[k] / base:+.1f})")
        print(f"    Δ CRPS vs reference (bootstrap over trips): {'; '.join(pct)}", flush=True)
        dll = (ll - base_ll).sum() / base_nobs.sum()
        print(f"    Δ log-lik per obs: {dll:+.4f}; η range: {eta.min():+.2f} to {eta.max():+.2f}", flush=True)
        results[name] = table.sum_crps
        np.savez(R / f"glm_{args.which}{args.out}_{len(results):02d}.npz", name=name, sum_crps=table.sum_crps,
                 sum_abs=table.sum_abs, sum_err=table.sum_err, sum_inside=table.sum_inside, count=table.count, ll=ll,
                 nobs=nobs)
        save_records(R / f"records_{args.which}{args.out}_{len(results):02d}.npz", records, ll, nobs, {"name": np.array(name)})


if __name__ == "__main__":
    main()
