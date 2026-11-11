"""E021 shared code: rebuilds E019's network, trips and split, and scores models per forecast.

The preparation mirrors `scripts/fit_network.py` exactly (same `--routes all`, same
data range, recipe and seeds, the same cached trips), so the groups, rows and split
are those `best.pt` was fitted with. Scoring keeps every forecast's errors, per
trip, so differences between models can be bootstrapped over trips.
"""
import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs import db
from aaata_gtfs.config import db_path
from aaata_gtfs.model.data import TripObservations, make_batch, trim_terminal_waits
from aaata_gtfs.model.evaluate import origins, parse_time
from aaata_gtfs.model.fit import n_scored
from aaata_gtfs.model.forward import ForwardModel, ParameterSource
from aaata_gtfs.model.layout import CELL_FT, MAX_ADVANCE
from aaata_gtfs.model.network import (
    MATCH_ANGLE_DEG, MATCH_FT, NODE_FT, NetworkLayout, NetworkRows, NetworkSettings, build_network, network_layouts,
    static_shapes,
)
from aaata_gtfs.model.network_params import NetworkParameters, ShapeData, cost_batches, split_validation_days, trip_sample
from aaata_gtfs.model.simulate import forecast_errors, ping_targets
from aaata_gtfs.model.trip_cache import cache_key, cache_path, load_cached
from aaata_gtfs.osm import latest_signals_blob, load_signals
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs

BEST_PT = Path("/scratch4/home/adempst/projects/AAATA-GTFS/.claude/worktrees/bridge-cse_01GiPBNFWcVWPV34ChjGzLtv/"
               "notebook/experiments/E019-all-routes-early-stopping/runs/net/best.pt")
# E019's database: a byte-identical copy, kept when newer data was pulled on 2026-11-10.
DATA_PATH = Path("/scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108")
START, END = "2026-10-25T19:00", "2026-11-08T06:20"
VAL_DATES = {"20261104", "20261107"}
HORIZONS = np.array([60, 300, 600, 900])


def add_setup_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--init", type=Path, default=BEST_PT, help="NetworkParameters state_dict (default: E019's best.pt)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-gpu-gb", type=float)


@dataclass
class Setup:
    rows: NetworkRows
    layouts: dict[str, NetworkLayout]
    data: list[ShapeData]
    params: NetworkParameters
    device: torch.device
    n_train_trips: int = field(default=0)


def load_setup(data_path: Path, init: Path, device: str, max_gpu_gb: float | None = None, max_advance: int = MAX_ADVANCE,
               quiet: bool = False) -> Setup:
    """The network, E019's trips and split, and `NetworkParameters` loaded from `init`."""
    torch_device = torch.device(device)
    if max_gpu_gb is not None:
        total = torch.cuda.get_device_properties(torch_device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, max_gpu_gb * 1e9 / total), torch_device)
    path = db_path(data_path)
    blob = latest_signals_blob(data_path)
    assert blob is not None
    session = db.connect(path, read_only=True)
    start, end = parse_time(START), parse_time(END)
    static = StaticGtfs(session)
    static_version = static.latest_version()
    assert static_version is not None
    resolver = GeometryResolver(session, static, data_path)
    shapes = static_shapes(static, resolver, static_version, None)
    settings = NetworkSettings(NODE_FT, MATCH_FT, MATCH_ANGLE_DEG)
    net = build_network(shapes, load_signals(blob), settings)
    rows, layouts = network_layouts(net, max_group_ft=None, cell_ft=CELL_FT, max_advance=MAX_ADVANCE)
    cache_file = cache_path(data_path, cache_key(path, {
        "start": start, "end": end, "static_version": static_version, "routes": "all", "signals": blob.name,
        "node_ft": settings.node_ft, "match_ft": settings.match_ft, "match_angle_deg": settings.match_angle_deg,
        "group_ft": None, "cell_ft": CELL_FT, "max_advance": MAX_ADVANCE,
    }))
    cached = load_cached(cache_file)
    if cached is None:
        raise SystemExit(f"no trip cache at {cache_file}; E019's should exist")
    by_shape: dict[str, list[TripObservations]] = cached[0]
    if max_advance != MAX_ADVANCE:
        rows, layouts = network_layouts(net, max_group_ft=None, cell_ft=CELL_FT, max_advance=max_advance)
    data: list[ShapeData] = []
    for key, trips in by_shape.items():
        nl = layouts[key]
        trips = trim_terminal_waits(trips, end_ft=nl.layout.n_cells * nl.layout.cell_ft)
        if len(trips) < 8:
            continue
        order = np.random.default_rng(0).permutation(len(trips))
        n_test = round(0.25 * len(trips))
        test = [trips[i] for i in order[:n_test]]
        train, val = split_validation_days([trips[i] for i in order[n_test:]], VAL_DATES)
        if not train:
            continue
        data.append(ShapeData(key, ForwardModel(nl.layout, device=torch_device), None, train, test, val))  # pyrefly: ignore[bad-argument-type]
    params = NetworkParameters(rows, max_advance, queue=True, soft_holds=True).to(torch_device)
    state = torch.load(init, map_location=torch_device)
    if max_advance != MAX_ADVANCE:
        # Warm start with a larger `max_advance`: the new advances start negligible.
        have = state["move_logits"].shape[1]
        extra = torch.full((state["move_logits"].shape[0], max_advance + 1 - have), -6.0,
                           dtype=state["move_logits"].dtype, device=state["move_logits"].device)
        state["move_logits"] = torch.cat([state["move_logits"], extra], 1)
    params.load_state_dict(state)
    for d in data:
        d.view = params.view(layouts[d.key])
    if not quiet:
        print(f"loaded {len(data)} shapes, {sum(len(d.train) for d in data)} training, "
              f"{sum(len(d.val) for d in data)} validation, {sum(len(d.test) for d in data)} test trips; "
              f"{sum(n_scored(d.train) for d in data)} training observations", flush=True)
    return Setup(rows, layouts, data, params, torch_device, sum(len(d.train) for d in data))


# ---------------------------------------------------------------- scoring

@dataclass
class TripScores:
    """Per trip and per forecast, for bootstrapping (all `shape_of_trip` long or `[rows, horizons]`)."""

    shape_of_trip: np.ndarray  # [T] index into the shape list
    log_lik: np.ndarray  # [T] log-likelihood per trip (sum)
    n_obs: np.ndarray  # [T] observations scored
    trip_of_row: np.ndarray  # [R] index of the trip
    crps: np.ndarray  # [R, H], NaN where not scored
    median_error: np.ndarray  # [R, H] forecast median − observed
    inside: np.ndarray  # [R, H] bool: truth in the 80% interval
    pred_var: np.ndarray  # [R, H] the forecast's variance over positions (ft²)
    error_sq: np.ndarray  # [R, H] (forecast mean − truth)²

    def table(self, horizons: np.ndarray = HORIZONS) -> dict[str, np.ndarray]:
        """Per horizon: CRPS, median absolute error, bias, 80% coverage, variance ratio, and n."""
        m = np.isfinite(self.crps)
        out = {"n": m.sum(0), "crps": np.nanmean(self.crps, 0), "median_abs": np.nanmean(np.abs(self.median_error), 0),
               "bias": np.nanmean(self.median_error, 0),
               "coverage": np.array([self.inside[m[:, k], k].mean() if m[:, k].any() else np.nan for k in range(len(horizons))]),
               "var_ratio": np.nanmean(np.where(m, self.error_sq, np.nan), 0) / np.nanmean(np.where(m, self.pred_var, np.nan), 0)}
        return out

    def log_lik_mean(self) -> float:
        return float(self.log_lik.sum() / self.n_obs.sum())


@torch.no_grad()
def score_trips(model: ForwardModel, view: ParameterSource, trips: list[TripObservations], horizons: np.ndarray,
                max_cost: float, chunk: int = 2, sigma_ft: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-trip log-likelihood and observation counts, and for every forecast
    (`[R, H]`): trip index, CRPS, median error, inside-interval, the forecast's
    variance over positions (plus `sigma_ft`²) and the squared error of its mean."""
    centres = model.layout.cell_centers_ft()
    t_ll = np.zeros(len(trips))
    t_n = np.array([len(t.steps) - 1 for t in trips], dtype=float)
    index = 0
    for b in cost_batches(trips, model.layout.n_cells, max_cost, chunk):
        ll = model.log_likelihood(view, make_batch(b)).cpu().numpy()
        t_ll[index:index + len(b)] = ll
        index += len(b)
    rows_trip, crps, med, inside, var, err2 = [], [], [], [], [], []
    for i in range(0, len(trips), chunk):
        part = trips[i:i + chunk]
        lags, _, scored = ping_targets(part, *origins(part), horizons, centres[-1])
        needed = np.unique(lags[scored])
        if not len(needed):
            continue
        fc = model.forecast(view, make_batch(part), needed.tolist())
        lags, truth, scored = ping_targets(part, fc.trip, fc.origin_step, horizons, centres[-1])
        at = np.searchsorted(fc.horizons, np.where(scored, lags, fc.horizons[0]))
        probs = fc.probs[np.arange(len(fc.trip))[:, None], at]  # [R, H, n_cells]
        e = forecast_errors(probs, centres, truth, scored)
        total = probs.sum(-1, keepdims=True).clip(1e-12)
        p = probs / total
        mean = (p * centres[None, None]).sum(-1)
        v = (p * (centres[None, None] - mean[..., None]) ** 2).sum(-1) + sigma_ft ** 2
        rows_trip.append(i + fc.trip)
        crps.append(e.crps_ft)
        med.append(e.median_error_ft)
        inside.append(e.inside)
        var.append(np.where(scored, v, np.nan))
        err2.append(np.where(scored, (mean - np.where(scored, truth, 0.0)) ** 2, np.nan))
    return (t_ll, t_n, np.concatenate(rows_trip), np.concatenate(crps), np.concatenate(med), np.concatenate(inside),
            np.concatenate(var), np.concatenate(err2))


def score_shapes(setup: Setup, shape_ids: list[int], trips_of: dict[int, list[TripObservations]],
                 model_of, view_of, horizons: np.ndarray = HORIZONS, max_cost: float = 1.2e8, chunk: int = 2,
                 sigma_ft: float = 0.0) -> TripScores:
    """`TripScores` of one model over `trips_of[i]` for each shape index `i`."""
    parts = []
    offset = 0
    shape_of_trip = []
    for i in shape_ids:
        trips = trips_of[i]
        if not trips:
            continue
        t_ll, t_n, row_trip, crps, med, inside, var, err2 = score_trips(model_of(i), view_of(i), trips, horizons, max_cost, chunk, sigma_ft)
        parts.append((t_ll, t_n, row_trip + offset, crps, med, inside, var, err2))
        shape_of_trip.append(np.full(len(trips), i))
        offset += len(trips)
    return TripScores(np.concatenate(shape_of_trip), *(np.concatenate([p[k] for p in parts]) for k in range(8)))


def bootstrap_difference(a: TripScores, b: TripScores, rng: np.random.Generator, n_boot: int = 2000) -> dict[str, dict[str, np.ndarray]]:
    """Paired bootstrap over trips of `a - b` (for the same trips and targets):
    CRPS, median absolute error, bias, coverage per horizon and mean log-likelihood;
    returns {metric: {"diff", "low", "high"}} with a 95% interval. `a` and `b` must
    share `shape_of_trip` and `trip_of_row`."""
    n_trips = len(a.shape_of_trip)
    m = np.isfinite(a.crps)  # same scored rows for both (same targets)
    if not np.array_equal(m, np.isfinite(b.crps)):
        raise ValueError("the two scores don't cover the same forecasts")
    sums = {
        "crps": (np.nan_to_num(a.crps), np.nan_to_num(b.crps)),
        "median_abs": (np.nan_to_num(np.abs(a.median_error)), np.nan_to_num(np.abs(b.median_error))),
        "bias": (np.nan_to_num(a.median_error), np.nan_to_num(b.median_error)),
        "coverage": (a.inside.astype(float) * m, b.inside.astype(float) * m),
    }
    n_h = m.shape[1]

    def per_trip(x: np.ndarray) -> np.ndarray:
        out = np.zeros((n_trips, n_h))
        np.add.at(out, a.trip_of_row, x)
        return out

    counts = per_trip(m.astype(float))
    per_metric = {k: (per_trip(v[0]), per_trip(v[1])) for k, v in sums.items()}
    idx = rng.integers(0, n_trips, (n_boot, n_trips))
    out: dict[str, dict[str, np.ndarray]] = {}
    for metric, (ta, tb) in per_metric.items():
        full = (ta.sum(0) - tb.sum(0)) / counts.sum(0)
        boots = (ta[idx].sum(1) - tb[idx].sum(1)) / counts[idx].sum(1)
        out[metric] = {"diff": full, "low": np.quantile(boots, 0.025, 0), "high": np.quantile(boots, 0.975, 0)}
    ll_a, ll_b, n = a.log_lik, b.log_lik, a.n_obs
    d = float((ll_a.sum() - ll_b.sum()) / n.sum())
    boots = (ll_a[idx].sum(1) - ll_b[idx].sum(1)) / n[idx].sum(1)
    out["log_lik"] = {"diff": np.array([d]), "low": np.quantile(boots, 0.025, keepdims=True), "high": np.quantile(boots, 0.975, keepdims=True)}
    return out


def validation_sample(data: list[ShapeData], max_trips: int = 500, seed: int = 0) -> dict[int, list[TripObservations]]:
    """E019's fixed validation sample (`Validator`'s), as {shape index: trips}."""
    return dict(enumerate(trip_sample([s.val for s in data], max_trips, seed)))
