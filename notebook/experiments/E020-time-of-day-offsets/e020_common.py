"""E020: data and scoring shared by the experiment's scripts.

`prepare` rebuilds exactly what `scripts/fit_network.py` had when E019 ran (the
network, layouts, trip cache, terminal trimming and train / validation / test
split, seed 0), and caches the result under `/tmp/e020/`. `score_trips` scores
position forecasts under `tv_forward.TimeVaryingForward` trip by trip (the
forecasts E019's `Validator` makes), so options can be compared on the same
trips and bootstrapped.
"""

import pickle

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs import db
from aaata_gtfs.config import LOCAL_TZ, db_path
from aaata_gtfs.model.data import TripObservations, make_batch, trim_terminal_waits, trip_observations
from aaata_gtfs.model.evaluate import origins, parse_time
from aaata_gtfs.model.fit import n_scored
from aaata_gtfs.model.network import (
    MATCH_ANGLE_DEG, MATCH_FT, NODE_FT, NetworkLayout, NetworkRows, NetworkSettings, build_network,
    network_layouts, parameter_groups, static_shapes,
)
from aaata_gtfs.model.network_params import NetworkParameters, cost_batches, split_validation_days, trip_sample
from aaata_gtfs.model.simulate import forecast_errors, ping_targets
from aaata_gtfs.model.trip_cache import cache_key, cache_path, load_cached
from aaata_gtfs.osm import latest_signals_blob, load_signals
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs
from tv_forward import Offsets, TimeVaryingForward, TripClock  # pyrefly: ignore[missing-import]

# E019's database: a byte-identical copy, kept when newer data was pulled on 2026-11-10.
DATA_PATH = Path("/scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108")
E019 = Path("/scratch4/home/adempst/projects/AAATA-GTFS/.claude/worktrees/bridge-cse_01GiPBNFWcVWPV34ChjGzLtv/"
            "notebook/experiments/E019-all-routes-early-stopping/runs/net")
START = parse_time("2026-10-25T19:00")
END = parse_time("2026-11-08T06:20")
VAL_DATES = {"20261104", "20261107"}
HORIZONS = np.array([60, 300, 600, 900])
QUANTILES = (np.arange(19) + 1) / 20.0
HOUR_COLS = ("crps", "abs_err", "err", "inside", "count")


@dataclass
class ShapeTrips:
    key: str
    route: str
    nl: NetworkLayout
    train: list[TripObservations]
    val: list[TripObservations]
    test: list[TripObservations]


@dataclass
class Prepared:
    rows: NetworkRows
    shapes: list[ShapeTrips]
    #: Each group's centroid (lat, lon), length-weighted over its edges, and the routes using it.
    group_lat: np.ndarray
    group_lon: np.ndarray
    group_routes: list[set[str]]


def prepare(cache: Path = Path("/tmp/e020/prepared.pkl")) -> Prepared:
    """As `scripts/fit_network.py` for E019; see the module docstring."""
    if cache.exists():
        with cache.open("rb") as f:
            return pickle.load(f)
    data_path = DATA_PATH
    path = db_path(data_path)
    blob = latest_signals_blob(data_path)
    assert blob is not None
    session = db.connect(path, read_only=True)
    static = StaticGtfs(session)
    version = static.latest_version()
    assert version is not None
    resolver = GeometryResolver(session, static, data_path)
    shapes = static_shapes(static, resolver, version, None)
    net = build_network(shapes, load_signals(blob), NetworkSettings(NODE_FT, MATCH_FT, MATCH_ANGLE_DEG))
    rows, layouts = network_layouts(net)
    usual = {s.key: tuple(st.stop_id for st in s.geometry.stops) for s in shapes}
    key = cache_key(path, {"start": START, "end": END, "static_version": version, "routes": "all",
                           "signals": blob.name, "node_ft": NODE_FT, "match_ft": MATCH_FT,
                           "match_angle_deg": MATCH_ANGLE_DEG, "group_ft": None, "cell_ft": 25.0, "max_advance": 3})
    cached = load_cached(cache_path(data_path, key))
    if cached is None:
        print(f"trip cache missing for key {key}; rebuilding (slow)", flush=True)
        from aaata_gtfs.trips import reconstruct_from_db
        trajectories = reconstruct_from_db(session, resolver, START, END).trajectories
        by_shape: dict[str, list] = {k: [] for k in layouts}
        for t in trajectories:
            if t.geometry.key in by_shape and tuple(s.stop_id for s in t.geometry.stops) == usual[t.geometry.key]:
                by_shape[t.geometry.key].append(trip_observations(t, layouts[t.geometry.key].layout, static))
    else:
        by_shape = cached[0]
    groups, lengths = parameter_groups(net, None)
    assert len(lengths) == rows.n_groups, (len(lengths), rows.n_groups)
    edges_of_group: dict[int, list[tuple[int, int]]] = {}
    for e, g in groups.items():
        edges_of_group.setdefault(g, []).append(e)
    lat, lon = np.zeros(rows.n_groups), np.zeros(rows.n_groups)
    routes: list[set[str]] = [set() for _ in range(rows.n_groups)]
    for g, edges in edges_of_group.items():
        w = np.array([net.edges[e].length_ft for e in edges]) + 1e-6
        la = np.array([(net.nodes[a].lat + net.nodes[b].lat) / 2 for a, b in edges])
        lo = np.array([(net.nodes[a].lon + net.nodes[b].lon) / 2 for a, b in edges])
        lat[g], lon[g] = float(np.average(la, weights=w)), float(np.average(lo, weights=w))
        for e in edges:
            routes[g] |= set(net.edges[e].routes)
    out: list[ShapeTrips] = []
    for key_, trips in by_shape.items():
        nl = layouts[key_]
        trips = trim_terminal_waits(trips, end_ft=nl.layout.n_cells * nl.layout.cell_ft)
        if len(trips) < 8:
            continue
        order = np.random.default_rng(0).permutation(len(trips))
        n_test = round(0.25 * len(trips))
        test = [trips[i] for i in order[:n_test]]
        train, val = split_validation_days([trips[i] for i in order[n_test:]], VAL_DATES)
        if not train:
            continue
        out.append(ShapeTrips(key_, net.paths[key_].route_id, nl, train, val, test))
    prepared = Prepared(rows, out, lat, lon, routes)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as f:
        pickle.dump(prepared, f, protocol=pickle.HIGHEST_PROTOCOL)
    return prepared


def load_parameters(prepared: Prepared, device: torch.device) -> NetworkParameters:
    params = NetworkParameters(prepared.rows, 3, queue=True, soft_holds=True).to(device)
    params.load_state_dict(torch.load(E019 / "best.pt", map_location=device, weights_only=True))
    params.eval()
    return params


def clocks(trips: list[TripObservations], device: torch.device) -> TripClock:
    """Local seconds after midnight at each trip's step 0, and day type by service date."""
    out, types = [], []
    for t in trips:
        when = datetime.fromtimestamp(t.start_ts, LOCAL_TZ)
        assert t.service_date is not None
        out.append(when.hour * 3600.0 + when.minute * 60.0 + when.second)
        d = date(int(t.service_date[:4]), int(t.service_date[4:6]), int(t.service_date[6:]))
        types.append(0 if d.weekday() < 5 else 1 if d.weekday() == 5 else 2)
    return TripClock(torch.tensor(out, dtype=torch.float64, device=device),
                     torch.tensor(types, dtype=torch.long, device=device))


def val_sample(prepared: Prepared, n: int = 500) -> list[list[TripObservations]]:
    """E019's validation sample (`Validator`: `trip_sample` over the shapes, seed 0): 533 trips."""
    return trip_sample([s.val for s in prepared.shapes], n, 0)


def train_sample(prepared: Prepared, n: int) -> list[list[TripObservations]]:
    return trip_sample([s.train for s in prepared.shapes], n, 0)


@dataclass
class Records:
    """Per-forecast scores (one row per scored (origin, horizon)), across shapes."""

    shape: np.ndarray  # shape index
    trip: np.ndarray  # trip index within the concatenated list of trips scored
    k: np.ndarray  # horizon index
    origin_step: np.ndarray
    origin_dist_ft: np.ndarray
    lag: np.ndarray
    crps: np.ndarray
    err: np.ndarray  # forecast median - truth, ft
    inside: np.ndarray  # bool
    quant: np.ndarray  # [N, 19] float32 forecast quantiles
    truth: np.ndarray

    def __len__(self) -> int:
        return len(self.crps)


def concat(parts: list["Records"]) -> Records:
    return Records(*(np.concatenate([getattr(p, f) for p in parts]) for f in Records.__dataclass_fields__))


@torch.no_grad()
def score_trips(prepared: Prepared, params: NetworkParameters, per_shape: list[list[TripObservations]],
                offsets: Offsets, device: torch.device, chunk: int = 8) -> tuple[Records, np.ndarray, np.ndarray]:
    """Forecasts at `HORIZONS` from every ping of these trips, per shape in `chunk`s,
    and each trip's log-likelihood. Returns the records, the log-likelihood `[n_trips]`
    and `n_obs` `[n_trips]` (for per-observation means), trips in scoring order."""
    parts: list[Records] = []
    lls: list[np.ndarray] = []
    nobs: list[int] = []
    trip_offset = 0
    for i, (s, trips) in enumerate(zip(prepared.shapes, per_shape)):
        if not trips:
            continue
        model = TimeVaryingForward(s.nl, device)
        view = params.view(s.nl)
        centres = model.layout.cell_centers_ft()
        end_ft = float(centres[-1])
        for lo in range(0, len(trips), chunk):
            part = trips[lo:lo + chunk]
            clock = clocks(part, device)
            lags, _, scored = ping_targets(part, *origins(part), HORIZONS, end_ft)
            needed = np.unique(lags[scored])
            batch = make_batch(part)
            if len(needed):
                fc = model.forecast_tv(view, batch, clock, offsets, [int(h) for h in needed])
                lags, truth, scored = ping_targets(part, fc.trip, fc.origin_step, HORIZONS, end_ft)
                at = np.searchsorted(fc.horizons, np.where(scored, lags, fc.horizons[0]))
                probs = fc.probs[np.arange(len(fc.trip))[:, None], at]
                fe = forecast_errors(probs, centres, truth, scored)
                cdf = np.cumsum(probs, -1)
                cdf /= cdf[..., -1:]
                qs = np.stack([centres[np.minimum((cdf < q).sum(-1), len(centres) - 1)] for q in QUANTILES], -1)
                dist = np.array([part[int(b)].dist_ft[np.searchsorted(part[int(b)].steps, int(n))]
                                 for b, n in zip(fc.trip, fc.origin_step)])
                r, k = np.nonzero(scored)
                parts.append(Records(
                    np.full(len(r), i), fc.trip[r] + trip_offset + lo, k, fc.origin_step[r], dist[r], lags[r, k],
                    fe.crps_ft[r, k], fe.median_error_ft[r, k], fe.inside[r, k], qs[r, k].astype(np.float32), truth[r, k],
                ))
        for batch_trips in cost_batches(trips, model.n_cells, 1.2e8):
            ll = model.log_likelihood_tv(view, make_batch(batch_trips), clocks(batch_trips, device), offsets)
            lls.append(ll.cpu().numpy())
            nobs.extend(len(t.steps) - 1 for t in batch_trips)
        trip_offset += len(trips)
    return concat(parts), np.concatenate(lls), np.array(nobs)


@dataclass
class TripTable:
    """Per-trip aggregates of one model's forecasts at each horizon: rows trips, columns `HORIZONS`."""

    sum_crps: np.ndarray  # [n_trips, 4]
    sum_abs: np.ndarray
    sum_err: np.ndarray
    sum_inside: np.ndarray
    count: np.ndarray


def trip_table(records: Records, n_trips: int, values: np.ndarray | None = None, err: np.ndarray | None = None,
               inside: np.ndarray | None = None) -> TripTable:
    crps = records.crps if values is None else values
    e = records.err if err is None else err
    ins = records.inside if inside is None else inside
    sc, sa, se, si, ct = [np.zeros((n_trips, len(HORIZONS))) for _ in range(5)]
    for k in range(len(HORIZONS)):
        m = records.k == k
        t = records.trip[m]
        np.add.at(sc[:, k], t, crps[m])
        np.add.at(sa[:, k], t, np.abs(e[m]))
        np.add.at(se[:, k], t, e[m])
        np.add.at(si[:, k], t, ins[m].astype(float))
        np.add.at(ct[:, k], t, 1.0)
    return TripTable(sc, sa, se, si, ct)


def means(t: TripTable) -> dict[str, np.ndarray]:
    n = t.count.sum(0)
    return {"crps": t.sum_crps.sum(0) / n, "abs": t.sum_abs.sum(0) / n, "bias": t.sum_err.sum(0) / n,
            "coverage": t.sum_inside.sum(0) / n, "n": n}


def paired_bootstrap(a: TripTable, b: TripTable, key: str = "sum_crps", n_boot: int = 2000, seed: int = 0,
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap over trips of `mean(a) − mean(b)` per horizon: (point, lo95, hi95) `[4]`."""
    rng = np.random.default_rng(seed)
    n_trips = a.count.shape[0]
    va, vb = getattr(a, key), getattr(b, key)
    point = va.sum(0) / a.count.sum(0) - vb.sum(0) / b.count.sum(0)
    boots = np.zeros((n_boot, len(HORIZONS)))
    for i in range(n_boot):
        ix = rng.integers(0, n_trips, n_trips)
        boots[i] = va[ix].sum(0) / a.count[ix].sum(0) - vb[ix].sum(0) / b.count[ix].sum(0)
    return point, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def table_row(name: str, t: TripTable, ll: float | None = None) -> str:
    m = means(t)
    cells = "  ".join(f"{m['crps'][k]:6.0f} {m['abs'][k]:6.0f} {m['bias'][k]:7.0f} {m['coverage'][k]:5.2f}"
                      for k in range(len(HORIZONS)))
    ll_txt = "" if ll is None else f"  ll {ll:7.4f}"
    return f"{name:<34}{cells}{ll_txt}"


HEADER = (f"{'option':<34}" + "  ".join(f"{'crps':>6} {'|e|':>6} {'bias':>7} {'cov':>5}" for _ in HORIZONS)
          + "   (at " + ", ".join(f"{h}s" for h in HORIZONS) + ")")


def constant_speed_records(prepared: Prepared, per_shape: list[list[TripObservations]]) -> TripTable:
    """Constant-speed baseline, per-shape median training end-to-end speed (as `fit_network.py`)."""
    rows = []
    for i, (s, trips) in enumerate(zip(prepared.shapes, per_shape)):
        if not trips:
            continue
        speed = float(np.median([(t.dist_ft[-1] - t.dist_ft[0]) / t.steps[-1] for t in s.train if t.steps[-1] > 0]))
        end_ft = float(s.nl.layout.cell_centers_ft()[-1])
        trip_idx, origin = origins(trips)
        y = np.concatenate([t.dist_ft for t in trips])
        lags, truth, scored = ping_targets(trips, trip_idx, origin, HORIZONS, end_ft)
        pred = np.minimum(y[:, None] + speed * lags, end_ft)
        rows.append((np.full(len(trip_idx), i), trip_idx, pred, truth, scored, len(trips)))
    total = sum(r[5] for r in rows)
    parts = [np.zeros((total, len(HORIZONS))) for _ in range(5)]
    offset = 0
    for shape, trip, pred, truth, scored, n_trips in rows:
        for k in range(len(HORIZONS)):
            m = scored[:, k]
            e = pred[m, k] - truth[m, k]
            np.add.at(parts[0][:, k], trip[m] + offset, np.abs(e))
            np.add.at(parts[1][:, k], trip[m] + offset, np.abs(e))
            np.add.at(parts[2][:, k], trip[m] + offset, e)
            np.add.at(parts[3][:, k], trip[m] + offset, np.nan)
            np.add.at(parts[4][:, k], trip[m] + offset, 1.0)
        offset += n_trips
    return TripTable(*parts)


def all_trips(per_shape: list[list[TripObservations]]) -> list[TripObservations]:
    return [t for trips in per_shape for t in trips]


def n_scored_trips(per_shape: list[list[TripObservations]]) -> int:
    return sum(n_scored(t) for t in per_shape)


def save_records(path: Path, records: Records, ll: np.ndarray, nobs: np.ndarray, meta: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, ll=ll, nobs=nobs, **{f: getattr(records, f) for f in Records.__dataclass_fields__}, **meta)  # pyrefly: ignore[bad-argument-type]


def load_records(path: Path) -> tuple[Records, np.ndarray, np.ndarray, np.lib.npyio.NpzFile]:
    z = np.load(path)
    return Records(*(z[f] for f in Records.__dataclass_fields__)), z["ll"], z["nobs"], z


