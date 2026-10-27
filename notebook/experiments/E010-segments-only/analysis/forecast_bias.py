"""Held-out forecast bias (median forecast − observed) for saved fits, split by whether a timepoint
with a later scheduled departure lies ahead of the forecast origin.

usage: uv run python notebook/experiments/E010-segments-only/analysis/forecast_bias.py <shape-id> <fit.npz> ...
(run from the repo root; uses cuda)
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
import fit_shape  # pyrefly: ignore[missing-import]  (scripts/ is on sys.path at run time)
from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, db_path
from aaata_gtfs.model.chain import NO_HOLD
from aaata_gtfs.model.data import by_layout, trim_terminal_waits, segments_only, make_batch
from aaata_gtfs.model.forward import ForwardModel, Parameters
from aaata_gtfs.model.simulate import ping_targets
from aaata_gtfs.model.summary import load_fit
from aaata_gtfs.osm import latest_signals_blob, load_signals
from aaata_gtfs.queries import data_time_range
from aaata_gtfs.shapes import GeometryResolver
from aaata_gtfs.static_gtfs import StaticGtfs
from aaata_gtfs.trips import reconstruct_from_db

shape, fits = sys.argv[1], [Path(p) for p in sys.argv[2:]]
s = db.connect(db_path(DATA_PATH), read_only=True)
range_ = data_time_range(s)
blob = latest_signals_blob(DATA_PATH)
assert range_ is not None and blob is not None
a, b = range_
st = StaticGtfs(s)
groups = by_layout(reconstruct_from_db(s, GeometryResolver(s, st, DATA_PATH), a, b).trajectories,
                   load_signals(blob), st)
layout, trips = max([g for g in groups if g[0].key.endswith(":" + shape)], key=lambda g: len(g[1]))
trips = trim_terminal_waits(trips, end_ft=layout.n_cells * layout.cell_ft)
f0 = np.load(fits[0]); ids = set(zip(f0["test_trip_id"].tolist(), f0["test_service_date"].tolist()))
test_full = [t for t in trips if (t.trip_id, t.service_date) in ids]
H = np.array([60, 300, 600, 900])
for path in fits:
    fit = load_fit(path)
    lay, test = (segments_only(layout, test_full) if fit.segments_only else (layout, test_full))
    p = fit.params
    theta = Parameters(lay, queue=p.queue_entry is not None, light_queue_ft=p.light_queue_ft,
                       soft_holds=p.p_hold is not None).set_from(p).to("cuda")
    model = ForwardModel(lay, device="cuda")
    centres = lay.cell_centers_ft()
    rows = {k: [] for k in ("err", "ahead")}
    for i in range(0, len(test), 2):
        part = test[i:i+2]; full = test_full[i:i+2]
        o_trip, o_step = fit_shape.origins(part)
        lags, _, scored = ping_targets(part, o_trip, o_step, H, centres[-1])
        fc = model.forecast(theta, make_batch(part), np.unique(lags[scored]).tolist())
        lags, truth, scored = ping_targets(part, fc.trip, fc.origin_step, H, centres[-1])
        at = np.searchsorted(fc.horizons, np.where(scored, lags, fc.horizons[0]))
        probs = fc.probs[np.arange(len(fc.trip))[:, None], at]
        cdf = probs.cumsum(-1); med = centres[(cdf < 0.5).sum(-1).clip(max=len(centres) - 1)]
        err = np.where(scored, med - truth, np.nan)
        # Is a timepoint (with a future scheduled departure) ahead of the origin within the horizon?
        ahead = np.zeros_like(scored)
        for r, (tb, n) in enumerate(zip(fc.trip, fc.origin_step)):
            t = full[tb]; y0 = t.dist_ft[t.steps == n][0]
            for j, stop in enumerate(layout.stops):
                if t.sched_steps[j] != NO_HOLD and stop.dist_ft > y0 and t.sched_steps[j] > n:
                    ahead[r] = True
        rows["err"].append(err); rows["ahead"].append(np.repeat(ahead[:, None], len(H), 1) if ahead.ndim == 1 else ahead)
    err = np.concatenate(rows["err"]); ahead = np.concatenate(rows["ahead"]).astype(bool)
    def med(m): return " ".join(f"{np.nanmedian(np.where(m, err, np.nan)[:, k]):+6.0f}" for k in range(len(H)))
    print(f"{path.parent.parent.name[:4]} {path.stem:<28} bias(median forecast - observed, ft) at {H.tolist()}: "
          f"all {med(np.ones_like(err, bool))} | timepoint ahead {med(ahead)} | none ahead {med(~ahead)} "
          f"(n ahead {int(ahead[:, 0].sum())}/{len(err)})")
