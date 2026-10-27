"""Timepoints of route 4: arrival vs scheduled departure, and time spent near the stop (E012 follow-up)."""
import sys
import numpy as np
from pathlib import Path
from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, db_path
from aaata_gtfs.model.chain import NO_HOLD
from aaata_gtfs.model.runs import FitData
from aaata_gtfs.model.summary import load_fit, boundary_times
from aaata_gtfs.osm import latest_signals_blob, load_signals
blob = latest_signals_blob(DATA_PATH)
assert blob is not None
data = FitData(db.connect(db_path(DATA_PATH), read_only=True), DATA_PATH, load_signals(blob))
for shape in ("shp-4-55", "shp-4-06"):
    fit = load_fit(Path(f"notebook/experiments/E009-route-4-best-recipe/runs/{shape}-best.npz"))
    inp = data.inputs(fit)
    L = inp.full_layout.n_cells * 25
    names = {s.stop_id: s.name for s in inp.geometry.stops}
    print(f"\n{shape}: length {L:,.0f} ft; timepoints (stop index, dist, frac, name, P(hold|early), early arrivals and wait there)")
    for j, st in enumerate(inp.full_layout.stops):
        sched = np.array([t.sched_steps[j] for t in inp.trips])
        if (sched == NO_HOLD).all():
            continue
        # arrival time at the stop vs scheduled departure, and time spent within 100 ft after it
        early, waits = [], []
        for t in inp.trips:
            if t.sched_steps[j] == NO_HOLD: continue
            ta, tb = boundary_times(t, np.array([st.dist_ft - 50, st.dist_ft + 150]))
            if np.isfinite(ta) and np.isfinite(tb):
                early.append(t.sched_steps[j] - ta); waits.append(tb - ta)
        early, waits = np.array(early), np.array(waits)
        ph = fit.params.p_hold[j] if fit.params.p_hold is not None else np.nan
        print(f"  {j:3d} {st.dist_ft:8,.0f} {st.dist_ft / L:5.0%} {(names.get(st.ref) or st.ref)[:34]:<34} P(hold) {ph:.2f}  "
              f"n {len(early):3d}, arrived early {np.mean(early > 0) if len(early) else np.nan:4.0%} "
              f"(median {np.median(early) if len(early) else np.nan:+5.0f} s), time over 200 ft median {np.median(waits) if len(waits) else np.nan:4.0f} s, "
              f"90th pct {np.percentile(waits, 90) if len(waits) else np.nan:4.0f} s")
