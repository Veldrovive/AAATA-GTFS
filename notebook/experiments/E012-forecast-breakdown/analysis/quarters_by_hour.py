"""Minutes per quarter of the route for every route 4 trip, by departure time (E012 follow-up)."""
import numpy as np
from datetime import datetime
from pathlib import Path
from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, db_path, LOCAL_TZ
from aaata_gtfs.model.runs import FitData
from aaata_gtfs.model.summary import load_fit, boundary_times
from aaata_gtfs.osm import latest_signals_blob, load_signals
blob = latest_signals_blob(DATA_PATH)
assert blob is not None
data = FitData(db.connect(db_path(DATA_PATH), read_only=True), DATA_PATH, load_signals(blob))
for shape in ("shp-4-55", "shp-4-06"):
    inp = data.inputs(load_fit(Path(f"notebook/experiments/E009-route-4-best-recipe/runs/{shape}-best.npz")))
    L = inp.full_layout.n_cells * 25
    rows = []
    for t in inp.trips:
        b = boundary_times(t, np.array([0, .25, .5, .75, .98]) * L)
        start = datetime.fromtimestamp(t.start_ts, LOCAL_TZ)
        rows.append((start, np.diff(b) / 60))
    rows.sort(key=lambda r: r[0])
    print(f"\n{shape}: minutes per quarter of the route, by departure (local)")
    for start, q in rows:
        print(f"  {start:%a %H:%M}  " + "  ".join(f"{x:5.1f}" for x in q))
    q = np.array([r[1] for r in rows])
    print("  mean       " + "  ".join(f"{x:5.1f}" for x in np.nanmean(q, 0)))
    print("  sd         " + "  ".join(f"{x:5.1f}" for x in np.nanstd(q, 0)))
