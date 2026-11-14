"""Ping structure on shp-4-55 training trips: repeats, backward jumps, interval speeds.

    uv run notebook/experiments/E028-observation-model/pings.py   (from the repository root)
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import particle_study as ps  # noqa: E402  # pyrefly: ignore[missing-import]

from aaata_gtfs.config import LOCAL_TZ  # noqa: E402
from aaata_gtfs.model.particle.data import split_trips  # noqa: E402

a = argparse.Namespace(data_path=Path("/scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108"),
                       shape_id="shp-4-55", keep_layovers=False, no_trip_cache=False)
st = datetime(2026, 10, 25, 19, 0, tzinfo=LOCAL_TZ).timestamp()
en = datetime(2026, 11, 8, 6, 20, tzinfo=LOCAL_TZ).timestamp()
p = ps.prepare_real(a, st, en)
idx = list(range(len(p.trips)))
tr, va, te = split_trips(idx, [t.service_date for t in p.trips], 0.25, 0, {"20261104", "20261107"}, 60)
trips = [p.trips[i] for i in tr]
dy = np.concatenate([np.diff(t.dist_ft) for t in trips])
dt = np.concatenate([np.diff(t.steps) for t in trips])
print("pairs", len(dy), "gap median", np.median(dt), "q05..99", np.quantile(dt, [.05, .25, .75, .95, .99]))
for thr in (0, 0.5, 1, 3, 10, 30):
    print(f"|dy|<={thr} ft: {np.mean(np.abs(dy) <= thr):.3f}")
print("dy<0:", np.mean(dy < 0), " dy<-30:", np.mean(dy < -30), " dy<-200:", np.mean(dy < -200))
neg = dy[dy < 0]
print("negative dy quantiles .01 .1 .5 .9", np.quantile(neg, [.01, .1, .5, .9]))
runs = []
for t in trips:
    r = 0
    for v in np.abs(np.diff(t.dist_ft)) <= 0.5:
        if v:
            r += 1
        elif r:
            runs.append(r)
            r = 0
    if r:
        runs.append(r)
runs = np.array(runs)
print("repeat runs: n", len(runs), "mean", runs.mean(), "q50/90/99", np.quantile(runs, [.5, .9, .99]),
      "repeated pairs", runs.sum())
v = dy / np.maximum(dt, 1)
print("lag-1 corr of interval speeds", np.corrcoef(v[:-1], v[1:])[0, 1])
bk = tot = 0
for t in trips:
    d = np.diff(t.dist_ft)
    for i in range(len(d) - 1):
        if d[i] < -30:
            tot += 1
            bk += d[i + 1] > -d[i] * 0.5
print("backward jumps > 30 ft:", tot, "followed by >half recovery:", bk)
# fix age: steps are fix times? print a sample trip
t = trips[0]
print("sample steps", t.steps[:15], "dist", np.round(t.dist_ft[:15]))
np.savez("/tmp/claude-114463282/obs/pings.npz", dy=dy, dt=dt)
