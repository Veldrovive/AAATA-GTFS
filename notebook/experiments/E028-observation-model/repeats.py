"""Are held fixes a standing bus, or a frozen fix while it moves? On shp-4-55's 60 training trips:
the speed over the interval that ends a run of repeats (catching up, if the fix was frozen while
the bus moved) against the speed over the interval before the run and over all intervals.

    uv run notebook/experiments/E028-observation-model/repeats.py   (from the repository root)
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
after, before, allv, run_len, run_s = [], [], [], [], []
for i in tr:
    t = p.trips[i]
    y, s = t.dist_ft, t.steps
    v = np.diff(y) / np.maximum(np.diff(s), 1)
    allv += list(v)
    rep = np.diff(y) == 0
    j = 0
    while j < len(rep):
        if rep[j]:
            k = j
            while k < len(rep) and rep[k]:
                k += 1
            run_len.append(k - j)
            run_s.append(int(s[k] - s[j]))
            if k < len(rep):
                after.append(v[k])
            if j > 0:
                before.append(v[j - 1])
            j = k
        else:
            j += 1
allv, after, before = np.array(allv), np.array(after), np.array(before)
q = [0.1, 0.25, 0.5, 0.75, 0.9]
print(f"runs of repeats: {len(run_len)}; pings per run median {np.median(run_len):.0f}; "
      f"run duration s quantiles {np.quantile(run_s, q).round(0).tolist()}")
for name, x in (("all intervals", allv), ("interval before a run", before), ("interval ending a run", after)):
    print(f"{name:<24} n {len(x):5d}  speed ft/s quantiles {np.quantile(x, q).round(1).tolist()}  "
          f"share > 40 ft/s {np.mean(x > 40):.3f}")
moving = allv[allv > 3]
print(f"moving intervals (> 3 ft/s): median {np.median(moving):.1f} ft/s")
