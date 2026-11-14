"""E031, part 3: segment 44 of `shp-4-55` and other short light-to-light segments.

Is the second signal real (its OSM tags), how do the pings behave there, and what did the
fits do (step law, P(red), queue position Q)? Writes runs/seg44.txt.

    uv run notebook/experiments/E031-particle-network-combined/seg44.py DATA_PATH

Needs E030's trip cache for `shp-4-55` (the layout and trips of E027–E030's 60-trip fits) and
the shapes' layouts saved by E026 (`runs/net/shapes/<id>/layout.json`).
"""

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

from aaata_gtfs.model.particle.layout import ParticleLayout
from aaata_gtfs.model.particle.params import FTPS_PER_MPH, ParticleParams
from aaata_gtfs.osm import latest_signals_blob, load_signals

HERE = Path(__file__).parent
NB = HERE.parent
CACHE = Path("/scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108/cache/trips/a88d00b777c17edd8625b85c.pkl")
FITS = {"E030 baseline": NB / "E030-particle-speed-law/runs/baseline/params.npz",
        "E030 tod": NB / "E030-particle-speed-law/runs/tod/params.npz",
        "E030 tod seed 1": NB / "E030-particle-speed-law/runs/tod_s1/params.npz",
        "E029 accel": NB / "E029-particle-stops-signals/runs/accel/params.npz",
        "E028 t-free": NB / "E028-observation-model/runs/t-free/params.npz",
        "E027 plain-free": NB / "E027-persistent-speed/runs/real/plain-free/params.npz"}
SHORT_FT = 600.0


def short_light_pairs(layout: ParticleLayout) -> list[tuple[int, float, float]]:
    """Element segments that start at a light and end at the next light within SHORT_FT: (segment, from, to)."""
    els = layout.elements
    return [(i + 1, els[i].dist_ft, els[i + 1].dist_ft) for i in range(len(els) - 1)
            if els[i].kind == "light" and els[i + 1].kind == "light"
            and els[i + 1].dist_ft - els[i].dist_ft < SHORT_FT]


def main() -> None:
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/scratch4/home/adempst/projects/AAATA-GTFS/data")
    out: list[str] = []
    blob = latest_signals_blob(data)
    assert blob is not None
    signals = {s.osm_id: s for s in load_signals(blob)}
    with open(CACHE, "rb") as f:
        prepared = pickle.load(f)
    layout: ParticleLayout = prepared.layout
    trips = prepared.trips

    # 1. Short light-to-light segments on the four E026 shapes, with each light's OSM nodes.
    out.append(f"## Light-to-light segments shorter than {SHORT_FT:.0f} ft (OSM blob {blob.name})\n")
    out.append("| shape | segment | from ft | gap ft | first light's nodes | second light's nodes | E026: P(red) 1 / 2, "
               "median step between (mph) |\n|---|---|---|---|---|---|---|")
    shapes = {"shp-4-55 (E027–E030 layout)": layout}
    for d in sorted((NB / "E026-particle-network-fixed-sigma/runs/net/shapes").iterdir()):
        shapes[d.name + " (E026 network layout)"] = ParticleLayout.from_dict(json.loads((d / "layout.json").read_text()))

    def describe(ref: str) -> str:
        parts = []
        for node in ref.split("+"):
            s = signals.get(int(node))
            if s is None:
                parts.append(f"{node} (not in blob)")
                continue
            tags = {k: v for k, v in s.tags.items() if k in ("highway", "crossing", "traffic_signals", "button_operated",
                                                             "traffic_signals:direction", "name", "crossing:signals")}
            parts.append(f"{node} {s.kind} {tags}")
        return "; ".join(parts)

    for name, lay in shapes.items():
        fit = None
        sid = name.split()[0]
        p_file = NB / "E026-particle-network-fixed-sigma/runs/net/shapes" / sid / "params.npz"
        if "E026" in name and p_file.exists():
            fit = ParticleParams.from_dict(dict(np.load(p_file)), "fitted_")
        kidx_s = lay.kind_index()
        for seg, a, b in short_light_pairs(lay):
            e026 = ""
            if fit is not None:
                law = seg + int(np.searchsorted(lay.boundary_positions(), a, side="right"))  # the speed segment just past the light
                e026 = (f"{fit.p_red[kidx_s[seg - 1]]:.2f} / {fit.p_red[kidx_s[seg]]:.2f}, "
                        f"{math.exp(fit.seg_mu[law]) / FTPS_PER_MPH:.0f}")
            out.append(f"| {name} | {seg} | {a:,.0f} | {b - a:.0f} | {describe(lay.elements[seg - 1].ref)} | "
                       f"{describe(lay.elements[seg].ref)} | {e026} |")

    # 2. Pings around segment 44 of shp-4-55.
    seg = 44
    l1, l2 = layout.elements[seg - 1].dist_ft, layout.elements[seg].dist_ft
    out.append(f"\n## shp-4-55 segment {seg}: lights at {l1:,.0f} and {l2:,.0f} ft ({l2 - l1:.0f} ft apart), "
               f"{len(trips)} trips in the cache\n")
    inside = [t for t in trips if ((t.dist_ft > l1) & (t.dist_ft < l2)).any()]
    out.append(f"- trips with a ping inside the segment: {len(inside)} of {len(trips)} ({len(inside) / len(trips):.0%})")
    speeds, gaps = [], []
    standing = []  # (position, seconds) of consecutive pings that didn't move (≤ 10 ft) over ≥ 10 s
    for t in trips:
        y, s = np.maximum.accumulate(t.dist_ft), t.steps
        for i in range(len(y) - 1):
            if y[i] < l1 - 200 and y[i + 1] > l2 + 200 and s[i + 1] > s[i]:
                speeds.append((y[i + 1] - y[i]) / (s[i + 1] - s[i]))
                gaps.append(s[i + 1] - s[i])
            if abs(y[i + 1] - y[i]) <= 10 and s[i + 1] - s[i] >= 10 and l1 - 500 <= y[i] <= l2 + 200:
                standing.append((y[i], s[i + 1] - s[i]))
    out.append(f"- ping pairs straddling the segment (±200 ft): {len(speeds)}, median speed "
               f"{np.median(speeds) / FTPS_PER_MPH:.1f} mph (10–90%: {np.percentile(speeds, 10) / FTPS_PER_MPH:.1f}–"
               f"{np.percentile(speeds, 90) / FTPS_PER_MPH:.1f}), median gap {np.median(gaps):.0f} s")
    st = np.array(standing) if standing else np.zeros((0, 2))
    edges = np.arange(l1 - 500, l2 + 201, 50)
    hist = np.histogram(st[:, 0], edges)[0] if len(st) else np.zeros(len(edges) - 1, dtype=int)
    out.append(f"- standing pings (≤ 10 ft over ≥ 10 s) between {l1 - 500:,.0f} and {l2 + 200:,.0f} ft: {len(st)}; "
               f"by 50-ft bin relative to the first light (ft: count):")
    out.append("  " + ", ".join(f"{e - l1:+.0f}: {c}" for e, c in zip(edges[:-1], hist)))
    near1 = int(((st[:, 0] > l1 - 400) & (st[:, 0] <= l1 + 20)).sum()) if len(st) else 0
    near2 = int(((st[:, 0] > l1 + 20) & (st[:, 0] <= l2 + 20)).sum()) if len(st) else 0
    out.append(f"- standing within 400 ft before the first light: {near1}; between the lights (before the second): "
               f"{near2}")
    # Pings are ~30 s apart whatever the speed, so ping density along the shape gives the time spent there:
    # pings per ft = trips × (s per ft) / 30 s, i.e. speed ≈ trips / (30 × pings per ft).
    y_all = np.concatenate([t.dist_ft for t in trips])
    gaps_all = np.concatenate([np.diff(t.steps) for t in trips if len(t.steps) > 1])
    cadence = float(np.mean(gaps_all))
    edges = np.arange(l1 - 1500, l2 + 1501, 100)
    cnt = np.histogram(y_all, edges)[0]
    out.append(f"- speed implied by ping density (trips × mean gap {cadence:.1f} s / pings per 100 ft), 100-ft bins "
               f"relative to the first light (ft: pings, mph):")
    out.append("  " + ", ".join(f"{e - l1:+.0f}: {c}, {len(trips) * 100 / (cadence * max(c, 1)) / FTPS_PER_MPH:.0f}"
                                for e, c in zip(edges[:-1], cnt)))
    seg_n = int(((y_all > l1) & (y_all < l2)).sum())
    out.append(f"- segment {seg} as a whole: {seg_n} pings in {l2 - l1:.0f} ft: "
               f"{len(trips) * (l2 - l1) / (cadence * max(seg_n, 1)) / FTPS_PER_MPH:.0f} mph")

    # 3. What the fits did there.
    kidx = layout.kind_index()
    i1, i2 = int(kidx[seg - 1]), int(kidx[seg])
    out.append(f"\n## Fits on shp-4-55 (segment {seg}; lights {i1} and {i2} in light order)\n")
    out.append("| fit | median step seg 43 / 44 / 45 (mph) | σ_s seg 44 | P(red) light 1 / 2 | median Q light 1 / 2 (ft) "
               "| P(light 2's stop point clipped back to light 1) |\n|---|---|---|---|---|---|")
    for name, path in FITS.items():
        if not path.exists():
            out.append(f"| {name} | (no file) | | | | |")
            continue
        p = ParticleParams.from_dict(dict(np.load(path)), "fitted_")
        if len(p.seg_mu) != layout.n_segments:
            out.append(f"| {name} | (another layout) | | | | |")
            continue
        med = np.exp(p.seg_mu) / FTPS_PER_MPH
        clip = 0.5 * math.erfc((math.log(l2 - l1) - float(p.red_q_log_mean[i2])) / (float(p.red_q_sigma) * math.sqrt(2)))
        out.append(f"| {name} | {med[seg - 1]:.0f} / {med[seg]:.0f} / {med[seg + 1]:.0f} | {p.seg_sigma[seg]:.2f} | "
                   f"{p.p_red[i1]:.2f} / {p.p_red[i2]:.2f} | {math.exp(p.red_q_log_mean[i1]):.0f} / "
                   f"{math.exp(p.red_q_log_mean[i2]):.0f} | {clip:.2f} |")
    text = "\n".join(out)
    print(text)
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / "seg44.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
