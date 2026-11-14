"""E030: which segments' step spreads widen, per variant (the fitted σ_s, the median step and
the 1e-6 tail per segment, with the segment's length and where it ends).

Usage (from the repository root): uv run notebook/experiments/E030-particle-speed-law/segments.py
Needs the trip cache the runs built (for the layout); writes runs/segments.txt.
"""

import pickle
from pathlib import Path

import numpy as np

from aaata_gtfs.model.particle.params import ParticleParams

RUNS = Path(__file__).parent / "runs"
CACHE = Path("/scratch4/home/adempst/projects/AAATA-GTFS/data/snapshots/20261108/cache/trips/a88d00b777c17edd8625b85c.pkl")
VARIANTS = ("baseline", "shrink", "regimes", "tod", "regimes_tod")
TAIL_Z = 4.753


def main() -> None:
    with open(CACHE, "rb") as f:
        layout = pickle.load(f).layout
    starts = np.concatenate([[0.0], layout.positions()])
    lengths = layout.segment_lengths_ft()
    ends = [e.kind for e in layout.elements] + ["end"]
    fits = {v: ParticleParams.from_dict(dict(np.load(RUNS / v / "params.npz")), "fitted_")
            for v in VARIANTS if (RUNS / v / "params.npz").exists()}
    lines = ["σ_s per segment (and the 1e-6 step tail, ft), segments sorted by baseline σ_s; widest 12 and median",
             "| seg | from ft | length ft | ends at | " + " | ".join(fits) + " |",
             "|---|---|---|---|" + "---|" * len(fits)]
    base = fits.get("baseline", next(iter(fits.values())))
    order = np.argsort(-base.seg_sigma)
    for s in list(order[:12]) + [int(order[len(order) // 2])]:
        cells = [f"{p.seg_sigma[s]:.2f} ({np.exp(p.seg_mu[s] + TAIL_Z * p.seg_sigma[s]):,.0f})" for p in fits.values()]
        lines.append(f"| {s} | {starts[s]:,.0f} | {lengths[s]:.0f} | {ends[s]} | " + " | ".join(cells) + " |")
    for v, p in fits.items():
        w = lengths / lengths.sum()
        lines.append(f"{v}: σ_s > 0.8 on {int((p.seg_sigma > 0.8).sum())} of {len(p.seg_sigma)} segments; "
                     f"length-weighted σ_s {p.seg_sigma @ w:.2f}")
    text = "\n".join(lines)
    print(text)
    (RUNS / "segments.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
