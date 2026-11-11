"""E020: paired comparisons of every scored option on the same 533 validation trips,
against E019 and against the global-only time curve, bootstrapped over trips;
with the change in validation log-likelihood (also bootstrapped) and a split by
day type (Wednesday 11-04, Saturday 11-07).

Usage: uv run python notebook/experiments/E020-time-of-day-offsets/paired.py [--test]
(`--test`: the test-set confirmation files `runs/test_*.npz` instead.)
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from e020_common import (  # pyrefly: ignore[missing-import]
    HORIZONS, TripTable, clocks, load_records, prepare, trip_table, val_sample,
)

R = Path(__file__).parent / "runs"


def table_from_npz(path: Path) -> tuple[str, TripTable, np.ndarray, np.ndarray]:
    z = np.load(path)
    return (str(z["name"]), TripTable(z["sum_crps"], z["sum_abs"], z["sum_err"], z["sum_inside"], z["count"]),
            z["ll"], z["nobs"])


def boot(a: TripTable, b: TripTable, lla: np.ndarray, llb: np.ndarray, nobs: np.ndarray, rows: np.ndarray,
         n_boot: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Relative change in CRPS of a vs b per horizon (point, lo, hi, %), over trips `rows`; and Δ log-lik per obs."""
    rng = np.random.default_rng(seed)

    def stat(ix: np.ndarray) -> tuple[np.ndarray, float]:
        ca = a.sum_crps[ix].sum(0) / a.count[ix].sum(0)
        cb = b.sum_crps[ix].sum(0) / b.count[ix].sum(0)
        return 100 * (ca / cb - 1), float((lla[ix] - llb[ix]).sum() / nobs[ix].sum())

    point, dll = stat(rows)
    draws = [stat(rng.choice(rows, len(rows))) for _ in range(n_boot)]
    crps = np.array([d[0] for d in draws])
    lls = np.array([d[1] for d in draws])
    return (point, np.percentile(crps, 2.5, 0), np.percentile(crps, 97.5, 0),
            (dll, float(np.percentile(lls, 2.5)), float(np.percentile(lls, 97.5))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        ref_rec, ref_ll, ref_nobs, _ = load_records(R / "test_reference.npz")
        n = int(ref_rec.trip.max()) + 1
        ref = trip_table(ref_rec, n)
        files = sorted(R.glob("test_option_*.npz"))
        day = None
    else:
        prepared = prepare()
        sample = val_sample(prepared)
        trips = [t for ts in sample for t in ts]
        n = len(trips)
        day = clocks(trips, torch.device("cpu")).day_type.numpy()
        ref_rec, ref_ll, ref_nobs, _ = load_records(R / "reference_val533.npz")
        ref = trip_table(ref_rec, n)
        files = sorted(R.glob("glm_*.npz"))
    options: list[tuple[str, TripTable, np.ndarray, np.ndarray]] = [table_from_npz(f) for f in files]
    for fit in sorted(R.glob("fit_*/best_records.npz")) if not args.test else []:
        rec, ll, nobs, z = load_records(fit)
        options.append((f"end-to-end fit {fit.parent.name[4:]}", trip_table(rec, n), ll, nobs))
    glob_name = "global fourier3×day [tilt κ1]"
    by_name = {name: (t, ll) for name, t, ll, _ in options}
    rows = np.arange(n)
    print(f"{n} trips. CRPS change in % (95% bootstrap interval over trips); Δ log-lik per observation")
    hdr = "".join(f"{f'{h} s':>22}" for h in HORIZONS)
    for base_name, (base, base_ll) in [("E019 reference", (ref, ref_ll))] + (
            [(glob_name, by_name[glob_name])] if glob_name in by_name else []):
        print(f"\n=== against {base_name} ===\n{'option':<44}{hdr}{'Δ log-lik':>28}")
        for name, t, ll, nobs in options:
            if name == base_name:
                continue
            p, lo, hi, (dll, dlo, dhi) = boot(t, base, ll, base_ll, ref_nobs, rows)
            cells = "".join(f"{p[k]:+7.1f} ({lo[k]:+5.1f},{hi[k]:+5.1f})" for k in range(4))
            print(f"{name:<44}{cells}   {dll:+.4f} ({dlo:+.4f},{dhi:+.4f})")
    if day is not None:
        for d, label in ((0, "Wednesday 11-04"), (1, "Saturday 11-07")):
            sub = np.flatnonzero(day == d)
            print(f"\n=== {label}: {len(sub)} trips, against E019 ===\n{'option':<44}{hdr}{'Δ log-lik':>28}")
            for name, t, ll, nobs in options:
                p, lo, hi, (dll, dlo, dhi) = boot(t, ref, ll, ref_ll, ref_nobs, sub, n_boot=1000)
                cells = "".join(f"{p[k]:+7.1f} ({lo[k]:+5.1f},{hi[k]:+5.1f})" for k in range(4))
                print(f"{name:<44}{cells}   {dll:+.4f} ({dlo:+.4f},{dhi:+.4f})")
            m = ref.sum_err[sub].sum(0) / ref.count[sub].sum(0)
            print(f"  E019 bias on these trips: " + ", ".join(f"{h} s {v:+.0f} ft" for h, v in zip(HORIZONS, m)))


if __name__ == "__main__":
    main()
