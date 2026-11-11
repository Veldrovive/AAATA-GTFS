"""E021 part B: each variant against the E019 reference on the same fixed validation trips.

Reads the `val_scores.npz` written by `fit_variant.py` (one per run folder). Primary
numbers are on the *report* half of the validation trips, which no iterate selection
looked at; differences are bootstrapped over trips (paired).

    uv run compare.py runs/reference runs/baseline runs/group_exit runs/regime2 ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

from e021lib import HORIZONS, TripScores, bootstrap_difference  # pyrefly: ignore[missing-import]

FIELDS = ("shape_of_trip", "log_lik", "n_obs", "trip_of_row", "crps", "median_error", "inside", "pred_var", "error_sq")


def load(folder: Path) -> tuple[TripScores, np.ndarray]:
    z = np.load(folder / "val_scores.npz")
    return TripScores(*(z[k] for k in FIELDS)), z["report_trip"]


def subset(s: TripScores, keep_trips: np.ndarray) -> TripScores:
    """The scores of the trips in `keep_trips` (boolean `[T]`)."""
    new_index = np.cumsum(keep_trips) - 1
    rows = keep_trips[s.trip_of_row]
    return TripScores(s.shape_of_trip[keep_trips], s.log_lik[keep_trips], s.n_obs[keep_trips], new_index[s.trip_of_row[rows]],
                      s.crps[rows], s.median_error[rows], s.inside[rows], s.pred_var[rows], s.error_sq[rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="run folders; the first is the reference")
    parser.add_argument("--half", choices=("report", "select", "all"), default="report")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    results: dict[str, object] = {}
    reference, is_report = load(args.runs[0])
    keep = {"report": is_report, "select": ~is_report, "all": np.ones_like(is_report)}[args.half]
    ref = subset(reference, keep)
    rng = np.random.default_rng(0)
    print(f"{args.half} half: {int(keep.sum())} trips, {int(ref.n_obs.sum())} observations; reference {args.runs[0]}")
    print(f"horizons {HORIZONS.tolist()}")

    def row(name: str, s: TripScores) -> None:
        t = s.table()
        print(f"\n{name}: log-lik {s.log_lik_mean():.4f}")
        for k in ("crps", "median_abs", "bias", "coverage", "var_ratio"):
            print(f"  {k:<11}{np.array(t[k]).round(3).tolist()}")
        results[name] = {"log_lik": s.log_lik_mean(), **{k: np.asarray(t[k]).tolist() for k in ("n", "crps", "median_abs", "bias", "coverage", "var_ratio")}}

    row(args.runs[0].name, ref)
    for folder in args.runs[1:]:
        other, _ = load(folder)
        s = subset(other, keep)
        row(folder.name, s)
        diff = bootstrap_difference(s, ref, rng)
        results[folder.name + " - reference"] = {k: {a: b.tolist() for a, b in v.items()} for k, v in diff.items()}
        print(f"  minus reference (95% bootstrap interval over trips):")
        for k in ("log_lik", "crps", "median_abs", "bias", "coverage"):
            d = diff[k]
            print(f"    {k:<11}" + "  ".join(f"{a:+.3f} [{lo:+.3f}, {hi:+.3f}]" for a, lo, hi in zip(d["diff"], d["low"], d["high"])))
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
