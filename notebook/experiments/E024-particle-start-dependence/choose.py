"""E024: the run with the best *validation* log-likelihood per observation among the given
run folders (each a `particle_study.py real --out`). Prints its folder name. Test scores
are never read here.

    uv run choose.py runs/shp-4-55/s10u runs/shp-4-55/s25u ...
"""
import json
import sys
from pathlib import Path


def main() -> None:
    best, best_ll = None, float("-inf")
    for folder in map(Path, sys.argv[1:]):
        f = folder / "summary.json"
        if not f.exists():
            continue  # a failed run
        ll = json.loads(f.read_text())["log_lik"]["validation"]["mean"]
        print(f"{folder.name}: validation {ll:.4f}", file=sys.stderr)
        if ll > best_ll:
            best, best_ll = folder.name, ll
    if best is None:
        sys.exit("no finished runs")
    print(best)


if __name__ == "__main__":
    main()
