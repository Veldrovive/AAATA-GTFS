"""E028: the observation-model variants against each other and against E019 / E023 on the same test trips.

    uv run notebook/experiments/E028-observation-model/compare.py [--e023 DIR] > runs/compare.txt

`--e023`: E023's `runs/test` folder with its per-trip `val_scores.npz` (kept in the E023
worktree, not committed); shape 0 there is `shp-4-55`, whose trips and forecast targets are
this experiment's test trips in the same order (as E024's `analyse.py` checked). Writes
`runs/compare.json`.
"""
import argparse
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).parent / "runs"
E023 = Path("/scratch4/home/adempst/projects/AAATA-GTFS/.claude/worktrees/bridge-cse_01GiPBNFWcVWPV34ChjGzLtv/"
            "notebook/experiments/E023-full-network-queue-exit/runs/test")
NAMES = ["plain-s45", "held-s45", "plain-free", "held-free", "plain-free10", "held-free10", "t-free", "held-t-free",
         "prior-free", "held-prior-free"]
H4 = [60, 300, 600, 900]


def load(folder: Path) -> dict | None:
    if not (folder / "summary.json").exists():
        return None
    s = json.loads((folder / "summary.json").read_text())
    z = dict(np.load(folder / "start0.npz"))
    return {"s": s, "z": z}


def row(r: dict) -> dict:
    s, z = r["s"], r["z"]
    f = s["fitted_summary"]
    ll = s["log_lik"]
    fc = {x["horizon_s"]: x for x in s["forecasts"]["particle"]}
    tail = z["trace_step_tail_ft"]
    return {
        "sigma": f["sigma_ft"], "eps": f["outlier"], "sd_med": f["step_sd_median"], "sd_q90": f["step_sd_q90"],
        "tail": f["step_tail_ft"], "tail_max": float(np.max(tail)), "pi_s": f["held_still"], "pi_m": f["held_moved"],
        "r": f["queue_exit_r"], "a": f["queue_entry_a_median"], "eff": f["effective_mph_lw"],
        "ll_test": ll["test"]["mean"], "ll_test_sd": ll["test"]["sd"], "fresh_test": ll["test"]["fresh_mean"],
        "fresh_test_sd": ll["test"]["fresh_sd"], "fresh_val": ll["validation"]["fresh_mean"],
        "ll_val": ll["validation"]["mean"],
        **{f"crps_{h}": fc[h]["crps_ft"] for h in H4}, **{f"cov_{h}": fc[h]["coverage"] for h in H4},
        "sec_iter": float(np.median(z["seconds"])), "ess": float(np.mean(z["ess"][-10:])),
        "sigma_trace": z["trace_sigma_ft"][::10].round(2).tolist(),
    }


def trip_scores(z: dict) -> dict:
    hz = list(z["horizons"])
    cols = [hz.index(h) for h in H4]
    return {"crps": z["test_trip_crps"][:, cols], "inside": z["test_trip_inside"][:, cols],
            "n": z["test_trip_n"][:, cols]}


def e023_scores(e023: Path, name: str) -> dict:
    d = np.load(e023 / name / "val_scores.npz")
    m = d["shape_of_trip"] == 0
    rows = m[d["trip_of_row"]]
    trip = (np.cumsum(m) - 1)[d["trip_of_row"][rows]]
    n_trips = int(m.sum())
    ok = np.isfinite(d["crps"][rows])
    out = {}
    for k, src in (("crps", "crps"), ("inside", "inside")):
        acc = np.zeros((n_trips, 4))
        np.add.at(acc, trip, np.where(ok, d[src][rows].astype(float), 0.0))
        out[k] = acc
    cnt = np.zeros((n_trips, 4))
    np.add.at(cnt, trip, ok)
    out["n"] = cnt
    return out


def paired(a: dict, b: dict, rng: np.random.Generator, n_boot: int = 2000) -> list[list[float]]:
    """CRPS of a − b at each horizon, with 95% bootstrap intervals over trips."""
    n = len(a["crps"])
    idx = rng.integers(0, n, (n_boot, n))

    def stat(t: dict, i: np.ndarray) -> np.ndarray:
        return t["crps"][i].sum(0) / t["n"][i].sum(0)

    full = stat(a, np.arange(n)) - stat(b, np.arange(n))
    boots = np.stack([stat(a, i) - stat(b, i) for i in idx])
    lo, hi = np.quantile(boots, [0.025, 0.975], 0)
    return [[float(full[j]), float(lo[j]), float(hi[j])] for j in range(4)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--e023", type=Path, default=E023)
    args = parser.parse_args()
    runs = {n: r for n in NAMES if (r := load(RUNS / n)) is not None}
    for n in NAMES:
        if n not in runs:
            print(f"{n}: no summary (not run, or failed: see runs/{n}.log)")
    rows = {n: row(r) for n, r in runs.items()}
    print("\n### Fitted parameters (σ ft; step log-sd median / 90th percentile over segments; widest step's 1e-6 "
          "quantile ft at the end / largest over the fit)\n")
    print("| run | σ | ε | step sd med / q90 | tail end / max | π_s | π_m | r | a med | eff. mph | s / iter | ESS/N |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in rows.items():
        print(f"| {n} | {r['sigma']:.1f} | {r['eps']:.4f} | {r['sd_med']:.2f} / {r['sd_q90']:.2f} | "
              f"{r['tail']:.0f} / {r['tail_max']:.0f} | {r['pi_s']:.3f} | {r['pi_m']:.4f} | {r['r']:.3f} | "
              f"{r['a']:.4f} | {r['eff']:.1f} | {r['sec_iter']:.1f} | {r['ess']:.3f} |")
    print("\n### Held-out scores (test, 216 trips): log-likelihood per observation (all pings; not comparable "
          "across held / not held), per fresh ping (comparable), validation fresh; CRPS ft and 80% coverage\n")
    print("| run | test ll | test fresh ll | val fresh ll | CRPS 60 / 300 / 600 / 900 | coverage 60 / 300 / 600 / 900 |")
    print("|---|---|---|---|---|---|")
    for n, r in rows.items():
        print(f"| {n} | {r['ll_test']:.4f} ± {r['ll_test_sd']:.4f} | {r['fresh_test']:.4f} ± {r['fresh_test_sd']:.4f} | "
              f"{r['fresh_val']:.4f} | " + " / ".join(f"{r[f'crps_{h}']:.0f}" for h in H4) + " | "
              + " / ".join(f"{r[f'cov_{h}']:.2f}" for h in H4) + " |")
    print("| E019 (grid, all routes) | −6.978 | | | 309 / 774 / 1,126 / 1,312 | ~0.77–0.80 |")
    print("\n### σ every 10 iterations\n")
    for n, r in rows.items():
        print(f"- {n}: {r['sigma_trace']}")

    rng = np.random.default_rng(0)
    out: dict = {"rows": rows, "paired": {}}
    ref = {}
    for name in ("baseline", "group_exit"):
        if (args.e023 / name / "val_scores.npz").exists():
            ref[f"E023 {name}"] = e023_scores(args.e023, name)
    base = {n: trip_scores(r["z"]) for n, r in runs.items()}
    comps = [(a, b) for a, b in (("held-s45", "plain-s45"), ("held-free", "plain-free"), ("held-free", "plain-s45"),
                                 ("held-free10", "plain-free10"), ("held-t-free", "held-free"), ("t-free", "plain-free"),
                                 ("prior-free", "plain-free"), ("held-prior-free", "held-free")) if a in base and b in base]
    comps += [(a, b) for a in base for b in ref]
    print("\n### Paired CRPS differences (a − b, ft; 95% bootstrap over test trips) at 60 / 300 / 600 / 900 s\n")
    for a, b in comps:
        ta, tb = base[a], base.get(b, ref.get(b))
        if tb is None or len(ta["crps"]) != len(tb["crps"]) or not np.array_equal(ta["n"], tb["n"]):
            print(f"- {a} − {b}: trips or targets differ, skipped")
            continue
        d = paired(ta, tb, rng)
        out["paired"][f"{a} - {b}"] = d
        print(f"- {a} − {b}: " + "; ".join(f"{v:+.0f} [{lo:+.0f}, {hi:+.0f}]" for v, lo, hi in d))
    (RUNS / "compare.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
