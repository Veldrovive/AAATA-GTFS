"""E027: tables of the simulated and real runs, and the real runs against E019 / E023 / E024 on
the same test trips (paired bootstrap by trip; E024's `analyse.py` does the loading).

    uv run compare.py [--e023 DIR] > runs/compare.txt

Writes `runs/compare.json`.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RUNS = HERE / "runs"
spec = importlib.util.spec_from_file_location("e024", HERE.parent / "E024-particle-start-dependence" / "analyse.py")
assert spec is not None and spec.loader is not None
e024 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e024)
H4 = e024.H4
VARIANTS = ["plain", "trip", "ar", "both"]


def sim_tables() -> dict:
    out = {}
    print("## Simulated (shp-4-55 layout, 40 trips, σ held at 45 ft; truth σ_s 0.4 everywhere)\n")
    print("| data | fit | iter | σ_s median | σ_s 90% | σ_s max | widest step 1e-6 (ft) | τ_u | ρ | τ_z | r | a median |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for data in ("trip", "ar"):
        for fit in VARIANTS:
            f = RUNS / "sim" / f"{data}-{fit}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            cols = list(z["columns"])
            tr = z["trace"]
            out[f"{data}-{fit}"] = {c: tr[:, i].tolist() for i, c in enumerate(cols)}
            for it in (20, 40, len(tr)):
                r = tr[it - 1]
                v = dict(zip(cols, r))
                print(f"| {data} | {fit} | {it} | {v['sd_median']:.3f} | {v['sd_q90']:.3f} | {v['sd_max']:.3f} | "
                      f"{v['tail_ft']:.0f} | {v['tau_u']:.3f} | {v['rho']:.4f} | {v['tau_z']:.3f} | "
                      f"{v['queue_r']:.3f} | {v['queue_a_median']:.4f} |")
    return out


def real_tables(e023: Path) -> dict:
    out: dict = {}
    rows = {}
    trips = {}
    names = [f"{v}-{sig}{x}" for x in ("", "-ffbs") for sig in ("s45", "free") for v in VARIANTS]
    for name in names:
            v = name
            d = RUNS / "real" / name
            if not (d / "summary.json").exists():
                continue
            s = json.loads((d / "summary.json").read_text())
            z = dict(np.load(d / "start0.npz"))
            f = s["fitted_summary"]
            ll = s["log_lik"]
            fc = {x["horizon_s"]: x for x in s["forecasts"]["particle"]}
            tr = {k[6:]: z[k] for k in z if k.startswith("trace_")}
            n = len(tr["sigma_ft"])
            last = slice(max(n - 30, 0), n)
            rows[name] = {
                "sigma_ft": f["sigma_ft"], "outlier": f["outlier"], "sd_median": f["step_sd_median"],
                "sd_q90": f["step_sd_q90"], "tail_ft": f["step_tail_ft"], "tau_u": f["speed_trip_tau"],
                "rho": f["speed_ar_rho"], "tau_z": f["speed_ar_tau"], "queue_r": f["queue_exit_r"],
                "queue_a": f["queue_entry_a_median"], "eff_mph": f["effective_mph_lw"], "moving_mph": f["moving_mph_lw"],
                "q_med_ft": f["median_q_ft"], "p_red": f["p_red_median"], "p_stop": f["p_stop_median"],
                "ll_train": ll["train"]["mean"], "ll_val": ll["validation"]["mean"], "ll_test": ll["test"]["mean"],
                "ll_test_sd": ll["test"]["sd"],
                **{f"crps_{h}": fc[h]["crps_ft"] for h in H4}, **{f"cov_{h}": fc[h]["coverage"] for h in H4},
                **{f"bias_{h}": fc[h]["median_bias_ft"] for h in H4},
                "slope30_sd_q90": float(np.polyfit(np.arange(len(tr["step_sd_q90"][last])), tr["step_sd_q90"][last], 1)[0] * 30),
                "slope30_rho": float(np.polyfit(np.arange(len(tr["speed_ar_rho"][last])), tr["speed_ar_rho"][last], 1)[0] * 30),
                "slope30_tau_z": float(np.polyfit(np.arange(len(tr["speed_ar_tau"][last])), tr["speed_ar_tau"][last], 1)[0] * 30),
                "sec_per_iter": float(np.median(z["seconds"])), "ess": float(np.mean(z["ess"])),
            }
            out.setdefault("traces", {})[name] = {k: tr[k].tolist() for k in
                                                         ("sigma_ft", "step_sd_median", "step_sd_q90", "step_tail_ft",
                                                          "speed_trip_tau", "speed_ar_rho", "speed_ar_tau", "queue_r")}
            trips[name] = e024.particle_trip_scores(z)
    out["rows"] = rows
    print("\n## Real, shp-4-55 (60 training trips, N 200, 100 iterations), fitted\n")
    keys = ["sigma_ft", "outlier", "sd_median", "sd_q90", "tail_ft", "tau_u", "rho", "tau_z", "queue_r", "queue_a",
            "eff_mph", "moving_mph", "q_med_ft", "p_red", "p_stop", "slope30_sd_q90", "slope30_rho", "slope30_tau_z",
            "sec_per_iter", "ess"]
    print(table(rows, keys))
    print("\n## Real, scores (test: 216 trips; log-lik per observation)\n")
    keys = (["ll_train", "ll_val", "ll_test", "ll_test_sd"] + [f"crps_{h}" for h in H4] + [f"cov_{h}" for h in H4]
            + [f"bias_{h}" for h in H4])
    print(table(rows, keys))

    # Paired against E019 / E023 and E024's s25u, by trip.
    refs = {}
    if e023.exists():
        refs["E019"] = e024.baseline_scores(e023, "reference", 0)
        refs["E023"] = e024.baseline_scores(e023, "group_exit", 0)
    s25u = HERE.parent / "E024-particle-start-dependence" / "runs" / "shp-4-55" / "s25u" / "start0.npz"
    if s25u.exists():
        refs["E024 s25u"] = e024.particle_trip_scores(dict(np.load(s25u)))
    print("\n## Same test trips: summaries (log-lik, CRPS / coverage at 60 / 300 / 600 / 900 s)\n")
    allt = {**refs, **trips}
    out["summaries"] = {}
    for name, t in allt.items():
        sm = e024.summarise(t)
        out["summaries"][name] = sm
        print(f"- {name}: log-lik {sm['ll']:.3f}; CRPS " + " / ".join(f"{c:.0f}" for c in sm["crps"])
              + "; coverage " + " / ".join(f"{c:.2f}" for c in sm["coverage"]))
    rng = np.random.default_rng(0)
    out["paired"] = {}
    print("\n## Paired differences over test trips (a − b, 95% bootstrap interval)\n")
    pairs = [(f"{v}-{sig}{x}", "plain-" + sig) for x in ("", "-ffbs") for sig in ("s45", "free")
             for v in ("trip", "ar", "both")]
    pairs += [(name, ref) for name in trips for ref in refs]
    for a, b in pairs:
        if a not in allt or b not in allt:
            continue
        p = e024.paired(allt[a], allt[b], rng, n_boot=1000)
        out["paired"][f"{a} - {b}"] = p
        print(f"- {a} − {b}: " + "; ".join(f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" if k == "ll"
                                           else f"{k} {v[0]:+.0f} [{v[1]:+.0f}, {v[2]:+.0f}]" for k, v in p.items()))
    return out


def table(rows: dict, keys: list) -> str:
    out = ["| run | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, r in rows.items():
        cells = []
        for k in keys:
            v = r[k]
            cells.append(f"{v:.4f}" if (k.startswith(("ll_", "rho", "slope30_rho")) or k in ("outlier", "queue_a"))
                         else f"{v:.3f}" if k.startswith(("sd_", "tau", "cov_", "queue", "p_", "slope", "ess"))
                         else f"{v:.0f}" if k.startswith(("tail", "crps", "bias", "q_med")) else f"{v:.1f}")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e023", type=Path, default=e024.E023)
    a = ap.parse_args()
    out = {"sim": sim_tables(), "real": real_tables(a.e023)}
    (RUNS / "compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
