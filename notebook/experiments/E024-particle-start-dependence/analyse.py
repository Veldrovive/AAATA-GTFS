"""E024: tables of every run (θ, traces, scores), Monte Carlo spread against start spread, and the
comparison with E019 / E023 on the same test trips (paired bootstrap by trip).

    uv run analyse.py [--e023 DIR] > runs/analysis.txt

`--e023`: E023's `runs/test` folder with its per-trip `val_scores.npz` (kept in the E023
worktree, not committed). Shapes 0 and 1 there are `shp-4-55` and `shp-4-06`; their trips and
forecast targets are this experiment's test trips and targets in the same order (checked:
per-trip observation counts and per-horizon forecast counts are identical). Writes
`runs/analysis.json` and `runs/<shape>/traces.png`.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from aaata_gtfs.model.particle.params import ParticleParams

RUNS = Path(__file__).parent / "runs"
E023 = Path("/scratch4/home/adempst/projects/AAATA-GTFS/.claude/worktrees/bridge-cse_01GiPBNFWcVWPV34ChjGzLtv/"
            "notebook/experiments/E023-full-network-queue-exit/runs/test")
SHAPE_INDEX = {"shp-4-55": 0, "shp-4-06": 1}
H4 = [60, 300, 600, 900]
STARTS = ["s10u", "s25u", "s50u", "s100u", "s150u", "s50pert", "s25obs", "s150obs"]


def theta_row(p: ParticleParams, timepoint: np.ndarray, lengths: np.ndarray) -> dict[str, float]:
    w = lengths / lengths.sum()
    tp = timepoint.copy()
    tp[0] = False  # the first stop holds from the prior's view
    others = ~timepoint
    others[0] = False
    return {
        "sigma_ft": p.sigma_ft, "outlier": p.outlier,
        "eff_mph": float(p.effective_speed_mph() @ w), "moving_mph": float(p.moving_speed_mph() @ w),
        "step_logsd_med": float(np.median(p.seg_sigma)), "step_logsd_max": float(p.seg_sigma.max()),
        "queue_r": p.queue_exit, "queue_a_med": float(np.median(p.seg_queue[1:])),
        "p_red_med": float(np.median(p.p_red)), "red_mean_s_med": float(np.median(p.mean_red_s())), "tau": p.red_tau,
        "q_med_ft": float(np.median(p.median_red_q_ft())), "s_q": p.red_q_sigma,
        "p_stop_med": float(np.median(p.p_stop[1:])), "dwell_s_med": float(np.median(p.mean_dwell_s()[1:])),
        "p_hold_tp": float(p.p_hold[tp].mean()) if tp.any() else float("nan"),
        "p_hold_other": float(p.p_hold[others].mean()),
    }


def load_run(folder: Path) -> dict | None:
    if not (folder / "summary.json").exists():
        return None
    s = json.loads((folder / "summary.json").read_text())
    z = dict(np.load(folder / "start0.npz"))
    p = ParticleParams.from_dict(z, "fitted_")
    ph = s["p_hold"]
    timepoint = np.array([r["timepoint"] for r in ph], dtype=bool)
    row = theta_row(p, timepoint, np.ones(len(p.seg_mu)))
    # Length-weighted speeds, as the run computed them on its layout.
    row["eff_mph"] = s["fitted_summary"]["effective_mph_lw"]
    row["moving_mph"] = s["fitted_summary"]["moving_mph_lw"]
    fc = {f["horizon_s"]: f for f in s["forecasts"]["particle"]}
    ll = s["log_lik"]
    row.update({
        "ll_train": ll["train"]["mean"], "ll_val": ll["validation"]["mean"], "ll_val_sd": ll["validation"]["sd"],
        "ll_test": ll["test"]["mean"], "ll_test_sd": ll["test"]["sd"],
        **{f"crps_{h}": fc[h]["crps_ft"] for h in H4}, **{f"cov_{h}": fc[h]["coverage"] for h in H4},
        **{f"mae_{h}": fc[h]["median_abs_ft"] for h in H4}, **{f"bias_{h}": fc[h]["median_bias_ft"] for h in H4},
    })
    tr = {k[len("trace_"):]: v for k, v in z.items() if k.startswith("trace_")}
    n = len(tr["sigma_ft"])
    last = slice(max(n - 100, 0), n)
    for k in ("sigma_ft", "effective_speed_mph", "queue_r", "p_hold"):
        y = tr[k][last]
        row[f"slope100_{k}"] = float(np.polyfit(np.arange(len(y)), y, 1)[0] * 100) if len(y) > 2 else float("nan")
    row["sec_per_iter"] = float(np.median(z["seconds"]))
    row["ess"] = float(np.mean(z["ess"]))
    row["changed_last10"] = float(np.mean(z["changed"][-10:]))
    return {"row": row, "z": z, "summary": s, "params": p, "traces": tr}


def baseline_scores(e023: Path, name: str, shape: int) -> dict:
    d = np.load(e023 / name / "val_scores.npz")
    m = d["shape_of_trip"] == shape
    rows = m[d["trip_of_row"]]
    tr_index = np.cumsum(m) - 1
    trip = tr_index[d["trip_of_row"][rows]]
    n_trips = int(m.sum())
    out = {"ll": d["log_lik"][m], "n_obs": d["n_obs"][m]}
    for k, src in (("crps", "crps"), ("err", "median_error"), ("inside", "inside")):
        v = d[src][rows].astype(float)
        ok = np.isfinite(d["crps"][rows])
        s = np.zeros((n_trips, 4))
        np.add.at(s, trip, np.where(ok, v, 0.0))
        out[k] = s
    cnt = np.zeros((n_trips, 4))
    np.add.at(cnt, trip, np.isfinite(d["crps"][rows]))
    out["n"] = cnt
    out["abs_err"] = None
    return out


def particle_trip_scores(z: dict) -> dict:
    hz = list(z["horizons"])
    cols = [hz.index(h) for h in H4]
    return {"ll": z["test_ll"].mean(0), "n_obs": z["test_n_obs"].astype(float),
            "crps": z["test_trip_crps"][:, cols], "err": z["test_trip_err"][:, cols],
            "inside": z["test_trip_inside"][:, cols], "n": z["test_trip_n"][:, cols]}


def summarise(t: dict) -> dict:
    return {"ll": float(t["ll"].sum() / t["n_obs"].sum()),
            "crps": (t["crps"].sum(0) / t["n"].sum(0)).tolist(), "bias": (t["err"].sum(0) / t["n"].sum(0)).tolist(),
            "coverage": (t["inside"].sum(0) / t["n"].sum(0)).tolist()}


def paired(a: dict, b: dict, rng: np.random.Generator, n_boot: int = 2000) -> dict:
    """a − b, with 95% bootstrap intervals over trips."""
    n = len(a["ll"])
    idx = rng.integers(0, n, (n_boot, n))

    def stat(t: dict, i: np.ndarray) -> np.ndarray:
        return np.concatenate([[t["ll"][i].sum() / t["n_obs"][i].sum()], t["crps"][i].sum(0) / t["n"][i].sum(0)])

    full = stat(a, np.arange(n)) - stat(b, np.arange(n))
    boots = np.stack([stat(a, i) - stat(b, i) for i in idx])
    lo, hi = np.quantile(boots, [0.025, 0.975], 0)
    names = ["ll"] + [f"crps_{h}" for h in H4]
    return {k: [float(full[j]), float(lo[j]), float(hi[j])] for j, k in enumerate(names)}


def fmt(v: float, k: str) -> str:
    if k.startswith(("ll_", "slope100_p_hold", "slope100_queue_r")) or k in ("outlier", "queue_a_med", "ess",
                                                                              "changed_last10"):
        return f"{v:.4f}"
    if k.startswith(("p_", "cov_", "s_q", "tau", "queue_r", "step_logsd")):
        return f"{v:.3f}"
    return f"{v:.1f}"


def table(rows: dict[str, dict], keys: list[str]) -> str:
    out = ["| run | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, r in rows.items():
        out.append(f"| {name} | " + " | ".join(fmt(r[k], k) for k in keys) + " |")
    return "\n".join(out)


def plot_traces(runs: dict[str, dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ["sigma_ft", "effective_speed_mph", "queue_r", "queue_a", "p_red", "median_red_q_ft", "p_stop",
            "p_hold", "outlier_placeholder"][:8]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, k in zip(axes.ravel(), keys):
        for name, r in runs.items():
            ax.plot(r["traces"][k], label=name, lw=1)
        ax.set_title(k)
        ax.set_xlabel("SAEM iteration")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--e023", type=Path, default=E023)
    parser.add_argument("--runs", type=Path, default=RUNS)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    result: dict = {}
    for shape, si in SHAPE_INDEX.items():
        folder = args.runs / shape
        if not folder.exists():
            continue
        runs = {}
        for d in sorted(p for p in folder.iterdir() if p.is_dir()):
            r = load_run(d)
            if r is not None:
                runs[d.name] = r
            elif (d / "crashed_0.npz").exists():
                c = np.load(d / "crashed_0.npz")
                n_it = int(c["iterations"])
                print(f"{shape}/{d.name}: CrossingCapExceeded after {n_it} iterations; last σ "
                      f"{float(c['last_sigma_ft']):.2f} ft, effective speed {float(c['trace_effective_speed_mph'][-1]):.1f} mph, "
                      f"queue r {float(c['last_queue_exit']):.3f}")
                result.setdefault(shape, {}).setdefault("crashed", {})[d.name] = {
                    "iterations": n_it, "sigma_ft": float(c["last_sigma_ft"]),
                    "sigma_trace_every_20": c["trace_sigma_ft"][::20].tolist()}
            else:
                print(f"{shape}/{d.name}: no summary (failed?)")
        if not runs:
            continue
        rows = {k: v["row"] for k, v in runs.items()}
        best_file = folder / "best_start.txt"
        best = best_file.read_text().strip() if best_file.exists() else max(
            (k for k in rows if k in STARTS), key=lambda k: rows[k]["ll_val"])
        print(f"\n## {shape} (best start by validation: {best})\n")
        print("### Fitted θ\n")
        print(table(rows, ["sigma_ft", "outlier", "eff_mph", "moving_mph", "step_logsd_med", "step_logsd_max", "queue_r",
                           "queue_a_med", "p_red_med", "red_mean_s_med", "tau", "q_med_ft", "s_q", "p_stop_med",
                           "dwell_s_med", "p_hold_tp", "p_hold_other"]))
        print("\n### Log-likelihood per observation (bootstrap filter, 2,000 particles, 3 repeats) and test forecasts\n")
        print(table(rows, ["ll_train", "ll_val", "ll_val_sd", "ll_test", "ll_test_sd", "crps_60", "crps_300",
                           "crps_600", "crps_900", "cov_60", "cov_600", "cov_900", "bias_600", "bias_900"]))
        print("\n### Convergence (change over the last 100 iterations) and mixing\n")
        print(table(rows, ["slope100_sigma_ft", "slope100_effective_speed_mph", "slope100_queue_r", "slope100_p_hold",
                           "sec_per_iter", "ess", "changed_last10"]))
        starts = [k for k in STARTS if k in rows]
        if len(starts) > 2:
            val = np.array([rows[k]["ll_val"] for k in starts])
            test = np.array([rows[k]["ll_test"] for k in starts])
            c600 = np.array([rows[k]["crps_600"] for k in starts])
            from scipy.stats import spearmanr
            rho = float(spearmanr(val, test).statistic)
            rho_c = float(spearmanr(val, -c600).statistic)
            print(f"\nstarts: Spearman(validation, test log-lik) {rho:+.2f}; Spearman(validation log-lik, −CRPS 600 s) "
                  f"{rho_c:+.2f}; best on test log-lik: {starts[int(np.argmax(test))]}; best on test CRPS 600 s: "
                  f"{starts[int(np.argmin(c600))]}; validation choice: {best}")
            result.setdefault(shape, {})["rank"] = {"spearman_val_test": rho, "spearman_val_crps600": rho_c,
                                                    "best_test_ll": starts[int(np.argmax(test))],
                                                    "best_test_crps600": starts[int(np.argmin(c600))], "chosen": best}
            keys = ["sigma_ft", "outlier", "eff_mph", "moving_mph", "step_logsd_med", "queue_r", "queue_a_med",
                    "p_red_med", "red_mean_s_med", "tau", "q_med_ft", "s_q", "p_stop_med", "dwell_s_med", "p_hold_tp",
                    "p_hold_other", "ll_val", "ll_test", "crps_60", "crps_600", "crps_900"]
            spread = {}
            for group, names in (("starts", starts),
                                 ("seeds of the best", [n for n in (best, f"{best}-mc1", f"{best}-mc2") if n in rows]),
                                 ("seeds of s50u", [n for n in ("s50u", "s50u-mc1") if n in rows])):
                if len(names) > 1:
                    spread[group] = {k: [float(np.min([rows[n][k] for n in names])), float(np.max([rows[n][k] for n in names]))]
                                     for k in keys}
            print("\n### Range (min – max) across starts and across sampler seeds\n")
            print("| | " + " | ".join(spread) + " |\n|---" * 1 + "|---" * len(spread) + "|")
            for k in keys:
                print(f"| {k} | " + " | ".join(f"{fmt(v[k][0], k)} – {fmt(v[k][1], k)}" for v in spread.values()) + " |")
            result.setdefault(shape, {})["spread"] = spread
        # Against E019 (reference) / E023 on the same trips.
        if args.e023.exists():
            base = {n: baseline_scores(args.e023, n, si) for n in ("reference", "group_exit")}
            parts = {"E019 (E023 reference)": base["reference"], "E023 group_exit": base["group_exit"]}
            for name in [best] + [k for k in rows if k != best]:
                parts[name] = particle_trip_scores(runs[name]["z"])
            print("\n### Test set against E019 / E023 (same trips, same targets)\n")
            print("| model | log-lik | CRPS 60 / 300 / 600 / 900 s | bias 600 / 900 s | coverage 60 / 600 / 900 s |\n"
                  "|---|---|---|---|---|")
            summ = {}
            for name, t in parts.items():
                s = summarise(t)
                summ[name] = s
                print(f"| {name} | {s['ll']:.4f} | " + " / ".join(f"{v:.0f}" for v in s["crps"]) + " | "
                      + " / ".join(f"{v:+.0f}" for v in s["bias"][2:]) + " | "
                      + " / ".join(f"{s['coverage'][j]:.2f}" for j in (0, 2, 3)) + " |")
            cs = {f["horizon_s"]: f for f in runs[best]["summary"]["constant_speed"]["forecasts"]}
            print(f"| constant speed | | " + " / ".join(f"{cs[h]['crps_ft']:.0f}" for h in H4) + " | "
                  + " / ".join(f"{cs[h]['median_bias_ft']:+.0f}" for h in (600, 900)) + " | |")
            pair = {}
            for other in ("E019 (E023 reference)", "E023 group_exit"):
                pair[other] = paired(parts[best], parts[other], rng)
                d = pair[other]
                print(f"\n{best} − {other} (95% bootstrap over {len(parts[best]['ll'])} trips): log-lik "
                      f"{d['ll'][0]:+.3f} [{d['ll'][1]:+.3f}, {d['ll'][2]:+.3f}]; CRPS "
                      + "; ".join(f"{h} s {d[f'crps_{h}'][0]:+.0f} [{d[f'crps_{h}'][1]:+.0f}, {d[f'crps_{h}'][2]:+.0f}]"
                                  for h in H4))
            result.setdefault(shape, {}).update(test=summ, paired=pair,
                                                constant_speed={h: cs[h]["crps_ft"] for h in H4})
        result.setdefault(shape, {})["rows"] = rows
        plot_traces({k: v for k, v in runs.items() if k in STARTS or k.endswith(("-long", "-mc1"))},
                    folder / "traces.png")
    (args.runs / "analysis.json").write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
