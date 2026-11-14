"""E031's per-shape test scores against E019 / E023 / E026 and constant speed, paired bootstrap
intervals between runs on the same test trips, the starts' validation choices, and sanity checks.

    uv run notebook/experiments/E031-particle-network-combined/compare.py [run ...]

Runs are folders under runs/ (default: every one with a summary.json). `e026` is E026's chosen fit
rescored with this commit's code on the same test trips (`run.sh ... e026`), so it pairs with the
E031 fits. E019 / E023 numbers are those shapes' rows from E026's compare.py (aggregates only: their
per-trip scores aren't saved).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RUNS = HERE / "runs"
HORIZONS = (60, 300, 600, 900)
TAIL_Z = 4.753
E019 = {"shp-4-55": (-6.978, (309, 774, 1126, 1312), (0.77, 0.79, 0.80, 0.79)),
        "shp-4-06": (-7.007, (320, 714, 928, 1017), (0.78, 0.77, 0.70, 0.61)),
        "shp-104-02": (-7.472, (423, 861, 1030, 1224), (0.71, 0.76, 0.75, 0.61)),
        "shp-104-52": (-6.694, (290, 731, 997, 1090), (0.63, 0.61, 0.61, 0.61))}
E023 = {"shp-4-55": (-6.926, (301, 765, 1111, 1298), (0.81, 0.80, 0.81, 0.82)),
        "shp-4-06": (-6.968, (314, 716, 949, 1050), (0.79, 0.76, 0.68, 0.59)),
        "shp-104-02": (-7.431, (423, 829, 946, 1051), (0.71, 0.78, 0.76, 0.63)),
        "shp-104-52": (-6.505, (258, 719, 1060, 1207), (0.77, 0.63, 0.61, 0.62))}
E026 = {"shp-4-55": (-6.932, (316, 785, 1155, 1351), (0.79, 0.81, 0.83, 0.84)),
        "shp-4-06": (-7.074, (374, 803, 1062, 1220), (0.78, 0.79, 0.72, 0.63)),
        "shp-104-02": (-7.247, (372, 1157, 1676, 2390), (0.75, 0.71, 0.64, 0.39)),
        "shp-104-52": (-6.498, (357, 802, 1133, 1312), (0.79, 0.59, 0.56, 0.50))}


def at(scores: list[dict], field: str) -> list[float]:
    by = {int(s["horizon_s"]): s for s in scores}
    return [float(by[h][field]) if h in by else float("nan") for h in HORIZONS]


def fmt(xs: list[float], f: str = ",.0f") -> str:
    return " / ".join(format(x, f) for x in xs)


def trip_table(run: Path, shape: str) -> dict[str, np.ndarray] | None:
    p = run / "shapes" / shape / "test_scores.npz"
    return dict(np.load(p)) if p.exists() else None


def paired(a: dict[str, np.ndarray], b: dict[str, np.ndarray], rng: np.random.Generator, reps: int = 4000
           ) -> list[tuple[float, float, float]]:
    """a − b over the same test trips (95% bootstrap over trips): log-lik per observation, then CRPS at HORIZONS."""
    assert (a["trip_id"] == b["trip_id"]).all() and (a["service_date"] == b["service_date"]).all()
    n_trips = len(a["n_obs"])
    idx = rng.integers(0, n_trips, (reps, n_trips))
    out = []
    la, lb = a["log_lik"].mean(0), b["log_lik"].mean(0)
    d = la - lb
    w = a["n_obs"].astype(float)
    point = d.sum() / w.sum()
    boot = d[idx].sum(1) / w[idx].sum(1)
    out.append((point, *np.percentile(boot, [2.5, 97.5])))
    hz = list(a["horizons"])
    for h in HORIZONS:
        k = hz.index(h)
        n = a["n"][:, k]
        if n.sum() == 0:
            out.append((math.nan, math.nan, math.nan))
            continue
        dc = a["crps"][:, k] - b["crps"][:, k]
        boot = dc[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
        out.append((dc.sum() / n.sum(), *np.percentile(boot, [2.5, 97.5])))
    return out


def main() -> None:
    runs = [RUNS / r for r in sys.argv[1:]] or sorted(p.parent for p in RUNS.glob("*/summary.json"))
    summaries = {r.name: json.loads((r / "summary.json").read_text()) for r in runs}
    rng = np.random.default_rng(0)

    print("## Starts and their validation choices\n")
    print("| run | start | validation log-lik | validation CRPS (mean 60–900 s) | σ ft | ε | r | step sd median |")
    print("|---|---|---|---|---|---|---|---|")
    for name, sm in summaries.items():
        for r in sm["starts"]:
            v = r.get("validation", {})
            f = r["fitted"]
            print(f"| {name} | {int(r['start'])}{' *' if int(r['start']) == sm['chosen_start'] else ''} | "
                  f"{v.get('mean', math.nan):.4f} ± {v.get('sd', math.nan):.4f} | "
                  f"{r.get('validation_crps', math.nan):.1f} | {f['sigma_ft']:.1f} | {f['outlier']:.4f} | "
                  f"{f['queue_exit_r']:.3f} | |")
        if "chosen_by" in sm:
            print(f"| {name} | chosen ({sm.get('select_by')}): {sm['chosen_start']}; by log-lik "
                  f"{sm['chosen_by']['loglik']}, by CRPS {sm['chosen_by']['crps']} | | | | | | |")

    print("\n## Test scores per shape (CRPS ft at 60 / 300 / 600 / 900 s; 80% coverage)\n")
    print("| shape | model | log-lik | CRPS | median bias | coverage |\n|---|---|---|---|---|---|")
    shapes = [sh["shape_id"] for sh in next(iter(summaries.values()))["shapes"]]
    for shape in shapes:
        for name, sm in summaries.items():
            sh = next((x for x in sm["shapes"] if x["shape_id"] == shape), None)
            if sh is None:
                continue
            p = sh["forecasts"]["particle"]
            print(f"| {shape} | {name} | {sh['log_lik']['test']['mean']:.3f} | {fmt(at(p, 'crps_ft'))} | "
                  f"{fmt(at(p, 'median_bias_ft'), '+,.0f')} | {fmt(at(p, 'coverage'), '.2f')} |")
        for label, ref in (("E019", E019), ("E023", E023), ("E026 (as logged)", E026)):
            ll, crps, cov = ref[shape]
            print(f"| | {label} | {ll:.3f} | {fmt(list(crps))} | | {fmt(list(cov), '.2f')} |")
        c = next(x for x in next(iter(summaries.values()))["shapes"] if x["shape_id"] == shape)
        print(f"| | constant speed | | {fmt(at(c['forecasts']['constant speed'], 'crps_ft'))} | | |")
    for name, sm in summaries.items():
        a = sm["forecasts_all"]["particle"]
        print(f"\n{name}, all shapes: log-lik {sm['log_lik_all']:.3f}; CRPS {fmt(at(a, 'crps_ft'))}; coverage "
              f"{fmt(at(a, 'coverage'), '.2f')}")

    names = list(summaries)
    print("\n## Paired differences over test trips (row − column run; 95% bootstrap over trips)\n")
    print("| shape | difference | log-lik / obs | CRPS 60 s | 300 s | 600 s | 900 s |\n|---|---|---|---|---|---|---|")
    for shape in shapes:
        for i, a_name in enumerate(names):
            for b_name in names[i + 1:]:
                a, b = trip_table(RUNS / a_name, shape), trip_table(RUNS / b_name, shape)
                if a is None or b is None:
                    continue
                cells = [f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]" if j == 0 else f"{pt:+.0f} [{lo:+.0f}, {hi:+.0f}]"
                         for j, (pt, lo, hi) in enumerate(paired(a, b, rng))]
                print(f"| {shape} | {a_name} − {b_name} | " + " | ".join(cells) + " |")

    print("\n## Sanity per shape\n")
    print("| run | shape | model min / observed min | eff. mph | P(hold) timepoints / others | Q median ft | "
          "P(red) median | step sd median / p90 / max | widest step 1e-6 (ft) |\n|---|---|---|---|---|---|---|---|---|")
    for name, sm in summaries.items():
        for sh in sm["shapes"]:
            holds = sh["p_hold"][1:]
            tp = [h["p_hold_fitted"] for h in holds if h["timepoint"]]
            other = [h["p_hold_fitted"] for h in holds if not h["timepoint"]]
            q = [r["q_fitted_ft"] for r in sh["queue"]["rows"]]
            pr = [r["p_red"] for r in sh["queue"]["rows"]]
            fs = sh["fitted_summary"]
            print(f"| {name} | {sh['shape_id']} | {sh['expected_time_s'] / 60:.1f} / {sh['observed_time_s'] / 60:.1f} | "
                  f"{fs['effective_mph_lw']:.1f} | {np.mean(tp) if tp else math.nan:.2f} / "
                  f"{np.mean(other) if other else math.nan:.2f} | {np.median(q):.0f} | {np.median(pr):.2f} | "
                  f"{fs.get('step_sigma_median', math.nan):.2f} / {fs.get('step_sigma_p90', math.nan):.2f} / "
                  f"{fs.get('step_sigma_max', math.nan):.2f} | {fs.get('tail_step_ft', math.nan):,.0f} |")

    print("\n## Shared parts of each chosen fit\n")
    for name in names:
        p = np.load(RUNS / name / "params.npz")
        line = f"- {name}: σ {float(p['fitted_sigma_ft']):.1f} ft, ε {float(p['fitted_outlier']):.4f}, r " \
               f"{float(p['fitted_queue_exit']):.3f}"
        if "fitted_obs_nu" in p and float(p["fitted_obs_nu"]) > 0:
            line += f", ν {float(p['fitted_obs_nu']):g}"
        if "fitted_accel_log_factor" in p and len(p["fitted_accel_log_factor"]):
            line += ", accel factors " + " ".join(f"{v:.2f}" for v in np.exp(p["fitted_accel_log_factor"]))
        if "fitted_tod_offset" in p:
            t = p["fitted_tod_offset"]
            line += (", tod offsets (×speed) weekday " + " ".join(f"{v:.2f}" for v in np.exp(t[:6]))
                     + "; weekend " + " ".join(f"{v:.2f}" for v in np.exp(t[6:])))
        if "fitted_speed_trip_tau" in p and float(p["fitted_speed_trip_tau"]) > 0:
            line += f", trip factor sd {float(p['fitted_speed_trip_tau']):.3f}"
        sig = p["fitted_seg_sigma"]
        line += (f"; step sd over groups median {np.median(sig):.2f}, p90 {np.percentile(sig, 90):.2f}, max "
                 f"{sig.max():.2f}; groups with sd > 0.8: {int((sig > 0.8).sum())} of {len(sig)}")
        print(line)


if __name__ == "__main__":
    main()
