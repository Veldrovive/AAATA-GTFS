"""E029: compare the runs (`runs/<name>/summary.json`, `start0.npz`) with each other and with E019.

Paired bootstraps over the 216 test trips: each variant minus `base`, for the held-out
log-likelihood per observation and the CRPS at 60 / 300 / 600 / 900 s.
Usage: uv run notebook/experiments/E029-particle-stops-signals/compare.py
"""

import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).parent / "runs"
NAMES = ("base", "accel", "early", "both", "accel16", "accel0", "both0", "base_s1", "accel_s1", "early_s1", "both_s1",
         "accel0_s1")
HORIZONS = (60, 300, 600, 900)
E019 = {"log_lik": -6.978, "crps": (309, 774, 1126, 1312)}


def load(name: str) -> tuple[dict, dict] | None:
    d = RUNS / name
    if not (d / "summary.json").exists():
        return None
    return json.loads((d / "summary.json").read_text()), dict(np.load(d / "start0.npz"))


def crps_at(summary: dict, h: int, key: str = "crps_ft") -> float:
    return next(s[key] for s in summary["forecasts"]["particle"] if s["horizon_s"] == h)


def per_trip(arr: dict) -> dict[str, np.ndarray]:
    ll = np.logaddexp.reduce(arr["test_ll"], 0) - np.log(arr["test_ll"].shape[0])  # [B] likelihood-scale mean
    out = {"ll": ll, "n_obs": arr["test_n_obs"].astype(float)}
    hs = arr["horizons"]
    for h in HORIZONS:
        k = int(np.flatnonzero(hs == h)[0])
        out[f"crps_{h}"] = arr["test_trip_crps"][:, k]
        out[f"n_{h}"] = arr["test_trip_n"][:, k]
    return out


def boot(a: dict, b: dict, num: str, den: str, rng: np.random.Generator, n: int = 2000) -> tuple[float, float, float]:
    """Paired bootstrap over trips of Σ a[num] / Σ a[den] − Σ b[num] / Σ b[den] (same trips, same denominators)."""
    m = len(a[num])
    est = a[num].sum() / a[den].sum() - b[num].sum() / b[den].sum()
    idx = rng.integers(0, m, (n, m))
    d = a[num][idx].sum(1) / a[den][idx].sum(1) - b[num][idx].sum(1) / b[den][idx].sum(1)
    return float(est), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> None:
    runs = {n: r for n in NAMES if (r := load(n)) is not None}
    print("| run | test log-lik | CRPS 60 / 300 / 600 / 900 s | coverage 60 / 300 / 600 / 900 | bias 600 s |")
    print("|---|---|---|---|---|")
    print(f"| E019 | {E019['log_lik']:.3f} | {' / '.join(str(c) for c in E019['crps'])} | | |")
    for n, (s, _) in runs.items():
        ll = s["log_lik"]["test"]
        print(f"| {n} | {ll['mean']:.4f} ± {ll['sd']:.4f} | "
              + " / ".join(f"{crps_at(s, h):.0f}" for h in HORIZONS) + " | "
              + " / ".join(f"{crps_at(s, h, 'coverage'):.2f}" for h in HORIZONS)
              + f" | {crps_at(s, 600, 'median_bias_ft'):+.0f} |")
    print("\n| run | step sd median / p90 / max | widest-step 1e-6 tail ft | r | a median | P(red) | Q median ft | "
          "P(stop) | dwell s | ε | validation log-lik |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for n, (s, _) in runs.items():
        f = s["fitted_summary"]
        print(f"| {n} | {f['step_sigma_median']:.3f} / {f['step_sigma_p90']:.3f} / {f['step_sigma_max']:.3f} | "
              f"{f['tail_step_ft']:.0f} | {f['queue_exit_r']:.3f} | {f['queue_entry_a_median']:.4f} | "
              f"{f['p_red_median']:.2f} | {f['median_q_ft']:.0f} | {f['p_stop_median']:.2f} | "
              f"{f['dwell_s_median']:.1f} | {f['outlier']:.4f} | {s['log_lik']['validation']['mean']:.4f} |")
    for n, (s, _) in runs.items():
        f = s["fitted_summary"]
        if "accel_factor" in f:
            print(f"\n{n}: acceleration factors (a = 0 … K - 1): " + ", ".join(f"{v:.3f}" for v in f["accel_factor"]))
            start = s["starts"][0]
            print(f"  (started at {start.get('accel_start_ftps2', float('nan'))} ft/s² from rest to 30 ft/s)")
        if "p_stop_early_median" in f:
            rows = s["p_hold"]
            tp = [r for r in rows if r["timepoint"] and r["stop"] > 0]
            other = [r for r in rows if not r["timepoint"] and r["stop"] > 0]
            for label, rr in (("timepoints", tp), ("other stops", other)):
                if not rr:
                    continue
                m = lambda k: np.mean([r[k] for r in rr])  # noqa: E731
                print(f"{n} {label} ({len(rr)}): P(dwell) late {m('p_stop_fitted'):.2f} early "
                      f"{m('p_stop_early_fitted'):.2f}; mean dwell late {m('dwell_s_fitted'):.1f} s early "
                      f"{m('dwell_s_early_fitted'):.1f} s; p_hold {m('p_hold_fitted'):.2f}; "
                      f"arrivals {m('arrivals'):.1f}, early {m('early_arrivals'):.1f}, early dwells {m('early_dwells'):.1f}")
    for n, (s, _) in runs.items():
        rows = s["p_hold"]
        tp = [r for r in rows if r["timepoint"] and r["stop"] > 0]
        if tp:
            print(f"{n}: timepoints' p_hold mean {np.mean([r['p_hold_fitted'] for r in tp]):.2f}, "
                  f"mean dwell (late) {np.mean([r['dwell_s_fitted'] for r in tp]):.1f} s")
    print("\nCRPS by forecast origin (60 / 300 / 600 / 900 s; n at 60 s)")
    for n, (s, _) in runs.items():
        bo = s["starts"][0].get("forecasts_by_origin", {})
        for cls, sc in bo.items():
            by_h = {x["horizon_s"]: x for x in sc}
            print(f"  {n:6s} {cls:12s} " + " / ".join(f"{by_h[h]['crps_ft']:.0f}" for h in HORIZONS)
                  + f"  (n {by_h[60]['n']})")
    for ref, suffix in (("base", ""), ("base_s1", "_s1")):
        if ref not in runs:
            continue
        rng = np.random.default_rng(0)
        b = per_trip(runs[ref][1])
        print(f"\npaired over test trips, variant − {ref} (95% bootstrap):")
        for n, (_, arr) in runs.items():
            if n == ref or n.endswith("_s1") != bool(suffix):
                continue
            a = per_trip(arr)
            parts = [f"log-lik {boot(a, b, 'll', 'n_obs', rng)[0]:+.4f} "
                     f"[{boot(a, b, 'll', 'n_obs', rng)[1]:+.4f}, {boot(a, b, 'll', 'n_obs', rng)[2]:+.4f}]"]
            for h in HORIZONS:
                est, lo, hi = boot(a, b, f"crps_{h}", f"n_{h}", rng)
                parts.append(f"CRPS {h} s {est:+.0f} [{lo:+.0f}, {hi:+.0f}]")
            print(f"  {n}: " + "; ".join(parts))


if __name__ == "__main__":
    main()
