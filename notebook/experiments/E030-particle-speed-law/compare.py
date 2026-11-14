"""E030: the variants' fits and test scores side by side, with paired bootstraps over test trips.

Usage (from the repository root): uv run notebook/experiments/E030-particle-speed-law/compare.py
Reads runs/<variant>/summary.json and start0.npz; writes runs/compare.txt.
"""

import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).parent / "runs"
VARIANTS = ("baseline", "shrink", "regimes", "tod", "regimes_tod", "baseline_s1", "tod_s1")
HORIZONS = (60, 300, 600, 900)
E019 = {"log_lik": -6.978, 60: 309, 300: 774, 600: 1126, 900: 1312}


def main() -> None:
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    runs = {v: (json.loads((RUNS / v / "summary.json").read_text()), dict(np.load(RUNS / v / "start0.npz")))
            for v in VARIANTS if (RUNS / v / "summary.json").exists()}
    out("## Fits (θ at iteration 100)\n")
    out("| variant | step sd median / p90 / length-weighted | widest 1e-6 step tail ft (segment-max) | "
        "queue a median / r | ε | P(red) median, Q median ft | P(slow) median / lw, shift | tod offsets |")
    out("|---|---|---|---|---|---|---|---|")
    for v, (s, _) in runs.items():
        f = s["fitted_summary"]
        tod = ", ".join(f"{x:+.2f}" for x in f.get("tod_offset", [])) or "–"
        reg = (f"{f['regime_p_median']:.2f} / {f['regime_p_lw']:.2f}, {f['regime_shift']:+.2f} "
               f"(×{np.exp(f['regime_shift']):.2f})" if f["regime_p_median"] == f["regime_p_median"] else "–")
        out(f"| {v} | {f['step_sigma_median']:.2f} / {f['step_sigma_p90']:.2f} / {f['step_sigma_lw']:.2f} | "
            f"{f['step_tail_ft']:,.0f} | {f['queue_entry_a_median']:.3f} / {f['queue_exit_r']:.3f} | "
            f"{f['outlier']:.3f} | {f['p_red_median']:.2f}, {f['median_q_ft']:.0f} | {reg} | {tod} |")
    out("\n## Step spreads over the iterations (median / p90 of σ_s; widest 1e-6 tail, ft)\n")
    its = (1, 10, 25, 50, 75, 100)
    out("| variant | " + " | ".join(f"iter {i}" for i in its) + " |")
    out("|---|" + "---|" * len(its))
    for v, (_, z) in runs.items():
        cells = [f"{z['trace_step_sigma_median'][i - 1]:.2f} / {z['trace_step_sigma_p90'][i - 1]:.2f}; "
                 f"{z['trace_step_tail_ft'][i - 1]:,.0f}" for i in its]
        out(f"| {v} | " + " | ".join(cells) + " |")
    out("\n## Test scores (216 trips, 17,391 observations; E019's test trips)\n")
    out("| model | log-lik train / val / test (sd) | CRPS 60 / 300 / 600 / 900 s | bias 600 / 900 s | "
        "coverage 60 / 300 / 600 / 900 s |")
    out("|---|---|---|---|---|")
    out(f"| E019 (grid network) | – / – / {E019['log_lik']:.3f} | {E019[60]} / {E019[300]} / {E019[600]} / {E019[900]}"
        " | +407 / +681 | 0.77 / – / 0.80 / 0.79 |")
    for v, (s, _) in runs.items():
        ll = s["log_lik"]
        fc = {r["horizon_s"]: r for r in s["forecasts"]["particle"]}
        out(f"| {v} | {ll['train']['mean']:.3f} / {ll['validation']['mean']:.3f} / {ll['test']['mean']:.3f} "
            f"({ll['test']['sd']:.3f}) | " + " / ".join(f"{fc[h]['crps_ft']:.0f}" for h in HORIZONS) + " | "
            + " / ".join(f"{fc[h]['median_bias_ft']:+.0f}" for h in (600, 900)) + " | "
            + " / ".join(f"{fc[h]['coverage']:.2f}" for h in HORIZONS) + " |")
    if runs:
        s = next(iter(runs.values()))[0]
        cs = {r["horizon_s"]: r for r in s["forecasts"]["constant speed"]}
        out("| constant speed | | " + " / ".join(f"{cs[h]['crps_ft']:.0f}" for h in HORIZONS) + " | "
            + " / ".join(f"{cs[h]['median_bias_ft']:+.0f}" for h in (600, 900)) + " | |")
    if "baseline" in runs:
        out("\n## Against baseline, paired over test trips (95% bootstrap, 2,000 resamples)\n")
        out("| variant | Δ log-lik per obs | Δ CRPS 60 s | 300 s | 600 s | 900 s |")
        out("|---|---|---|---|---|---|")
        _, zb = runs["baseline"]
        rng = np.random.default_rng(0)
        n_trips = len(zb["test_n_obs"])
        boot = rng.integers(0, n_trips, (2000, n_trips))
        hs = list(zb["horizons"])
        for v, (_, z) in runs.items():
            if v == "baseline":
                continue
            cells = []
            nobs = zb["test_n_obs"].astype(float)
            d_ll = z["test_ll"].mean(0) - zb["test_ll"].mean(0)  # [B] per-trip log-lik differences (mean of repeats)
            est = d_ll.sum() / nobs.sum()
            bs = d_ll[boot].sum(1) / nobs[boot].sum(1)
            cells.append(f"{est:+.4f} [{np.quantile(bs, 0.025):+.4f}, {np.quantile(bs, 0.975):+.4f}]")
            for h in HORIZONS:
                k = hs.index(h)
                n = zb["test_trip_n"][:, k]
                d = z["test_trip_crps"][:, k] - zb["test_trip_crps"][:, k]
                est = d.sum() / n.sum()
                bs = d[boot].sum(1) / np.maximum(n[boot].sum(1), 1)
                cells.append(f"{est:+.1f} [{np.quantile(bs, 0.025):+.1f}, {np.quantile(bs, 0.975):+.1f}]")
            out(f"| {v} | " + " | ".join(cells) + " |")
    if "baseline_s1" in runs and "tod_s1" in runs:
        out("\n## Sampler seed 1: tod_s1 against baseline_s1 (paired, as above)\n")
        out("| Δ log-lik per obs | Δ CRPS 60 s | 300 s | 600 s | 900 s |")
        out("|---|---|---|---|---|")
        out("| " + " | ".join(paired(runs["baseline_s1"][1], runs["tod_s1"][1])) + " |")
    (RUNS / "compare.txt").write_text("\n".join(lines) + "\n")


def paired(zb: dict[str, np.ndarray], z: dict[str, np.ndarray]) -> list[str]:
    """`z` − `zb` per test trip: log-lik per observation and CRPS per horizon, with 95% bootstrap intervals."""
    rng = np.random.default_rng(0)
    n_trips = len(zb["test_n_obs"])
    boot = rng.integers(0, n_trips, (2000, n_trips))
    hs = list(zb["horizons"])
    nobs = zb["test_n_obs"].astype(float)
    d_ll = z["test_ll"].mean(0) - zb["test_ll"].mean(0)
    bs = d_ll[boot].sum(1) / nobs[boot].sum(1)
    cells = [f"{d_ll.sum() / nobs.sum():+.4f} [{np.quantile(bs, 0.025):+.4f}, {np.quantile(bs, 0.975):+.4f}]"]
    for h in HORIZONS:
        k = hs.index(h)
        n = zb["test_trip_n"][:, k]
        d = z["test_trip_crps"][:, k] - zb["test_trip_crps"][:, k]
        bs = d[boot].sum(1) / np.maximum(n[boot].sum(1), 1)
        cells.append(f"{d.sum() / n.sum():+.1f} [{np.quantile(bs, 0.025):+.1f}, {np.quantile(bs, 0.975):+.1f}]")
    return cells


if __name__ == "__main__":
    main()
