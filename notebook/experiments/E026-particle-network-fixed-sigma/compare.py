"""E026's per-shape test scores against E019 / E023 and constant speed, and sanity checks of the fit.

    uv run notebook/experiments/E026-particle-network-fixed-sigma/compare.py [runs/net]

The E019 / E023 numbers are those shapes' rows of E019's log and E023's per-trip test scores
(`group_exit`), on the same test trips (README, "Reference scores").
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
HORIZONS = (60, 300, 600, 900)
# shape: (log-lik, CRPS at HORIZONS, coverage at HORIZONS)
E019 = {"shp-4-55": (-6.978, (309, 774, 1126, 1312), (0.77, 0.79, 0.80, 0.79)),
        "shp-4-06": (-7.007, (320, 714, 928, 1017), (0.78, 0.77, 0.70, 0.61)),
        "shp-104-02": (-7.472, (423, 861, 1030, 1224), (0.71, 0.76, 0.75, 0.61)),
        "shp-104-52": (-6.694, (290, 731, 997, 1090), (0.63, 0.61, 0.61, 0.61))}
E023 = {"shp-4-55": (-6.926, (301, 765, 1111, 1298), (0.81, 0.80, 0.81, 0.82)),
        "shp-4-06": (-6.968, (314, 716, 949, 1050), (0.79, 0.76, 0.68, 0.59)),
        "shp-104-02": (-7.431, (423, 829, 946, 1051), (0.71, 0.78, 0.76, 0.63)),
        "shp-104-52": (-6.505, (258, 719, 1060, 1207), (0.77, 0.63, 0.61, 0.62))}


def at(scores: list[dict], field: str) -> list[float]:
    by = {int(s["horizon_s"]): s for s in scores}
    return [float(by[h][field]) for h in HORIZONS]


def main() -> None:
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs" / "net"
    summary = json.loads((run / "summary.json").read_text())
    params = np.load(run / "params.npz")
    print(f"chosen start {summary['chosen_start']}; shared σ {float(params['fitted_sigma_ft']):.1f} ft, "
          f"ε {float(params['fitted_outlier']):.4f}, r {float(params['fitted_queue_exit']):.3f}, "
          f"τ {float(params['fitted_red_tau']):.3f}, s_Q {float(params['fitted_red_q_sigma']):.3f}")
    for r in summary["starts"]:
        f, v = r["fitted"], r.get("validation", {})
        print(f"  start {int(r['start'])}: validation {v.get('mean', float('nan')):.4f}, σ {f['sigma_ft']:.1f}, "
              f"ε {f['outlier']:.4f}, r {f['queue_exit_r']:.3f}, a median {f['queue_entry_a_median']:.4f}")

    print("\n| shape | model | log-lik | CRPS 60 / 300 / 600 / 900 s | median abs error | bias | coverage |")
    print("|---|---|---|---|---|---|---|")
    for sh in summary["shapes"]:
        name = sh["shape_id"]
        fc = sh["forecasts"]
        p, c = fc["particle"], fc["constant speed"]
        print(f"| {name} | E026 particle (σ 45 ft) | {sh['log_lik']['test']['mean']:.3f} | "
              f"{' / '.join(f'{x:,.0f}' for x in at(p, 'crps_ft'))} | "
              f"{' / '.join(f'{x:,.0f}' for x in at(p, 'median_abs_ft'))} | "
              f"{' / '.join(f'{x:+,.0f}' for x in at(p, 'median_bias_ft'))} | "
              f"{' / '.join(f'{x:.2f}' for x in at(p, 'coverage'))} |")
        for label, ref in (("E019", E019), ("E023", E023)):
            ll, crps, cov = ref[name]
            print(f"| | {label} | {ll:.3f} | {' / '.join(f'{x:,}' for x in crps)} | | | "
                  f"{' / '.join(f'{x:.2f}' for x in cov)} |")
        print(f"| | constant speed | | {' / '.join(f'{x:,.0f}' for x in at(c, 'crps_ft'))} | | "
              f"{' / '.join(f'{x:+,.0f}' for x in at(c, 'median_bias_ft'))} | |")
    a = summary["forecasts_all"]
    print(f"\nall four shapes: log-lik {summary['log_lik_all']:.3f}; CRPS "
          f"{' / '.join(f'{x:,.0f}' for x in at(a['particle'], 'crps_ft'))} (constant speed "
          f"{' / '.join(f'{x:,.0f}' for x in at(a['constant speed'], 'crps_ft'))}); coverage "
          f"{' / '.join(f'{x:.2f}' for x in at(a['particle'], 'coverage'))}")

    # Sanity: end-to-end times, holds at timepoints, queue positions, outliers; sharing.
    print("\n| shape | model min (no holds) | observed min | eff. mph | P(hold) timepoints / others | "
          "Q median ft (lights) | P(red) median | outliers (train) |")
    print("|---|---|---|---|---|---|---|---|")
    rows_by_route: dict[str, set[int]] = {}
    for sh in summary["shapes"]:
        name = sh["shape_id"]
        holds = sh["p_hold"][1:]
        tp = [h["p_hold_fitted"] for h in holds if h["timepoint"]]
        other = [h["p_hold_fitted"] for h in holds if not h["timepoint"]]
        q = [r["q_fitted_ft"] for r in sh["queue"]["rows"]]
        pr = [r["p_red"] for r in sh["queue"]["rows"]]
        print(f"| {name} | {sh['expected_time_s'] / 60:.1f} | {sh['observed_time_s'] / 60:.1f} | "
              f"{sh['fitted_summary']['effective_mph_lw']:.1f} | "
              f"{np.mean(tp) if tp else float('nan'):.2f} ({len(tp)}) / {np.mean(other) if other else float('nan'):.2f} "
              f"({len(other)}) | {np.median(q):.0f} | {np.median(pr):.2f} | {sh.get('train_outlier_share', float('nan')):.1%} |")
        rows_by_route.setdefault(sh["route_id"], set()).update(params[f"{name}_segment_row"].tolist())
    if len(rows_by_route) == 2:
        a_rows, b_rows = rows_by_route.values()
        both = a_rows & b_rows
        lengths = params["group_length_ft"]
        print(f"\ngroups driven by both routes: {len(both)} of {len(a_rows | b_rows)} "
              f"({lengths[list(both)].sum() / 5280:.1f} of {lengths[list(a_rows | b_rows)].sum() / 5280:.1f} mi)")


if __name__ == "__main__":
    main()
