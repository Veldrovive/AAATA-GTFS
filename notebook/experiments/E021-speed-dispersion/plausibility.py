"""E021: parameter plausibility of the per-group queue exit fit against the reference and the baseline.

Only groups that the fit moved (exit deviation not 0, i.e. driven by the routes in the subset)
are summarised. Reads the saved state dicts only (CPU).

    uv run plausibility.py > runs/plausibility.log
"""
from pathlib import Path

import numpy as np
import torch

from e021lib import BEST_PT  # pyrefly: ignore[missing-import]

RUNS = Path(__file__).parent / "runs"
CELL_MPH = 25 / (5280 / 3600)


def load(path: Path) -> dict[str, np.ndarray]:
    return {k: v.cpu().numpy() for k, v in torch.load(path, map_location="cpu").items()}


def sig(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def moving_mph(state: dict[str, np.ndarray], prefix: str = "") -> np.ndarray:
    logits = state[prefix + "move_logits"]
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return (p * np.arange(p.shape[1])).sum(1) * CELL_MPH


def main() -> None:
    ref = load(BEST_PT)
    base = load(RUNS / "baseline" / "best.pt")
    ge = load(RUNS / "group_exit" / "best.pt")
    delta = ge["exit_delta"]
    used = np.abs(delta) > 1e-4
    exit_global = sig(ge["base.queue_exit_logit"])
    exit_g = sig(ge["base.queue_exit_logit"] + delta)[used]
    entry_ref, entry_ge = sig(ref["queue_logit"])[used], sig(ge["base.queue_logit"])[used]
    print(f"groups moved by the fit: {used.sum()} of {len(delta)}")
    print(f"global mean queue: reference {1 / sig(ref['queue_exit_logit']):.1f} s, baseline "
          f"{1 / sig(base['base.queue_exit_logit']):.1f} s, group_exit {1 / exit_global:.1f} s")
    qs = [5, 25, 50, 75, 95]
    print("per-group mean queue (s), percentiles", qs, np.percentile(1 / exit_g, qs).round(1).tolist())
    print("exit deviation on the logit scale (prior sd 0.7): sd", round(float(delta[used].std()), 3),
          "range", round(float(delta[used].min()), 2), round(float(delta[used].max()), 2))
    print("queue entry per s, percentiles: reference", np.percentile(entry_ref, qs).round(4).tolist(),
          "group_exit", np.percentile(entry_ge, qs).round(4).tolist())
    occ_ref = entry_ref / (entry_ref + sig(ref["queue_exit_logit"]))
    occ_ge = entry_ge / (entry_ge + exit_g)
    print("stationary share of time queued, percentiles: reference", np.percentile(occ_ref, qs).round(3).tolist(),
          "group_exit", np.percentile(occ_ge, qs).round(3).tolist())
    mph_ref, mph_ge = moving_mph(ref)[used], moving_mph(ge, "base.")[used]
    print("moving-state speed (mph), percentiles: reference", np.percentile(mph_ref, qs).round(1).tolist(),
          "group_exit", np.percentile(mph_ge, qs).round(1).tolist())
    print("speed including queue (mph), median: reference", round(float(np.median(mph_ref * (1 - occ_ref))), 1),
          "group_exit", round(float(np.median(mph_ge * (1 - occ_ge))), 1))
    short, long_ = 1 / exit_g < 20, 1 / exit_g > 45
    print(f"groups with mean queue < 20 s: {short.sum()}, > 45 s: {long_.sum()}; their entry median "
          f"{np.median(entry_ge[short]) if short.any() else float('nan'):.4f} / {np.median(entry_ge[long_]) if long_.any() else float('nan'):.4f}")
    print("correlation of log mean queue with log entry:",
          round(float(np.corrcoef(np.log(1 / exit_g), np.log(entry_ge))[0, 1]), 2))
    sigma = lambda s, k: 2 + float(np.exp(s[k]))  # noqa: E731
    print(f"sigma (ft): reference {sigma(ref, 'log_sigma'):.1f}, baseline {sigma(base, 'base.log_sigma'):.1f}, "
          f"group_exit {sigma(ge, 'base.log_sigma'):.1f}")


if __name__ == "__main__":
    main()
