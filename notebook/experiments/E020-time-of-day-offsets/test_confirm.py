"""E020: the single test-set confirmation of the recommended option.

Scores E019 (zero offsets) and the recommended option, `route_group_1e4` (global +
route × hour + group × Fourier-2, weekday / weekend, λ 1e4) in mode `half`, κ 1, on
every held-out test trip (the 25% chosen first, seed 0; untouched until now), and
saves both for `paired.py --test`. Run once.

Usage (from the repo root):
    uv run python notebook/experiments/E020-time-of-day-offsets/test_confirm.py cuda:0
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs.model.evaluate import code_version
from e020_common import (  # pyrefly: ignore[missing-import]
    HEADER, all_trips, constant_speed_records, load_parameters, prepare, save_records, score_trips, table_row,
    trip_table,
)
from glm_offsets import build_exposure, centre, fit_glm, group_eta, offsets_from  # pyrefly: ignore[missing-import]
from run_options import options  # pyrefly: ignore[missing-import]
from tv_forward import Offsets  # pyrefly: ignore[missing-import]

R = Path(__file__).parent / "runs"
OPTION, MODE, KAPPA = "route_group_1e4", "half", 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("device")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 20e9 / torch.cuda.get_device_properties(device).total_memory), device)
    print(f"code: {code_version()}", flush=True)
    prepared = prepare()
    exp = build_exposure(prepared)
    params = load_parameters(prepared, device)
    c = {k: v.detach().cpu().numpy() for k, v in params.constrained().items()}
    per_shape = [s.test for s in prepared.shapes]
    n = len(all_trips(per_shape))
    print(f"test set: {n} trips", flush=True)
    opt = options(prepared, exp, OPTION)[0]
    _, coefs = fit_glm(exp, opt.components)
    eta = centre(group_eta(opt.components, coefs, prepared.rows.n_groups), exp)
    offsets = offsets_from(eta, c["move_probs"], c["queue_entry"], float(c["queue_exit"]), MODE, KAPPA, device)
    print(HEADER)
    constant = constant_speed_records(prepared, per_shape)
    print(table_row("constant speed (test)", constant), flush=True)
    for label, off in (("reference", Offsets.zeros(prepared.rows.n_groups, device)), ("option", offsets)):
        t0 = time.time()
        records, ll, nobs = score_trips(prepared, params, per_shape, off, device, chunk=16)
        table = trip_table(records, n)
        name = "E019 reference (test)" if label == "reference" else f"{opt.name} [{MODE} κ{KAPPA:g}] (test)"
        print(table_row(name, table, float(ll.sum() / nobs.sum())), f"[{time.time() - t0:.0f} s]", flush=True)
        if label == "reference":
            save_records(R / "test_reference.npz", records, ll, nobs, {"name": np.array(name)})
        else:
            np.savez(R / f"test_option_{OPTION}_{MODE}.npz", name=name, sum_crps=table.sum_crps,
                     sum_abs=table.sum_abs, sum_err=table.sum_err, sum_inside=table.sum_inside, count=table.count,
                     ll=ll, nobs=nobs)


if __name__ == "__main__":
    main()
