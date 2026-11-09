"""E020 stage 1: score the E019 reference (zero offsets) through the time-varying
forward pass on the validation sample, all validation trips, and a training sample.

Usage (from the repo root):
    uv run python notebook/experiments/E020-time-of-day-offsets/score_reference.py DEVICE [--smoke]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs.model.evaluate import code_version
from e020_common import (  # pyrefly: ignore[missing-import]
    HEADER, Prepared, all_trips, constant_speed_records, load_parameters, means, prepare, save_records, score_trips,
    table_row, train_sample, trip_table, val_sample,
)
from tv_forward import Offsets  # pyrefly: ignore[missing-import]

R = Path(__file__).parent / "runs"


def run(name: str, prepared: Prepared, per_shape: list, device: torch.device, chunk: int, out: Path) -> None:
    params = load_parameters(prepared, device)
    zero = Offsets.zeros(prepared.rows.n_groups, device)
    t0 = time.time()
    records, ll, nobs = score_trips(prepared, params, per_shape, zero, device, chunk=chunk)
    n_trips = len(all_trips(per_shape))
    table = trip_table(records, n_trips)
    print(HEADER)
    print(table_row(f"E019 reference ({name})", table, float(ll.sum() / nobs.sum())), f"[{time.time() - t0:.0f} s]", flush=True)
    print("E019 log, 533 sample at best (step 200): CRPS 60/300/600/900 325/823/1023/998, ll -7.0141")
    constant = constant_speed_records(prepared, per_shape)
    print(table_row(f"constant speed ({name})", constant), flush=True)
    m = means(table)
    print(f"{name}: per-horizon counts {m['n'].astype(int).tolist()}", flush=True)
    save_records(out, records, ll, nobs, {
        "constant_sum_crps": constant.sum_crps, "constant_sum_err": constant.sum_err, "constant_count": constant.count,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("device")
    parser.add_argument("--smoke", action="store_true", help="Check against E019 on two shapes, then stop")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 20e9 / torch.cuda.get_device_properties(device).total_memory), device)
    print(f"code: {code_version()}", flush=True)
    prepared = prepare()
    print(f"{len(prepared.shapes)} shapes, {prepared.rows.n_groups} groups, "
          f"train trips {sum(len(s.train) for s in prepared.shapes)}, val {sum(len(s.val) for s in prepared.shapes)}",
          flush=True)
    sample = val_sample(prepared)
    print("validation sample:", sum(len(t) for t in sample), "trips", flush=True)
    R.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        short = [t if i < 4 else [] for i, t in enumerate(sample)]
        run("smoke, 4 shapes", prepared, short, device, 4, Path("/tmp/e020/smoke.npz"))
        # Exactness check: the zero-offset forward equals the production forward (log-likelihood) on one shape.
        from aaata_gtfs.model.data import make_batch
        from aaata_gtfs.model.forward import ForwardModel
        s = next(sh for sh, t in zip(prepared.shapes, sample) if t)
        trips = next(t for t in sample if t)[:3]
        params = load_parameters(prepared, device)
        with torch.no_grad():
            from tv_forward import TimeVaryingForward  # pyrefly: ignore[missing-import]
            from e020_common import clocks  # pyrefly: ignore[missing-import]
            ref = ForwardModel(s.nl.layout, device).log_likelihood(params.view(s.nl), make_batch(trips))
            tv = TimeVaryingForward(s.nl, device).log_likelihood_tv(params.view(s.nl), make_batch(trips),
                                                                    clocks(trips, device),
                                                                    Offsets.zeros(prepared.rows.n_groups, device))
        print("max |ll difference| per trip, reference vs zero-offset:", float((ref - tv).abs().max()), flush=True)
        return
    run("val533", prepared, sample, device, 8, R / "reference_val533.npz")
    run("val_all", prepared, [s.val for s in prepared.shapes], device, 8, R / "reference_val_all.npz")
    run("train1200", prepared, train_sample(prepared, 1200), device, 8, R / "reference_train1200.npz")
    print("done", np.datetime64("now"), flush=True)


if __name__ == "__main__":
    main()
