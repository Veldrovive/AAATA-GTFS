"""E021: the single test-set confirmation. Scores saved fits on the held-out *test* trips of the
same routes (the 25% split chosen first, never used by E019 or E021 until now), as
`val_scores.npz` files under `runs/test/<name>/`, for `compare.py --half all`.

    uv run score_test.py --device cuda:0 --max-gpu-gb 20 reference baseline group_exit
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from e021lib import HORIZONS, TripScores, add_setup_args, load_setup, score_shapes  # pyrefly: ignore[missing-import]
from fit_variant import VARIANTS, route_of  # pyrefly: ignore[missing-import]
from prototype import ClassForward, VariantParams  # pyrefly: ignore[missing-import]

RUNS = Path(__file__).parent / "runs"
#: Which variant each run folder is.
RUN_VARIANT = {"reference": "baseline", "baseline": "baseline", "group_exit": "group_exit", "sigma2": "sigma2",
               "regime2": "regime2", "trip3": "trip3"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_setup_args(parser)
    parser.add_argument("--routes", default="4,104,22,25,28,43", help="comma-separated, or all")
    parser.add_argument("--runs-dir", type=Path, default=RUNS, help="folder holding the run folders (default: E021's runs/)")
    parser.add_argument("runs", nargs="+", choices=RUN_VARIANT)
    args = parser.parse_args()
    setup = load_setup(args.data_path, args.init, args.device, args.max_gpu_gb)
    routes = {route_of(d.key) for d in setup.data} if args.routes == "all" else set(args.routes.split(","))
    ids = [i for i, d in enumerate(setup.data) if route_of(d.key) in routes]
    test = {i: setup.data[i].test for i in ids}
    print(f"{len(ids)} shapes, {sum(len(t) for t in test.values())} test trips", flush=True)
    for name in args.runs:
        spec = VARIANTS[RUN_VARIANT[name]]
        params = VariantParams(setup.params, spec)
        params.load_state_dict(torch.load(args.runs_dir / name / "best.pt", map_location=setup.device))
        models = {i: ClassForward(setup.data[i].model.layout, device=setup.device) for i in ids}
        views = {i: params.view(setup.layouts[setup.data[i].key]) for i in ids}
        sigma = float(params.base.constrained()["sigma_ft"].detach())
        scores: TripScores = score_shapes(setup, ids, test, models.__getitem__, views.__getitem__, HORIZONS,
                                          6e7 / spec.n_classes, sigma_ft=sigma)
        out = args.runs_dir / "test" / name
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "val_scores.npz", allow_pickle=False, report_trip=np.ones(len(scores.log_lik), dtype=bool),
                            **{k: getattr(scores, k) for k in ("shape_of_trip", "log_lik", "n_obs", "trip_of_row", "crps",
                                                                "median_error", "inside", "pred_var", "error_sq")})
        t = scores.table()
        print(f"{name}: test log-lik {scores.log_lik_mean():.4f}; CRPS {np.round(t['crps'], 1).tolist()}", flush=True)


if __name__ == "__main__":
    main()
