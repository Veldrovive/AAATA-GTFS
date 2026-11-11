"""E021 part B: fit one variant on a subset of routes, warm-started from E019, and score it.

Two stages of minibatch Adam, as `fit_network_adam` samples (shapes in proportion to
their training observations): first only the variant's new parameters (E019 frozen),
then, optionally, everything. After each `--val-every` steps the forecast CRPS at
600 s on the *selection* half of the validation trips (odd positions in each shape's
list) picks the iterate; the other half (*report*) is never used to choose, so it
scores the result without selection bias. `--joint-steps 0 --extras-steps 0` with
`--variant baseline` rescores the reference.

    uv run fit_variant.py --variant regime2 --routes 4,104,22,25,28,43 --out runs/regime2 --device cuda:0
"""
import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch

from aaata_gtfs.model.data import make_batch
from aaata_gtfs.model.evaluate import code_version
from aaata_gtfs.model.fit import n_scored
from aaata_gtfs.model.network_params import cost_batches
from e021lib import HORIZONS, TripScores, add_setup_args, load_setup, score_shapes  # pyrefly: ignore[missing-import]
from prototype import ClassForward, VariantParams, VariantSpec  # pyrefly: ignore[missing-import]

VARIANTS = {
    "baseline": VariantSpec("baseline"),
    "group_exit": VariantSpec("group_exit", group_queue_exit=True),
    "regime2": VariantSpec("regime2", n_classes=2, switching=True),
    "trip3": VariantSpec("trip3", n_classes=3, tilt_scale=0.3),
    "trip5": VariantSpec("trip5", n_classes=5, tilt_scale=0.4),
    "sigma2": VariantSpec("sigma2", still_sigma=True),
    "k5": VariantSpec("k5"),  # with --max-advance 5
}


def route_of(key: str) -> str:
    return key.rsplit(":", 1)[-1].split("-")[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_setup_args(parser)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--routes", default="4,104,22,25,28,43", help="comma-separated, or all")
    parser.add_argument("--max-advance", type=int, default=3)
    parser.add_argument("--extras-steps", type=int, default=60, help="Adam steps on the new parameters only")
    parser.add_argument("--joint-steps", type=int, default=200, help="Adam steps on everything")
    parser.add_argument("--extras-lr", type=float, default=0.05)
    parser.add_argument("--joint-lr", type=float, default=0.0125)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shapes", type=int, default=4, help="shapes per minibatch")
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--max-cost", type=float, default=1.2e8, help="cells × seconds per pass (divided by the classes)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"command: {shlex.join(sys.argv)}\ncode: {code_version()}", flush=True)
    spec = VARIANTS[args.variant]
    setup = load_setup(args.data_path, args.init, args.device, args.max_gpu_gb, args.max_advance)
    routes = {route_of(d.key) for d in setup.data} if args.routes == "all" else set(args.routes.split(","))
    ids = [i for i, d in enumerate(setup.data) if route_of(d.key) in routes]
    print(f"{len(ids)} shapes of routes {sorted(routes)}: {sum(len(setup.data[i].train) for i in ids)} training, "
          f"{sum(len(setup.data[i].val) for i in ids)} validation trips", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    params = VariantParams(setup.params, spec)
    models = {i: ClassForward(setup.data[i].model.layout, device=setup.device) for i in ids}
    views = {i: params.view(setup.layouts[setup.data[i].key]) for i in ids}
    # The report and selection halves of the validation trips, by position in each shape's list.
    select = {i: setup.data[i].val[1::2] for i in ids}
    report = {i: setup.data[i].val[0::2] for i in ids}
    all_val = {i: setup.data[i].val for i in ids}
    max_cost = args.max_cost / spec.n_classes
    sigma = lambda: float(params.base.constrained()["sigma_ft"].detach())  # noqa: E731

    def crps_select() -> float:
        s = score_shapes(setup, ids, select, models.__getitem__, views.__getitem__, np.array([600]), max_cost, sigma_ft=sigma())
        return float(s.table(np.array([600]))["crps"][0])

    weights = np.array([n_scored(setup.data[i].train) for i in ids], dtype=float)
    scale_n = weights.sum()
    weights = weights / weights.sum()
    rng = np.random.default_rng(args.seed)
    per_shape = max(args.batch_size // args.shapes, 1)
    extras = [p for n, p in params.named_parameters() if not n.startswith("base.")]
    base_params = list(params.base.parameters())
    best_score, best_state = crps_select(), {k: v.detach().clone() for k, v in params.state_dict().items()}
    print(f"start: selection-half CRPS 600 s {best_score:.1f}", flush=True)

    def run_stage(name: str, steps: int, lr: float, trainable: list[torch.nn.Parameter]) -> None:
        nonlocal best_score, best_state
        if steps == 0 or not trainable:
            return
        for p in params.parameters():
            p.requires_grad_(any(p is q for q in trainable))
        opt = torch.optim.Adam(trainable, lr=lr)
        t0 = time.time()
        for it in range(steps):
            opt.zero_grad()
            total = 0.0
            for i in rng.choice(ids, args.shapes, replace=True, p=weights):
                i = int(i)
                train = setup.data[i].train
                trips = [train[j] for j in rng.choice(len(train), min(per_shape, len(train)), replace=False)]
                denom = max(n_scored(trips), 1) * args.shapes
                for batch in cost_batches(trips, models[i].layout.n_cells, max_cost):
                    loss = -models[i].log_likelihood(views[i], make_batch(batch)).sum() / denom
                    loss.backward()
                    total += float(loss.detach())
            penalty = params.penalty() / scale_n
            if penalty.requires_grad:
                penalty.backward()
            opt.step()
            if it % 10 == 0:
                print(f"{name} {it}: minibatch log-lik {-total:.4f}  penalty {float(penalty):.5f}  ({time.time() - t0:.0f} s)", flush=True)
            if (it + 1) % args.val_every == 0 or it + 1 == steps:
                score = crps_select()
                improved = score < best_score
                if improved:
                    best_score, best_state = score, {k: v.detach().clone() for k, v in params.state_dict().items()}
                print(f"{name} step {it + 1}: selection-half CRPS 600 s {score:.1f}"
                      f"{' (best)' if improved else ''}", flush=True)

    t0 = time.time()
    run_stage("extras", args.extras_steps if extras else 0, args.extras_lr, extras)
    run_stage("joint", args.joint_steps, args.joint_lr, base_params + extras)
    print(f"fitted in {time.time() - t0:.0f} s", flush=True)
    params.load_state_dict(best_state)
    torch.save(best_state, args.out / "best.pt")

    # Final scores on all validation trips (halves marked), for the comparison table.
    scores: TripScores = score_shapes(setup, ids, all_val, models.__getitem__, views.__getitem__, HORIZONS, max_cost, sigma_ft=sigma())
    is_report = np.concatenate([np.arange(len(all_val[i])) % 2 == 0 for i in ids if all_val[i]])
    np.savez_compressed(args.out / "val_scores.npz", allow_pickle=False, report_trip=is_report,
                        **{k: getattr(scores, k) for k in ("shape_of_trip", "log_lik", "n_obs", "trip_of_row", "crps", "median_error", "inside", "pred_var", "error_sq")})
    t = scores.table()
    print("all validation trips (report and selection halves):")
    print("  log-lik per observation", round(scores.log_lik_mean(), 4))
    for k in ("n", "crps", "median_abs", "bias", "coverage", "var_ratio"):
        print(f"  {k}: {np.array(t[k]).round(3).tolist()}", flush=True)

    # Parameter plausibility.
    with torch.no_grad():
        c = {k: v.detach().cpu().numpy() for k, v in params.base.constrained().items()}
        info: dict[str, object] = {"sigma_ft": float(c["sigma_ft"]), "outlier": float(c["outlier"]),
                                   "mean_queue_s": 1 / float(c["queue_exit"])}
        if spec.n_classes > 1:
            info |= {"tilt": params.class_tilt().cpu().tolist(), "gamma": params.class_gamma().cpu().tolist(), "prior": params.prior().cpu().tolist()}
            switch = params.switch()
            if switch is not None:
                info |= {"switch": switch.cpu().tolist(), "mean_dur_s": [float(1 / switch[0, 1]), float(1 / switch[1, 0])]}
        if spec.still_sigma:
            info["sigma_still_ft"] = float(views[ids[0]].constrained()["sigma_still"])
        exit_ = params.group_exit()
        if exit_ is not None:
            info["group_queue_s_percentiles"] = (1 / np.percentile(exit_.cpu().numpy(), [90, 75, 50, 25, 10])).round(1).tolist()
        print("parameters:", json.dumps(info), flush=True)
    (args.out / "summary.json").write_text(json.dumps({"variant": args.variant, "best_select_crps": best_score, "info": info,
                                                       "code": code_version(), "command": shlex.join(sys.argv)}, indent=1))


if __name__ == "__main__":
    main()
