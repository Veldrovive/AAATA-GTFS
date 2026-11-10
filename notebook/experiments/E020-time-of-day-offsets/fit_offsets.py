"""E020 stage 3: fit time-of-day offsets end to end, through the chain's likelihood.

E019's parameters stay frozen; only the offsets are learned, by minibatch Adam on the
training trips (no validation days, no test set), from zero. Offsets are
`global(hour × day) + route(hour × day) + group(fourier × day)`, separately for the
tilt of the movement distribution and the queue-entry logit (`--params`), with ridge
penalties (`--lam-*`, in units of summed log-likelihood). Scored on E019's 533 validation
trips every `--val-every` steps; ends on the best CRPS at 600 s.

Usage (from the repo root):
    uv run python notebook/experiments/E020-time-of-day-offsets/fit_offsets.py cuda:0 --name NAME
"""

import argparse
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from aaata_gtfs.model.data import make_batch
from aaata_gtfs.model.evaluate import code_version
from aaata_gtfs.model.fit import n_scored
from aaata_gtfs.model.network_params import cost_batches
from e020_common import (  # pyrefly: ignore[missing-import]
    HEADER, HORIZONS, Prepared, all_trips, clocks, load_parameters, load_records, paired_bootstrap, prepare,
    save_records, score_trips, table_row, trip_table, val_sample,
)
from glm_offsets import build_exposure, time_basis  # pyrefly: ignore[missing-import]
from run_options import dominant_routes  # pyrefly: ignore[missing-import]
from tv_forward import Offsets, TimeVaryingForward  # pyrefly: ignore[missing-import]

R = Path(__file__).parent / "runs"


class OffsetParams(nn.Module):
    """Linear-in-basis offset tables (see the module docstring)."""

    def __init__(self, n_groups: int, routes: np.ndarray, kinds: set[str], parts: set[str], device: torch.device,
                 dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.register_buffer("hourly", torch.as_tensor(time_basis("hourly", 2), dtype=dtype))
        self.register_buffer("fourier", torch.as_tensor(time_basis("fourier-2", 2), dtype=dtype))
        self.register_buffer("routes", torch.as_tensor(routes, dtype=torch.long))
        self.hourly: Tensor
        self.fourier: Tensor
        self.routes: Tensor
        self.n_groups = n_groups
        self.kinds = kinds
        self.parts = parts
        kh, kf, n_routes = self.hourly.shape[1], self.fourier.shape[1], int(routes.max()) + 1
        for part in sorted(parts):
            if "global" in kinds:
                self.register_parameter(f"{part}_global", nn.Parameter(torch.zeros(kh, dtype=dtype)))
            if "route" in kinds:
                self.register_parameter(f"{part}_route", nn.Parameter(torch.zeros(n_routes, kh, dtype=dtype)))
            if "group" in kinds:
                self.register_parameter(f"{part}_group", nn.Parameter(torch.zeros(n_groups, kf, dtype=dtype)))
        self.to(device)

    def table(self, part: str) -> Tensor:
        """`[T, G]` for `tilt` or `queue`; zeros when the part isn't fitted."""
        t = torch.zeros(self.hourly.shape[0], self.n_groups, dtype=self.hourly.dtype, device=self.hourly.device)
        if part not in self.parts:
            return t
        if "global" in self.kinds:
            t = t + (self.hourly @ getattr(self, f"{part}_global"))[:, None]
        if "route" in self.kinds:
            t = t + (self.hourly @ getattr(self, f"{part}_route").T).T[self.routes].T
        if "group" in self.kinds:
            t = t + self.fourier @ getattr(self, f"{part}_group").T
        return t

    def offsets(self) -> Offsets:
        return Offsets(self.table("tilt"), self.table("queue"))

    def penalty(self, lam_global: float, lam_route: float, lam_group: float) -> Tensor:
        total = torch.zeros((), dtype=self.hourly.dtype, device=self.hourly.device)
        lam = {"global": lam_global, "route": lam_route, "group": lam_group}
        for name, p in self.named_parameters():
            total = total + lam[name.split("_")[1]] * (p**2).sum()
        return total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("device")
    parser.add_argument("--name", required=True)
    parser.add_argument("--kinds", default="global,route,group")
    parser.add_argument("--params", default="tilt,queue", help="which of tilt, queue to fit")
    parser.add_argument("--lam-global", type=float, default=1.0)
    parser.add_argument("--lam-route", type=float, default=100.0)
    parser.add_argument("--lam-group", type=float, default=1000.0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--shapes", type=int, default=4)
    parser.add_argument("--per-shape", type=int, default=8)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="One training step, no validation or saving, then stop")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 20e9 / torch.cuda.get_device_properties(device).total_memory), device)
    print(f"command: {shlex.join(sys.argv)}\ncode: {code_version()}", flush=True)
    prepared: Prepared = prepare()
    exp = build_exposure(prepared)
    base = load_parameters(prepared, device)
    for p in base.parameters():
        p.requires_grad_(False)
    offsets = OffsetParams(prepared.rows.n_groups, dominant_routes(exp), set(args.kinds.split(",")),
                           set(args.params.split(",")), device)
    n_train_obs = sum(n_scored(s.train) for s in prepared.shapes)
    print(f"{sum(p.numel() for p in offsets.parameters()):,} offset parameters; {n_train_obs:,} training observations",
          flush=True)
    run = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(project="aaata-gtfs", name=f"E020-{args.name}", config=vars(args))
        run.define_metric("opt_step")
        run.define_metric("*", step_metric="opt_step")
        print(f"wandb run: {run.url}", flush=True)

    sample = val_sample(prepared)
    n_val = len(all_trips(sample))
    ref_records, ref_ll, ref_nobs, _ = load_records(R / "reference_val533.npz")
    ref_table = trip_table(ref_records, n_val)
    print(HEADER)
    print(table_row("E019 reference", ref_table, float(ref_ll.sum() / ref_nobs.sum())), flush=True)

    def validate(step: int) -> float:
        t0 = time.time()
        with torch.no_grad():
            records, ll, nobs = score_trips(prepared, base, sample, offsets.offsets(), device, chunk=16)
        table = trip_table(records, n_val)
        print(table_row(f"step {step}", table, float(ll.sum() / nobs.sum())), f"[{time.time() - t0:.0f} s]", flush=True)
        crps = table.sum_crps.sum(0) / table.count.sum(0)
        if run is not None:
            run.log({"opt_step": float(step), "val/log_lik": float(ll.sum() / nobs.sum()),
                     **{f"val/crps_{h}s": float(c) for h, c in zip(HORIZONS, crps)}})
        validate.last = (records, ll, nobs, table)  # type: ignore[attr-defined]
        return float(crps[2])

    out = R / f"fit_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf") if args.smoke else validate(0)
    best_state = {k: v.detach().clone() for k, v in offsets.state_dict().items()}
    best_result = None if args.smoke else validate.last  # type: ignore[attr-defined]
    since = 0
    opt = torch.optim.Adam(offsets.parameters(), lr=args.lr)
    rng = np.random.default_rng(0)
    weights = np.array([n_scored(s.train) for s in prepared.shapes], dtype=float)
    weights /= weights.sum()
    models = [TimeVaryingForward(s.nl, device) for s in prepared.shapes]
    views = [base.view(s.nl) for s in prepared.shapes]
    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        total = 0.0
        n_shapes = args.shapes
        for i in rng.choice(len(prepared.shapes), n_shapes, replace=True, p=weights):
            s = prepared.shapes[int(i)]
            trips = [s.train[int(j)] for j in rng.choice(len(s.train), min(args.per_shape, len(s.train)), replace=False)]
            scale = max(n_scored(trips), 1) * n_shapes
            for batch in cost_batches(trips, s.nl.layout.n_cells, 1.2e8):
                ll = models[int(i)].log_likelihood_tv(views[int(i)], make_batch(batch), clocks(batch, device),
                                                      offsets.offsets())
                loss = -ll.sum() / scale
                loss.backward()
                total += loss.item()
        penalty = offsets.penalty(args.lam_global, args.lam_route, args.lam_group) / n_train_obs
        penalty.backward()
        opt.step()
        if args.smoke:
            print(f"smoke: step took {time.time() - t0:.0f} s, minibatch log-lik {-total:.4f}, "
                  f"penalty {penalty.item():.5f}, peak GPU {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB", flush=True)
            return
        if step % 10 == 0:
            print(f"step {step}: minibatch log-lik {-total:.4f}, penalty {penalty.item():.5f}, {time.time() - t0:.0f} s",
                  flush=True)
            if run is not None:
                run.log({"opt_step": float(step), "train/minibatch_log_lik": -total, "train/penalty": penalty.item()})
        if step % args.val_every == 0:
            score = validate(step)
            if score < best * (1 - 0.002):
                best, since = score, 0
                best_state = {k: v.detach().clone() for k, v in offsets.state_dict().items()}
                best_result = validate.last  # type: ignore[attr-defined]
                torch.save(best_state, out / "best_offsets.pt")
            else:
                since += 1
                if since >= args.patience:
                    print(f"plateau at step {step}", flush=True)
                    break
    offsets.load_state_dict(best_state)
    torch.save(best_state, out / "best_offsets.pt")
    assert best_result is not None  # always, past the smoke test's return
    records, ll, nobs, table = best_result
    print(f"best CRPS at 600 s: {best:.1f} ft")
    print(table_row(f"E020 fit {args.name}", table, float(ll.sum() / nobs.sum())), flush=True)
    point, lo, hi = paired_bootstrap(table, ref_table, n_boot=1000)
    ref = ref_table.sum_crps.sum(0) / ref_table.count.sum(0)
    print("Δ CRPS vs reference: " + "; ".join(
        f"{h}s {100 * point[k] / ref[k]:+.1f}% ({100 * lo[k] / ref[k]:+.1f}, {100 * hi[k] / ref[k]:+.1f})"
        for k, h in enumerate(HORIZONS)), flush=True)
    print(f"Δ log-lik per obs: {(ll - ref_ll).sum() / ref_nobs.sum():+.4f}", flush=True)
    save_records(out / "best_records.npz", records, ll, nobs, {"name": np.array(args.name)})
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
