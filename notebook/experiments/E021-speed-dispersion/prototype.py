"""E021 prototypes: decoupling a segment's speed spread from its mean.

**Not production code.** Everything here is built on top of `aaata_gtfs.model`
without changing it, so nothing needs merging; if an option proves worth
building, it goes into `chain.py` / `forward.py` properly (and is discussed
first, as AGENTS.md says).

The prototype chain (`ClassForward`, a `ForwardModel`) extends the production
chain with **speed classes**: the state is (class, production state); each
step every class is advanced by the production `_step` with its own movement
weights (the group's categorical, exponentially tilted by the class: p_j ∝
p_j exp(tilt · j)) and queue entry (logit shifted by the class), then mass moves
between classes (a Markov switch, or none: a class fixed per trip, a random
effect). With one class and no tilt it is the production chain exactly.

Options built on it (`VariantSpec`):

- **per-group queue exit**: `queue_exit` per network group (shrunk to the global
  one) instead of global; no new state.
- **speed regimes**: `n_classes` = 2 with switching: a sticky fast/slow state.
  Costs ×2 forward work.
- **trip effect**: classes fixed per trip (a random-effect tilt on a small grid):
  a discretised random slowdown per trip. Costs × grid size.
- **stationary noise** (`still_sigma`): the observation noise differs between the
  moving state and the stationary ones. One parameter, no new state; it asks
  whether the moving spread has been absorbed by a single sigma.
"""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from aaata_gtfs.model.data import ObservationBatch
from aaata_gtfs.model.forward import MIN_SIGMA_FT, Forecast, ForwardModel, ParameterSource, State
from aaata_gtfs.model.network import NetworkLayout
from aaata_gtfs.model.network_params import LayoutView, NetworkParameters


@dataclass(frozen=True)
class VariantSpec:
    """Which additions the prototype makes to the production network model."""

    name: str
    #: Number of speed classes (1: production movement).
    n_classes: int = 1
    #: Whether classes switch during a trip (`False`: fixed per trip).
    switching: bool = False
    #: One queue exit per network group, shrunk towards the global one.
    group_queue_exit: bool = False
    #: Prior sd of a group's queue-exit deviation, on the logit scale.
    exit_prior_sd: float = 0.7
    #: Initial tilt scale (a class's tilt = its grid value × this).
    tilt_scale: float = 0.4
    #: A second observation noise for states that aren't moving (queued, at a light,
    #: dwelling or held): a stationary bus repeats its position, a moving one doesn't.
    still_sigma: bool = False


def class_grid(n_classes: int, switching: bool) -> np.ndarray:
    """Each class's position on the tilt scale. With two regimes, class 1 is the
    slow one; for a per-trip effect, a symmetric grid."""
    if n_classes == 1:
        return np.zeros(1)
    if switching:
        return np.array([0.0, -1.0])
    return np.linspace(-1.0, 1.0, n_classes)


class VariantParams(nn.Module):
    """The production `NetworkParameters` plus the variant's extras."""

    def __init__(self, base: NetworkParameters, spec: VariantSpec) -> None:
        super().__init__()
        self.base = base
        self.spec = spec
        dtype, device = base.log_sigma.dtype, base.log_sigma.device
        self.register_buffer("grid", torch.as_tensor(class_grid(spec.n_classes, spec.switching), dtype=dtype, device=device))
        self.grid: Tensor
        if spec.n_classes > 1:
            self.log_tilt_scale = nn.Parameter(torch.tensor(np.log(spec.tilt_scale), dtype=dtype, device=device))
            self.queue_gamma = nn.Parameter(torch.zeros((), dtype=dtype, device=device))
            if spec.switching:
                self.switch_logit = nn.Parameter(torch.tensor([np.log(1 / 60), np.log(1 / 60)], dtype=dtype, device=device))
            else:
                prior = torch.exp(-0.5 * (self.grid * 2.0) ** 2)
                self.prior_logit = nn.Parameter(torch.log(prior / prior.sum()).clone())
        if spec.group_queue_exit:
            self.exit_delta = nn.Parameter(torch.zeros(base.rows.n_groups, dtype=dtype, device=device))
        if spec.still_sigma:
            self.log_sigma_still = nn.Parameter(torch.tensor(np.log(20.0), dtype=dtype, device=device))

    def class_tilt(self) -> Tensor:
        if self.spec.n_classes == 1:
            return torch.zeros_like(self.grid)
        return self.grid * torch.exp(self.log_tilt_scale)

    def class_gamma(self) -> Tensor:
        """Each class's shift of queue entry on the logit scale."""
        if self.spec.n_classes == 1:
            return torch.zeros_like(self.grid)
        return self.grid * self.queue_gamma

    def switch(self) -> Tensor | None:
        """The class switch matrix (row: from), or None."""
        if not self.spec.switching or self.spec.n_classes == 1:
            return None
        e = torch.sigmoid(self.switch_logit)
        return torch.stack([torch.stack([1 - e[0], e[0]]), torch.stack([e[1], 1 - e[1]])])

    def prior(self) -> Tensor:
        """The class distribution at a trip's start."""
        if self.spec.n_classes == 1:
            return torch.ones_like(self.grid)
        if self.spec.switching:
            e = torch.sigmoid(self.switch_logit)
            return torch.stack([e[1], e[0]]) / (e[0] + e[1])
        return torch.softmax(self.prior_logit, 0)

    def group_exit(self) -> Tensor | None:
        """The queue exit probability per group, or None."""
        if not self.spec.group_queue_exit:
            return None
        return torch.sigmoid(self.base.queue_exit_logit + self.exit_delta)

    def penalty(self) -> Tensor:
        """Shrinkage on the per-group queue-exit deviations (a Gaussian prior)."""
        if not self.spec.group_queue_exit:
            return torch.zeros((), dtype=self.grid.dtype, device=self.grid.device)
        return 0.5 * (self.exit_delta ** 2).sum() / self.spec.exit_prior_sd ** 2

    def view(self, layout: NetworkLayout) -> "VariantView":
        return VariantView(self, layout)


class VariantView(LayoutView):
    """One shape's gathered production parameters, plus the variant's extras."""

    def __init__(self, params: VariantParams, layout: NetworkLayout) -> None:
        super().__init__(params.base, layout)
        self.variant = params

    def constrained(self) -> dict[str, Any]:
        c: dict[str, Any] = dict(super().constrained())
        v = self.variant
        c["class_tilt"], c["class_gamma"], c["class_prior"] = v.class_tilt(), v.class_gamma(), v.prior()
        c["class_switch"] = v.switch()
        exit_ = v.group_exit()
        c["queue_exit_segment"] = None if exit_ is None else exit_[self._segment]
        c["sigma_still"] = MIN_SIGMA_FT + torch.exp(v.log_sigma_still) if v.spec.still_sigma else None
        return c


class ClassForward(ForwardModel):
    """The production forward pass over (speed class, production state).

    Every class runs the production `_step`, so the step's correctness is the
    production chain's; only the mixing between classes and the observation
    normaliser are new. `test_prototype.py` checks this against dense chains
    built from `ReferenceChain`."""

    def _class_kernels(self, params: ParameterSource) -> tuple[dict[str, Any], list[dict[str, Any]], Tensor, Tensor | None]:
        p: dict[str, Any] = self._kernel(params)
        if p.get("queue_exit_segment") is not None:
            p["queue_exit_cell"] = p["queue_exit_segment"][self.segment]
        tilt, gamma = p["class_tilt"], p["class_gamma"]
        j = torch.arange(self.k, dtype=self.dtype, device=self.device)
        kernels = []
        for c in range(len(tilt)):
            w = p["move_weights"] * torch.exp(tilt[c] * j)[None]
            w = w / w.sum(-1, keepdim=True)
            a = p["queue_cell"]
            g = torch.exp(gamma[c])
            kernels.append({**p, "move_weights": w, "queue_cell": a * g / (1 + a * (g - 1))})
        return p, kernels, p["class_prior"], p["class_switch"]

    def _class_initial(self, p: dict[str, Any], prior: Tensor, sched: Tensor) -> list[State]:
        init = self._initial(p, sched)
        return [State(*(part * prior[c] for part in init)) for c in range(len(prior))]

    def _class_step(self, kernels: list[dict[str, Any]], states: list[State], switch: Tensor | None, n: int | Tensor,
                    sched: Tensor) -> list[State]:
        new = [self._step(k, s, n, sched) for k, s in zip(kernels, states)]
        if switch is None:
            return new
        n_classes = len(new)
        mixed: list[State] = []
        for c2 in range(n_classes):
            parts = [torch.stack([switch[c, c2] * new[c][f] for c in range(n_classes)]).sum(0) for f in range(len(State._fields))]
            mixed.append(State(*parts))
        return mixed

    def _class_observe(self, p: dict[str, Any], states: list[State], y: Tensor, mask: Tensor) -> tuple[list[State], Tensor]:
        """Weight every class's forward variables by the observation; normalise jointly."""
        y = torch.where(mask, y, torch.zeros_like(y))
        one = torch.ones((), dtype=self.dtype, device=self.device)

        # Moving states use sigma_ft; the stationary ones sigma_still if there is one.
        still = p if p.get("sigma_still") is None else {**p, "sigma_ft": p["sigma_still"]}

        def lik(centers: Tensor, params: dict[str, Any]) -> Tensor:
            return torch.where(mask[:, None], self._obs(params, y, centers), one)

        cell_lik = lik(self.centers, p)
        queue_lik = lik(self.centers, still)
        light_lik = lik(self.light_centers, still)[:, :, None]
        stop_lik = lik(self.stop_centers, still)
        out = []
        c = torch.zeros(y.shape[0], dtype=self.dtype, device=self.device)
        for s in states:
            weighted = State(s.move * cell_lik, s.queue * queue_lik, s.light * light_lik,
                             s.dwell * stop_lik[:, :, None], s.hold * stop_lik)
            out.append(weighted)
            c = c + weighted.move.sum(1) + weighted.queue.sum(1) + weighted.light.sum((1, 2)) + weighted.dwell.sum((1, 2)) + weighted.hold.sum(1)
        c = torch.where(mask, c, one)
        inv = (1 / c)[:, None]
        norm = [State(w.move * inv, w.queue * inv, w.light * inv[:, :, None], w.dwell * inv[:, :, None], w.hold * inv)
                for w in out]
        return norm, torch.log(c)

    def log_likelihood(self, params: ParameterSource, batch: ObservationBatch) -> Tensor:
        p, kernels, prior, switch = self._class_kernels(params)
        y = torch.as_tensor(batch.y, dtype=self.dtype, device=self.device)
        mask = torch.as_tensor(batch.mask, device=self.device)
        sched = torch.as_tensor(batch.sched_steps, dtype=torch.long, device=self.device)
        observed_steps = set(np.flatnonzero(batch.mask.any(0)).tolist())
        states = self._class_initial(p, prior, sched)
        states, _ = self._class_observe(p, states, y[:, 0], mask[:, 0])
        total = torch.zeros(y.shape[0], dtype=self.dtype, device=self.device)
        for n in range(1, y.shape[1]):
            states = self._class_step(kernels, states, switch, n, sched)
            if n in observed_steps:
                states, log_c = self._class_observe(p, states, y[:, n], mask[:, n])
                total = total + log_c
        return total

    @torch.no_grad()
    def forecast(self, params: ParameterSource, batch: ObservationBatch, horizons: Sequence[int]) -> Forecast:
        """As `ForwardModel.forecast`, over the classes."""
        p, kernels, prior, switch = self._class_kernels(params)
        dev = self.device
        y = torch.as_tensor(batch.y, dtype=self.dtype, device=dev)
        mask = torch.as_tensor(batch.mask, device=dev)
        sched = torch.as_tensor(batch.sched_steps, dtype=torch.long, device=dev)
        horizons = sorted(set(int(h) for h in horizons))
        origins: list[tuple[Tensor, int]] = []
        saved: list[list[State]] = []
        states = self._class_initial(p, prior, sched)
        for n in range(y.shape[1]):
            if n:
                states = self._class_step(kernels, states, switch, n, sched)
            if batch.mask[:, n].any():
                states, _ = self._class_observe(p, states, y[:, n], mask[:, n])
                rows = torch.nonzero(mask[:, n]).reshape(-1)
                origins.append((rows, n))
                saved.append([State(*(part[rows] for part in s)) for s in states])
        trip = torch.cat([rows for rows, _ in origins])
        start = torch.cat([torch.full((len(rows),), n, dtype=torch.long, device=dev) for rows, n in origins])
        states = [State(*(torch.cat([origin[c][i] for origin in saved]) for i in range(len(State._fields))))
                  for c in range(len(kernels))]
        row_sched = sched[trip]
        out = torch.zeros(len(trip), len(horizons), self.n_cells, dtype=self.dtype, device=dev)
        k = 0
        for h in range(horizons[-1] + 1):
            if h:
                states = self._class_step(kernels, states, switch, (start + h)[:, None], row_sched)
            if h == horizons[k]:
                out[:, k] = torch.stack([self._positions(s) for s in states]).sum(0)
                k += 1
        return Forecast(trip.cpu().numpy(), start.cpu().numpy(), np.array(horizons), out.cpu().numpy())
