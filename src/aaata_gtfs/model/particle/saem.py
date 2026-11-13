"""Stochastic approximation EM with particle Gibbs with ancestor sampling (PGAS-SAEM).

Each iteration `k` draws one path per trip from the conditional particle
filter with ancestor sampling (the previous iteration's path as the
reference), computes the complete-data sufficient statistics `s_k`, averages
them `S_k = (1 - γ_k) S_{k-1} + γ_k s_k`, and sets `θ_k` to the closed-form
M-step of `S_k`. `γ_k = 1` for a burn-in (a stochastic EM), then
`(k - burn_in)^-alpha`. The first reference comes from a bootstrap filter.

Generic over a `Family`: how to build the filter's model at θ, the
statistics of a path and the M-step (the particle model: `ParticleFamily`;
the discrete chain for checks: `discrete.DiscreteFamily`).
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Protocol, Self, TypeVar

import numpy as np
import torch

from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.layout import ParticleLayout
from aaata_gtfs.model.particle.model import NMAX, ParticleSmc, PState
from aaata_gtfs.model.particle.params import ParticleParams
from aaata_gtfs.model.particle.smc import S, SmcModel, run_filter
from aaata_gtfs.model.particle.stats import Prior, SuffStats, m_step, path_statistics

log = logging.getLogger(__name__)


class Blendable(Protocol):
    def blend(self, new: Self, gamma: float) -> Self: ...


P = TypeVar("P")
St = TypeVar("St", bound=Blendable)


class Family(Protocol[P, S, St]):
    def model(self, params: P) -> SmcModel[S]: ...

    def statistics(self, model: SmcModel[S], path: S, batch: TripBatch, gen: torch.Generator) -> St: ...

    def m_step(self, stats: St) -> P: ...


@dataclass(frozen=True)
class ParticleFamily:
    layout: ParticleLayout
    device: torch.device | str = "cpu"
    prior: Prior = Prior()
    nmax: int = NMAX

    def model(self, params: ParticleParams) -> ParticleSmc:
        return ParticleSmc(self.layout, params, self.device, self.nmax)

    def statistics(self, model: SmcModel[PState], path: PState, batch: TripBatch,
                   gen: torch.Generator) -> SuffStats:
        assert isinstance(model, ParticleSmc)
        return path_statistics(model, path, batch, model.reference_aux(path, batch), gen)

    def m_step(self, stats: SuffStats) -> ParticleParams:
        return m_step(stats, self.prior)


@dataclass(frozen=True)
class SaemConfig:
    n_particles: int = 100
    n_iter: int = 200
    burn_in: int = 100
    alpha: float = 0.7


def gamma(k: int, burn_in: int, alpha: float) -> float:
    """The step size at iteration k (from 1)."""
    return 1.0 if k <= burn_in else float((k - burn_in) ** -alpha)


@dataclass(frozen=True)
class IterationInfo:
    seconds: float
    ess: float  # mean ESS / N over the scored pings
    changed: float  # share of the paths' seconds whose position changed
    gamma: float


@dataclass(frozen=True)
class SaemResult(Generic[P, S, St]):
    params: P
    trace: list[P]  # θ after each iteration
    info: list[IterationInfo]
    path: S  # the last paths drawn
    stats: St  # the last averaged statistics


def saem(
    family: Family[P, S, St],
    init: P,
    batch: TripBatch,
    config: SaemConfig,
    gen: torch.Generator,
    callback: Callable[[int, P, IterationInfo], None] | None = None,
) -> SaemResult[P, S, St]:
    theta = init
    first = run_filter(family.model(theta), batch, config.n_particles, gen, keep_path=True)
    path = first.path
    assert path is not None
    steps = torch.arange(batch.n_steps + 1, device=batch.device)[:, None]
    valid = steps <= batch.last[None]
    averaged: St | None = None
    trace: list[P] = []
    info: list[IterationInfo] = []
    for k in range(1, config.n_iter + 1):
        t0 = time.perf_counter()
        model = family.model(theta)
        res = run_filter(model, batch, config.n_particles, gen, reference=path, keep_path=True)
        new = res.path
        assert new is not None
        moved = (model.positions(new) - model.positions(path)).abs() > 1e-9
        changed = float((moved & valid).sum()) / float(valid.sum())
        stats = family.statistics(model, new, batch, gen)
        g = gamma(k, config.burn_in, config.alpha)
        averaged = stats if averaged is None else averaged.blend(stats, g)
        theta = family.m_step(averaged)
        ess = res.ess.numpy()
        it = IterationInfo(time.perf_counter() - t0, float(np.nanmean(ess)), changed, g)
        trace.append(theta)
        info.append(it)
        path = new
        if callback is not None:
            callback(k, theta, it)
    assert averaged is not None
    return SaemResult(theta, trace, info, path, averaged)
