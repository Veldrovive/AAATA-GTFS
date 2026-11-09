"""Checks that `prototype.ClassForward` computes what its chain defines, against dense
chains built from `ReferenceChain`, on small layouts. Run with
`uv run pytest notebook/experiments/E021-speed-dispersion/test_prototype.py`."""
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch

from aaata_gtfs.model.chain import ModelParams, ReferenceChain, default_params
from aaata_gtfs.model.data import make_batch
from aaata_gtfs.model.forward import ForwardModel, Parameters, parameters_for
from aaata_gtfs.model.layout import Element, Layout
from aaata_gtfs.model.simulate import TripObservations

from prototype import ClassForward  # pyrefly: ignore[missing-import]


def layout() -> Layout:
    elements = (Element("stop", 8, 200.0, "s0", 1), Element("light", 18, 450.0, "l0"), Element("stop", 28, 700.0, "s1", 2))
    return Layout("t", 25.0, 40, 3, elements, boundaries=(14,))


def model_params(lay: Layout) -> ModelParams:
    p = default_params(lay, seed=3)
    entry = 0.03 * np.ones(lay.n_segments)
    return replace(p, queue_entry=entry, queue_exit=0.1, p_hold=np.full(len(lay.stops), 0.6))


class Source:
    """A `ParameterSource`: production parameters plus class extras."""

    def __init__(self, base: Parameters, extra: dict[str, Any]) -> None:
        self.base = base
        self.extra = extra
        self.zone = base.zone

    def constrained(self) -> dict[str, Any]:
        return {**self.base.constrained(), **self.extra}


class PerSegmentExitChain(ReferenceChain):
    """The reference chain with a queue exit per segment."""

    def __init__(self, layout: Layout, params: ModelParams, exit_per_segment: np.ndarray) -> None:
        super().__init__(layout, params)
        self.queue_exit = exit_per_segment[layout.segment_of_cell()]


class StillSigmaChain(ReferenceChain):
    """The reference chain with another observation noise for the stationary states."""

    def __init__(self, layout: Layout, params: ModelParams, sigma_still: float) -> None:
        super().__init__(layout, params)
        self.sigma_still = sigma_still

    def obs_likelihood(self, y: float) -> np.ndarray:
        p = self.params
        centers = (np.array([self.cell(s) for s in self.states]) + 0.5) * self.layout.cell_ft
        sig = np.array([p.sigma_ft if s.kind == "move" else self.sigma_still for s in self.states])
        z = (y - centers) / sig
        normal = np.exp(-0.5 * z * z) / (sig * np.sqrt(2 * np.pi))
        return (1 - p.outlier) * normal + p.outlier / (self.layout.n_cells * self.layout.cell_ft)


def tilted(params: ModelParams, tilt: float, gamma: float) -> ModelParams:
    j = np.arange(params.move_probs.shape[1])
    w = params.move_probs * np.exp(tilt * j)[None]
    w = w / w.sum(1, keepdims=True)
    a = params.queue_entry
    assert a is not None
    g = np.exp(gamma)
    return replace(params, move_probs=w, queue_entry=a * g / (1 + a * (g - 1)))


def dense_class_loglik(chains: list[ReferenceChain], prior: np.ndarray, switch: np.ndarray | None, steps: np.ndarray,
                       ys: np.ndarray, sched: np.ndarray) -> float:
    """The exact log-likelihood of the product chain (advance within the class, then switch)."""
    alpha = [prior[c] * ch.initial(sched) * ch.obs_likelihood(ys[0]) for c, ch in enumerate(chains)]
    scale = sum(a.sum() for a in alpha)
    alpha = [a / scale for a in alpha]
    total, n = 0.0, 0
    for step, y in zip(steps[1:], ys[1:]):
        while n < step:
            n += 1
            moved = [a @ ch.transition_matrix(n, sched) for a, ch in zip(alpha, chains)]
            alpha = moved if switch is None else _switched(moved, switch)
        alpha = [a * ch.obs_likelihood(float(y)) for a, ch in zip(alpha, chains)]
        c = sum(a.sum() for a in alpha)
        total += float(np.log(c))
        alpha = [a / c for a in alpha]
    return total


def _switched(moved: list[np.ndarray], switch: np.ndarray) -> list[np.ndarray]:
    return [np.sum([switch[c, c2] * moved[c] for c in range(len(moved))], axis=0) for c2 in range(len(moved))]


def trips_for(lay: Layout) -> TripObservations:
    steps = np.array([0, 30, 61, 90, 121, 150, 181])
    y = np.array([60.0, 300.0, 640.0, 700.0, 900.0, 930.0, 985.0])
    return TripObservations(steps, y, np.array([-1, 120]))


def source_for(lay: Layout, params: ModelParams, tilt: Any, gamma: Any, prior: Any, switch: Any,
               queue_exit_segment: np.ndarray | None = None) -> Source:
    t = lambda v: None if v is None else torch.as_tensor(v, dtype=torch.float64)  # noqa: E731
    return Source(parameters_for(lay, params), {"class_tilt": t(tilt), "class_gamma": t(gamma), "class_prior": t(prior),
                                                 "class_switch": t(switch), "queue_exit_segment": t(queue_exit_segment)})


def test_one_class_is_the_production_chain() -> None:
    lay = layout()
    params = model_params(lay)
    batch = make_batch([trips_for(lay)])
    base = ForwardModel(lay).log_likelihood(parameters_for(lay, params), batch)
    ours = ClassForward(lay).log_likelihood(source_for(lay, params, [0.0], [0.0], [1.0], None), batch)
    assert float(ours) == pytest.approx(float(base), abs=1e-10)


@pytest.mark.parametrize("switch", [None, np.array([[0.97, 0.03], [0.1, 0.9]])])
def test_two_classes_match_the_dense_chain(switch: np.ndarray | None) -> None:
    lay = layout()
    params = model_params(lay)
    trip = trips_for(lay)
    prior = np.array([0.7, 0.3])
    tilt, gamma = np.array([0.0, -0.8]), np.array([0.0, 0.5])
    chains = [ReferenceChain(lay, tilted(params, float(t), float(g))) for t, g in zip(tilt, gamma)]
    dense = dense_class_loglik(chains, prior, switch, trip.steps, trip.dist_ft, trip.sched_steps)
    ours = float(ClassForward(lay).log_likelihood(source_for(lay, params, tilt, gamma, prior, switch), make_batch([trip])))
    assert ours == pytest.approx(dense, abs=1e-9)


def test_per_segment_queue_exit_matches_the_dense_chain() -> None:
    lay = layout()
    params = model_params(lay)
    trip = trips_for(lay)
    exits = np.linspace(0.03, 0.3, lay.n_segments)
    chain = PerSegmentExitChain(lay, params, exits)
    dense = dense_class_loglik([chain], np.ones(1), None, trip.steps, trip.dist_ft, trip.sched_steps)
    src = source_for(lay, params, [0.0], [0.0], [1.0], None, queue_exit_segment=exits)
    ours = float(ClassForward(lay).log_likelihood(src, make_batch([trip])))
    assert ours == pytest.approx(dense, abs=1e-9)


def test_still_sigma_matches_the_dense_chain() -> None:
    lay = layout()
    params = model_params(lay)
    trip = trips_for(lay)
    chain = StillSigmaChain(lay, params, 8.0)
    dense = dense_class_loglik([chain], np.ones(1), None, trip.steps, trip.dist_ft, trip.sched_steps)
    src = source_for(lay, params, [0.0], [0.0], [1.0], None)
    src.extra["sigma_still"] = torch.tensor(8.0, dtype=torch.float64)
    ours = float(ClassForward(lay).log_likelihood(src, make_batch([trip])))
    assert ours == pytest.approx(dense, abs=1e-9)


def test_forecast_matches_the_dense_chain() -> None:
    lay = layout()
    params = model_params(lay)
    trip = trips_for(lay)
    prior, tilt, gamma = np.array([0.6, 0.4]), np.array([0.0, -0.7]), np.array([0.0, 0.4])
    switch = np.array([[0.97, 0.03], [0.1, 0.9]])
    chains = [ReferenceChain(lay, tilted(params, float(t), float(g))) for t, g in zip(tilt, gamma)]
    # Dense filtering to the second ping, then 45 steps ahead.
    alpha = [prior[c] * ch.initial(trip.sched_steps) * ch.obs_likelihood(trip.dist_ft[0]) for c, ch in enumerate(chains)]
    n = 0
    for step, y in zip(trip.steps[1:2], trip.dist_ft[1:2]):
        while n < step:
            n += 1
            moved = [a @ ch.transition_matrix(n, trip.sched_steps) for a, ch in zip(alpha, chains)]
            alpha = _switched(moved, switch)
        alpha = [a * ch.obs_likelihood(float(y)) for a, ch in zip(alpha, chains)]
    c0 = sum(a.sum() for a in alpha)
    alpha = [a / c0 for a in alpha]
    for h in range(1, 46):
        moved = [a @ ch.transition_matrix(int(trip.steps[1]) + h, trip.sched_steps) for a, ch in zip(alpha, chains)]
        alpha = _switched(moved, switch)
    positions = np.zeros(lay.n_cells)
    for a, ch in zip(alpha, chains):
        for state, mass in zip(ch.states, a):
            positions[ch.cell(state)] += mass
    fc = ClassForward(lay).forecast(source_for(lay, params, tilt, gamma, prior, switch), make_batch([trip]), [45])
    row = int(np.flatnonzero(fc.origin_step == trip.steps[1])[0])
    assert fc.probs[row, 0] == pytest.approx(positions, abs=1e-9)
