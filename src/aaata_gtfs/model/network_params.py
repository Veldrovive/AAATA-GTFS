"""The bus position model with parameters shared through the street network (plan P002).

`NetworkParameters` holds one row of movement and queue-entry parameters per
network group (`model.network.parameter_groups`), one row of light parameters
per light node, and one row of stop parameters (dwell, P(stop), P(hold | early))
per (stop node, route); noise, outliers and the queue's exit are global. A
shape's `LayoutView` gathers its rows, so `ForwardModel` runs on it exactly as
on a per-shape `Parameters`: the chain is unchanged, only which parameters are
the same across shapes.

Fitting maximises the mean log-likelihood per observation over every shape's
trips, as `model.fit` does for one shape (Adam on minibatches drawn from all
trips, then L-BFGS accumulating the gradient over chunks of each shape's trips).

Needs torch (the `model` extra). Not yet: light approach zones and crawling.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from aaata_gtfs.model.chain import N_PHASES, ModelParams
from aaata_gtfs.model.data import TripObservations, make_batch
from aaata_gtfs.model.fit import n_scored
from aaata_gtfs.model.forward import MIN_SIGMA_FT, ForwardModel, _logit
from aaata_gtfs.model.network import NetworkLayout, NetworkRows

log = logging.getLogger(__name__)


class NetworkParameters(nn.Module):
    """The shared parameters (see the module docstring), unconstrained."""

    def __init__(self, rows: NetworkRows, max_advance: int, n_phases: int = N_PHASES,
                 dtype: torch.dtype = torch.float64, queue: bool = True, soft_holds: bool = True) -> None:
        super().__init__()
        self.rows = rows
        self.queue = queue
        self.soft_holds = soft_holds

        def zeros(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.zeros(shape, dtype=dtype))

        g, n_lights, n_stops = rows.n_groups, len(rows.lights), len(rows.stops)
        self.move_logits = zeros(g, max_advance + 1)
        self.red_logit = zeros(n_lights)
        self.light_pi_logits = zeros(n_lights, n_phases)
        self.light_q_logit = zeros(n_lights)
        self.stop_logit = zeros(n_stops)
        self.dwell_pi_logits = zeros(n_stops, n_phases)
        self.dwell_q_logit = zeros(n_stops)
        self.log_sigma = nn.Parameter(torch.tensor(np.log(20.0), dtype=dtype))
        self.outlier_logit = nn.Parameter(torch.tensor(float(_logit(0.01)), dtype=dtype))
        if queue:
            self.queue_logit = nn.Parameter(torch.full((g,), float(_logit(0.02)), dtype=dtype))
            self.queue_exit_logit = nn.Parameter(torch.tensor(float(_logit(0.1)), dtype=dtype))
        if soft_holds:
            self.hold_logit = nn.Parameter(torch.full((n_stops,), float(_logit(0.8)), dtype=dtype))

    def constrained(self) -> dict[str, Tensor]:
        """Every row's constrained parameters (as `Parameters.constrained`, but per row)."""
        if self.queue:
            entry, exit_ = torch.sigmoid(self.queue_logit), torch.sigmoid(self.queue_exit_logit)
        else:
            entry, exit_ = torch.zeros_like(self.move_logits[:, 0]), torch.ones_like(self.log_sigma)
        return {
            "move_probs": torch.softmax(self.move_logits, -1),
            "p_red": torch.sigmoid(self.red_logit),
            "light_pi": torch.softmax(self.light_pi_logits, -1),
            "light_q": torch.sigmoid(self.light_q_logit),
            "p_stop": torch.sigmoid(self.stop_logit),
            "dwell_pi": torch.softmax(self.dwell_pi_logits, -1),
            "dwell_q": torch.sigmoid(self.dwell_q_logit),
            "sigma_ft": MIN_SIGMA_FT + torch.exp(self.log_sigma),
            "outlier": torch.sigmoid(self.outlier_logit),
            "queue_entry": entry,
            "queue_exit": exit_,
            "p_hold": torch.sigmoid(self.hold_logit) if self.soft_holds else torch.ones_like(self.stop_logit),
        }

    def view(self, layout: NetworkLayout) -> "LayoutView":
        return LayoutView(self, layout)

    @torch.no_grad()
    def set_from_layouts(self, starts: Sequence[tuple[NetworkLayout, ModelParams, float]]) -> "NetworkParameters":
        """Start each row at the weighted mean (on the unconstrained scale) of the
        per-shape starting values that map to it: (layout, its params, weight)."""
        def average(n_rows: int, width: int | None,
                    pieces: list[tuple[np.ndarray, np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
            shape = (n_rows,) if width is None else (n_rows, width)
            total, weight = np.zeros(shape), np.zeros(n_rows)
            for rows, values, w in pieces:
                np.add.at(total, rows, w * values)
                np.add.at(weight, rows, w)
            used = weight > 0
            total[used] = total[used] / (weight[used][:, None] if width is not None else weight[used])
            return total, used

        def put(target: nn.Parameter, n_rows: int, width: int | None,
                pieces: list[tuple[np.ndarray, np.ndarray, float]]) -> None:
            values, used = average(n_rows, width, pieces)
            if used.any():
                data = target.detach().cpu().numpy().copy()
                data[used] = values[used]
                target.copy_(torch.as_tensor(data, dtype=target.dtype))

        r = self.rows
        k = self.move_logits.shape[1]
        p = self.light_pi_logits.shape[1]
        log_ = lambda a: np.log(np.clip(np.asarray(a, dtype=float), 1e-12, None))  # noqa: E731
        put(self.move_logits, r.n_groups, k, [(lay.segment_group, log_(mp.move_probs), w) for lay, mp, w in starts])
        if self.queue:
            put(self.queue_logit, r.n_groups, None,
                [(lay.segment_group, _logit(mp.queue_entry), w) for lay, mp, w in starts if mp.queue_entry is not None])
        put(self.red_logit, len(r.lights), None, [(lay.light_row, _logit(mp.p_red), w) for lay, mp, w in starts])
        put(self.light_pi_logits, len(r.lights), p, [(lay.light_row, log_(mp.light_pi), w) for lay, mp, w in starts])
        put(self.light_q_logit, len(r.lights), None, [(lay.light_row, _logit(mp.light_q), w) for lay, mp, w in starts])
        put(self.stop_logit, len(r.stops), None, [(lay.stop_row, _logit(mp.p_stop), w) for lay, mp, w in starts])
        put(self.dwell_pi_logits, len(r.stops), p, [(lay.stop_row, log_(mp.dwell_pi), w) for lay, mp, w in starts])
        put(self.dwell_q_logit, len(r.stops), None, [(lay.stop_row, _logit(mp.dwell_q), w) for lay, mp, w in starts])
        if self.soft_holds:
            put(self.hold_logit, len(r.stops), None,
                [(lay.stop_row, _logit(mp.p_hold), w) for lay, mp, w in starts if mp.p_hold is not None])
        weights = np.array([w for _, _, w in starts], dtype=float)
        sigma = float(np.average([mp.sigma_ft for _, mp, _ in starts], weights=weights))
        self.log_sigma.copy_(torch.tensor(np.log(max(sigma - MIN_SIGMA_FT, 1e-6)), dtype=self.log_sigma.dtype))
        outlier = float(np.average([mp.outlier for _, mp, _ in starts], weights=weights))
        self.outlier_logit.copy_(torch.tensor(float(_logit(outlier)), dtype=self.outlier_logit.dtype))
        if self.queue:
            q_exit = float(np.average([mp.queue_exit for _, mp, _ in starts], weights=weights))
            self.queue_exit_logit.copy_(torch.tensor(float(_logit(q_exit)), dtype=self.queue_exit_logit.dtype))
        return self


class LayoutView:
    """One shape's parameters, gathered from the network's rows (a `ParameterSource`)."""

    def __init__(self, params: NetworkParameters, layout: NetworkLayout) -> None:
        self.params = params
        self.layout = layout
        device = params.move_logits.device
        self._segment = torch.as_tensor(layout.segment_group, dtype=torch.long, device=device)
        self._light = torch.as_tensor(layout.light_row, dtype=torch.long, device=device)
        self._stop = torch.as_tensor(layout.stop_row, dtype=torch.long, device=device)
        self.zone = torch.empty(0, dtype=torch.long, device=device)  # no light approach zones

    def constrained(self) -> dict[str, Tensor]:
        c = self.params.constrained()
        seg, light, stop = self._segment, self._light, self._stop
        return {
            "move_probs": c["move_probs"][seg],
            "p_red": c["p_red"][light],
            "light_pi": c["light_pi"][light],
            "light_q": c["light_q"][light],
            "p_stop": c["p_stop"][stop],
            "dwell_pi": c["dwell_pi"][stop],
            "dwell_q": c["dwell_q"][stop],
            "sigma_ft": c["sigma_ft"],
            "outlier": c["outlier"],
            "queue_entry": c["queue_entry"][seg],
            "queue_exit": c["queue_exit"],
            "p_hold": c["p_hold"][stop],
        }

    def to_params(self) -> ModelParams:
        """This shape's parameters as a per-shape `ModelParams` (for summaries)."""
        c = {k: v.detach().cpu().numpy() for k, v in self.constrained().items()}
        return ModelParams(
            c["move_probs"], c["p_red"], c["light_pi"], c["light_q"], c["p_stop"], c["dwell_pi"], c["dwell_q"],
            float(c["sigma_ft"]), float(c["outlier"]),
            c["queue_entry"] if self.params.queue else None, float(c["queue_exit"]),
            None, 1.0, 0.0, None, c["p_hold"] if self.params.soft_holds else None,
        )


@dataclass
class ShapeData:
    """One shape's model, view and trips, for fitting over the network."""

    key: str
    model: ForwardModel
    view: LayoutView
    train: list[TripObservations]
    test: list[TripObservations]


def network_log_likelihood(shapes: Sequence[ShapeData], which: str = "train") -> float:
    """Mean log-likelihood per observation over every shape's train (or test) trips."""
    total, n = 0.0, 0
    with torch.no_grad():
        for s in shapes:
            trips = s.train if which == "train" else s.test
            if trips:
                total += float(s.model.log_likelihood(s.view, make_batch(trips)).sum())
                n += n_scored(trips)
    return total / max(n, 1)


def trip_cost(trip: TripObservations, n_cells: int) -> int:
    """A trip's forward / backward cost and memory: cells × seconds (its time steps)."""
    return n_cells * (int(trip.steps[-1]) + 1)


def cost_batches(trips: Sequence[TripObservations], n_cells: int, max_cost: float | None = None,
                 max_trips: int | None = None) -> list[list[TripObservations]]:
    """Trips in order, cut into batches of at most `max_trips` trips and (when
    given) at most `max_cost` cells × seconds each (a trip costlier than that
    is a batch of its own), so long routes get fewer trips per batch."""
    batches: list[list[TripObservations]] = []
    cost = 0.0
    for t in trips:
        c = trip_cost(t, n_cells)
        if (not batches or (max_trips is not None and len(batches[-1]) >= max_trips)
                or (max_cost is not None and cost + c > max_cost)):
            batches.append([])
            cost = 0.0
        batches[-1].append(t)
        cost += c
    return batches


def fit_network_adam(
    params: NetworkParameters, shapes: Sequence[ShapeData], n_iter: int = 300, lr: float = 0.05,
    batch_size: int = 16, seed: int = 0, log_every: int = 10, shapes_per_batch: int | None = None,
    max_cost: float | None = None,
) -> list[float]:
    """Adam on minibatches drawn from all shapes' training trips.

    With `shapes_per_batch` K, each minibatch is K shapes (drawn with replacement,
    in proportion to their training observations) with `batch_size // K` trips
    each, and the loss is the mean over those shapes of their trips' mean
    log-likelihood per observation: about the same objective, but each step
    costs K forward passes instead of one per shape the trips happen to come
    from (with many shapes, nearly `batch_size`). Without it, trips are drawn at
    random and the loss is their mean log-likelihood per observation.

    Each shape's part runs forward and backward on its own (in `cost_batches` of
    at most `max_cost` cells × seconds), accumulating the gradient, so memory is
    one such batch's, not the whole minibatch's."""
    rng = np.random.default_rng(seed)
    pool = [(i, j) for i, s in enumerate(shapes) for j in range(len(s.train))]
    weights = np.array([n_scored(s.train) for s in shapes], dtype=float)
    weights /= weights.sum()
    optimizer = torch.optim.Adam(params.parameters(), lr=lr)
    history = []
    for it in range(n_iter):
        optimizer.zero_grad()
        # (shape, its trips, the divisor of their summed log-likelihood)
        parts: list[tuple[int, list[TripObservations], float]] = []
        if shapes_per_batch:
            per_shape = max(batch_size // shapes_per_batch, 1)
            for i in rng.choice(len(shapes), shapes_per_batch, replace=True, p=weights):
                train = shapes[i].train
                trips = [train[j] for j in rng.choice(len(train), min(per_shape, len(train)), replace=False)]
                parts.append((int(i), trips, max(n_scored(trips), 1) * shapes_per_batch))
        else:
            chosen = [pool[k] for k in rng.choice(len(pool), min(batch_size, len(pool)), replace=False)]
            n = max(sum(len(shapes[i].train[j].steps) - 1 for i, j in chosen), 1)
            for i in sorted({i for i, _ in chosen}):
                parts.append((i, [shapes[i].train[j] for k, j in chosen if k == i], float(n)))
        total = 0.0
        for i, trips, scale in parts:
            s = shapes[i]
            for batch in cost_batches(trips, s.model.layout.n_cells, max_cost):
                loss = -s.model.log_likelihood(s.view, make_batch(batch)).sum() / scale
                loss.backward()
                total += loss.item()
        optimizer.step()
        history.append(-total)
        if log_every and it % log_every == 0:
            log.info("iter %d: mean log-lik %.4f", it, history[-1])
    return history


def fit_network_lbfgs(
    params: NetworkParameters, shapes: Sequence[ShapeData], max_iter: int = 100, lr: float = 1.0,
    chunk: int | None = None, log_every: int = 10, max_cost: float | None = None,
) -> list[float]:
    """Full-batch L-BFGS over every shape's training trips, at most `chunk` trips
    and `max_cost` cells × seconds per forward / backward pass (the gradient is
    accumulated)."""
    batches = [(s, make_batch(b)) for s in shapes
               for b in cost_batches(s.train, s.model.layout.n_cells, max_cost, chunk)]
    scale = max(sum(n_scored(s.train) for s in shapes), 1)
    optimizer = torch.optim.LBFGS(params.parameters(), lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")
    history: list[float] = []

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        total = 0.0
        for s, batch in batches:
            loss = -s.model.log_likelihood(s.view, batch).sum() / scale
            loss.backward()
            total += loss.item()
        history.append(-total)
        if log_every and len(history) % log_every == 1:
            log.info("evaluation %d: mean log-lik %.4f", len(history) - 1, history[-1])
        return torch.tensor(total)

    optimizer.step(closure)  # pyrefly: ignore[bad-argument-type]
    return history
