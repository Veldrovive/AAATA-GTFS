"""The forward algorithm in PyTorch: exact log-likelihood, batched over trips.

Implements the chain defined in `chain.py` without building a transition
matrix. The state is kept as four tensors per batch of trips sharing a layout:

- `move`  `[B, n_cells]`
- `queue` `[B, n_cells]` (stays 0 without a queued state)
- `light` `[B, n_lights, P]`
- `dwell` `[B, n_stops, P]`
- `hold`  `[B, n_stops]`

A step scatters each cell's mass to where each advance takes it
(`index_add`), splits arrivals at elements, and shifts the phase chains.
Transitions conserve mass, so the forward variables are only normalised at
observations (the scaled forward algorithm), and the log normalisers sum to
the exact `log p(y_1 … y_m | y_0)`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np
import torch
from torch import Tensor, nn

from aaata_gtfs.model.chain import N_PHASES, ModelParams
from aaata_gtfs.model.data import ObservationBatch
from aaata_gtfs.model.layout import Layout

#: Floor on the observation noise (ft), keeping the likelihood bounded.
MIN_SIGMA_FT = 2.0


def _logit(p: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class ParameterSource(Protocol):
    """What `ForwardModel` reads: one layout's constrained parameters (as
    `Parameters.constrained`) and, with light approach zones, each cell's zone.
    `Parameters` is one; a network's per-layout view (`model.network_params`) another."""

    zone: Tensor

    def constrained(self) -> dict[str, Tensor]: ...


class Parameters(nn.Module):
    """Unconstrained parameters for one layout; `constrained()` maps them to
    probabilities (logistic / softmax) and the noise scale."""

    def __init__(
        self, layout: Layout, n_phases: int = N_PHASES, dtype: torch.dtype = torch.float64, queue: bool = False,
        light_queue_ft: float = 0.0, crawl: bool = False, soft_holds: bool = False,
    ) -> None:
        """`queue` adds the queued state; `light_queue_ft` > 0 gives each light
        an approach zone with its own queue entry, and `crawl` lets queued buses
        creep forward (both need `queue`); `soft_holds` learns the probability
        that an early bus holds at a timepoint (else it always does)."""
        super().__init__()
        if (light_queue_ft > 0 or crawl) and not queue:
            raise ValueError("light approach zones and crawling need the queued state")
        self.queue = queue
        self.light_queue_ft = light_queue_ft
        self.crawl = crawl
        self.soft_holds = soft_holds
        if soft_holds:
            self.hold_logit = nn.Parameter(torch.full((len(layout.stops),), float(_logit(0.8)), dtype=dtype))
        self.zone: Tensor
        self.register_buffer("zone", torch.as_tensor(layout.light_zone_of_cell(light_queue_ft)))
        n_lights, n_stops = len(layout.lights), len(layout.stops)

        def zeros(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.zeros(shape, dtype=dtype))

        self.move_logits = zeros(layout.n_segments, layout.max_advance + 1)
        self.red_logit = zeros(n_lights)
        self.light_pi_logits = zeros(n_lights, n_phases)
        self.light_q_logit = zeros(n_lights)
        self.stop_logit = zeros(n_stops)
        self.dwell_pi_logits = zeros(n_stops, n_phases)
        self.dwell_q_logit = zeros(n_stops)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(20.0), dtype=dtype))
        self.outlier_logit = nn.Parameter(torch.tensor(float(_logit(0.01)), dtype=dtype))
        if queue:
            self.queue_logit = nn.Parameter(torch.full((layout.n_segments,), float(_logit(0.02)), dtype=dtype))
            self.queue_exit_logit = nn.Parameter(torch.tensor(float(_logit(0.1)), dtype=dtype))
        if crawl:
            init = np.array([0.7] + [0.3 / layout.max_advance] * layout.max_advance)
            self.crawl_logits = nn.Parameter(torch.as_tensor(np.log(init), dtype=dtype))
        if light_queue_ft > 0:
            self.light_queue_logit = nn.Parameter(torch.full((n_lights,), float(_logit(0.02)), dtype=dtype))
            self.light_queue_exit_logit = nn.Parameter(torch.tensor(float(_logit(0.05)), dtype=dtype))

    def constrained(self) -> dict[str, Tensor]:
        if self.queue:
            entry, exit_ = torch.sigmoid(self.queue_logit), torch.sigmoid(self.queue_exit_logit)
        else:
            entry = torch.zeros_like(self.move_logits[:, 0])
            exit_ = torch.ones_like(self.log_sigma)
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
            **({"light_queue_entry": torch.sigmoid(self.light_queue_logit),
                "light_queue_exit": torch.sigmoid(self.light_queue_exit_logit)} if self.light_queue_ft > 0 else {}),
            **({"crawl_probs": torch.softmax(self.crawl_logits, -1)} if self.crawl else {}),
            "p_hold": torch.sigmoid(self.hold_logit) if self.soft_holds else torch.ones_like(self.stop_logit),
        }

    def to_params(self) -> ModelParams:
        c = {k: v.detach().cpu().numpy() for k, v in self.constrained().items()}
        return ModelParams(
            c["move_probs"], c["p_red"], c["light_pi"], c["light_q"], c["p_stop"], c["dwell_pi"], c["dwell_q"],
            float(c["sigma_ft"]), float(c["outlier"]),
            c["queue_entry"] if self.queue else None, float(c["queue_exit"]),
            c.get("light_queue_entry"), float(c.get("light_queue_exit", 1.0)), self.light_queue_ft,
            c.get("crawl_probs"), c["p_hold"] if self.soft_holds else None,
        )

    @torch.no_grad()
    def set_from(self, params: ModelParams) -> "Parameters":
        """Set the raw parameters so `constrained()` gives `params`."""
        def put(target: nn.Parameter, value: np.ndarray | float) -> None:
            target.copy_(torch.as_tensor(np.asarray(value, dtype=float), dtype=target.dtype))

        put(self.move_logits, np.log(np.clip(params.move_probs, 1e-12, None)))
        put(self.red_logit, _logit(params.p_red))
        put(self.light_pi_logits, np.log(np.clip(params.light_pi, 1e-12, None)))
        put(self.light_q_logit, _logit(params.light_q))
        put(self.stop_logit, _logit(params.p_stop))
        put(self.dwell_pi_logits, np.log(np.clip(params.dwell_pi, 1e-12, None)))
        put(self.dwell_q_logit, _logit(params.dwell_q))
        put(self.log_sigma, math.log(max(params.sigma_ft - MIN_SIGMA_FT, 1e-6)))
        put(self.outlier_logit, _logit(params.outlier))
        if self.queue and params.queue_entry is not None:
            put(self.queue_logit, _logit(params.queue_entry))
            put(self.queue_exit_logit, _logit(params.queue_exit))
        if self.light_queue_ft > 0 and params.light_queue_entry is not None:
            if params.light_queue_ft != self.light_queue_ft:
                raise ValueError("the parameters' approach zones differ from these")
            put(self.light_queue_logit, _logit(params.light_queue_entry))
            put(self.light_queue_exit_logit, _logit(params.light_queue_exit))
        if self.soft_holds and params.p_hold is not None:
            put(self.hold_logit, _logit(params.p_hold))
        if self.crawl and params.crawl_probs is not None:
            put(self.crawl_logits, np.log(np.clip(params.crawl_probs, 1e-12, None)))
        return self


def parameters_for(layout: Layout, params: ModelParams, dtype: torch.dtype = torch.float64) -> Parameters:
    """`Parameters` with the parts `params` has (queue, zones, crawl, soft holds), set to it."""
    theta = Parameters(layout, params.n_phases, dtype, queue=params.queue_entry is not None,
                       light_queue_ft=params.light_queue_ft if params.light_queue_entry is not None else 0.0,
                       crawl=params.crawl_probs is not None, soft_holds=params.p_hold is not None)
    return theta.set_from(params)


class State(NamedTuple):
    """The forward variables for a batch of trips."""

    move: Tensor  # [B, n_cells]
    queue: Tensor  # [B, n_cells]
    light: Tensor  # [B, n_lights, P]
    dwell: Tensor  # [B, n_stops, P]
    hold: Tensor  # [B, n_stops]


@dataclass(frozen=True)
class Forecast:
    """Position forecasts, one row per (trip, observation) origin."""

    trip: np.ndarray  # [R] the trip's index in the batch
    origin_step: np.ndarray  # [R] the observed step each forecast is made from
    horizons: np.ndarray  # [H] steps ahead
    probs: np.ndarray  # [R, H, n_cells] the distribution over cells at origin + horizon


class ForwardModel:
    """The forward pass for one layout (index tables precomputed)."""

    def __init__(self, layout: Layout, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float64) -> None:
        self.layout = layout
        self.device = torch.device(device)
        self.dtype = dtype
        dest, arrival = layout.moves()
        flat_dest, flat_arrival = dest.reshape(-1), arrival.reshape(-1)
        moving = flat_arrival < 0

        def t(a: np.ndarray) -> Tensor:
            return torch.as_tensor(a, dtype=torch.long, device=self.device)

        self.k = layout.max_advance + 1
        self.n_cells = layout.n_cells
        self.segment = t(layout.segment_of_cell())
        self.move_pos, self.move_dest = t(np.flatnonzero(moving)), t(flat_dest[moving])
        self.arrive_pos, self.arrive_elem = t(np.flatnonzero(~moving)), t(flat_arrival[~moving])
        kinds = [e.kind for e in layout.elements]
        self.light_elem = t(np.array([i for i, k in enumerate(kinds) if k == "light"], dtype=int))
        self.stop_elem = t(np.array([i for i, k in enumerate(kinds) if k == "stop"], dtype=int))
        self.light_cells = t(np.array([e.cell for e in layout.lights], dtype=int))
        self.stop_cells = t(np.array([e.cell for e in layout.stops], dtype=int))
        self.n_elements = len(layout.elements)
        centers = layout.cell_centers_ft()
        self.centers = torch.as_tensor(centers, dtype=dtype, device=self.device)
        self.light_centers = self.centers[self.light_cells]
        self.stop_centers = self.centers[self.stop_cells]
        self.length_ft = layout.n_cells * layout.cell_ft
        end = torch.zeros(self.k, dtype=dtype, device=self.device)
        end[0] = 1.0
        self._end_row = end  # the end cell stays put

    def _kernel(self, params: ParameterSource) -> dict[str, Tensor]:
        """The constrained parameters, plus what every step uses: the move
        weights per cell and the phase distributions on entering a light or stop."""
        p = params.constrained()
        w = p["move_probs"][self.segment]  # [n_cells, k]
        p["move_weights"] = torch.cat([w[:-1], self._end_row[None]], 0)
        # Queue entry and exit per cell (as `ModelParams.queue_by_cell`); no entry at the end cell.
        entry = p["queue_entry"][self.segment]
        exit_ = p["queue_exit"].expand(self.n_cells)
        if "light_queue_entry" in p:
            in_zone = params.zone >= 0
            entry = torch.where(in_zone, p["light_queue_entry"][params.zone.clamp(min=0)], entry)
            exit_ = torch.where(in_zone, p["light_queue_exit"], exit_)
        p["queue_cell"] = torch.cat([entry[:-1], torch.zeros(1, dtype=self.dtype, device=self.device)])
        p["queue_exit_cell"] = exit_
        p["light_entry"] = p["p_red"][:, None] * p["light_pi"]  # [n_lights, P]
        p["dwell_entry"] = p["p_stop"][:, None] * p["dwell_pi"]
        return p

    def _obs(self, p: dict[str, Tensor], y: Tensor, centers: Tensor) -> Tensor:
        """p(y | cell centers): `[B, n]` for `y` `[B]`."""
        sigma = p["sigma_ft"]
        z = (y[:, None] - centers[None]) / sigma
        normal = torch.exp(-0.5 * z * z) / (sigma * math.sqrt(2 * math.pi))
        return (1 - p["outlier"]) * normal + p["outlier"] / self.length_ft

    def log_likelihood(self, params: ParameterSource, batch: ObservationBatch) -> Tensor:
        """`[B]` exact log p(y_1 … y_m | y_0) per trip."""
        p = self._kernel(params)
        dtype, dev = self.dtype, self.device
        y = torch.as_tensor(batch.y, dtype=dtype, device=dev)
        mask = torch.as_tensor(batch.mask, device=dev)
        sched = torch.as_tensor(batch.sched_steps, dtype=torch.long, device=dev)
        n_steps = y.shape[1] - 1
        observed_steps = set(np.flatnonzero(batch.mask.any(0)).tolist())

        # Step 0: the prior of `ReferenceChain.initial`, times the first observation.
        state = self._initial(p, sched)
        state, _ = self._observe(p, state, y[:, 0], mask[:, 0])
        total = torch.zeros(y.shape[0], dtype=dtype, device=dev)
        for n in range(1, n_steps + 1):
            state = self._step(p, state, n, sched)
            if n in observed_steps:
                state, log_c = self._observe(p, state, y[:, n], mask[:, n])
                total = total + log_c
        return total

    @torch.no_grad()
    def forecast(self, params: ParameterSource, batch: ObservationBatch, horizons: Sequence[int]) -> Forecast:
        """Position forecasts from every observation: the distribution over
        cells `h` steps after each observed step, given the observations up to
        and including it, for each `h` in `horizons` (steps, ≥ 0)."""
        p = self._kernel(params)
        dtype, dev = self.dtype, self.device
        y = torch.as_tensor(batch.y, dtype=dtype, device=dev)
        mask = torch.as_tensor(batch.mask, device=dev)
        sched = torch.as_tensor(batch.sched_steps, dtype=torch.long, device=dev)
        horizons = sorted(set(int(h) for h in horizons))

        # Filter, keeping the state of each trip at each of its observations.
        origins: list[tuple[Tensor, int]] = []
        saved: list[State] = []
        state = self._initial(p, sched)
        for n in range(y.shape[1]):
            if n:
                state = self._step(p, state, n, sched)
            if batch.mask[:, n].any():
                state, _ = self._observe(p, state, y[:, n], mask[:, n])
                rows = torch.nonzero(mask[:, n]).reshape(-1)
                origins.append((rows, n))
                saved.append(State(*(part[rows] for part in state)))

        # Roll every saved state forward with no observations, all at once.
        trip = torch.cat([rows for rows, _ in origins])
        start = torch.cat([torch.full((len(rows),), n, dtype=torch.long, device=dev) for rows, n in origins])
        state = State(*(torch.cat([s[i] for s in saved]) for i in range(len(State._fields))))
        row_sched = sched[trip]
        out = torch.zeros(len(trip), len(horizons), self.n_cells, dtype=dtype, device=dev)
        k = 0
        for h in range(horizons[-1] + 1):
            if h:
                state = self._step(p, state, (start + h)[:, None], row_sched)
            if h == horizons[k]:
                out[:, k] = self._positions(state)
                k += 1
        return Forecast(trip.cpu().numpy(), start.cpu().numpy(), np.array(horizons), out.cpu().numpy())

    def _initial(self, p: dict[str, Tensor], sched: Tensor) -> "State":
        """The prior of `ReferenceChain.initial` (unnormalised)."""
        dtype, dev = self.dtype, self.device
        b, n_phases = sched.shape[0], p["light_pi"].shape[-1]
        hold = (sched > 0).to(dtype) * p["p_hold"][None]
        move = torch.ones(b, self.n_cells, dtype=dtype, device=dev)
        move = move.index_put((torch.arange(b, device=dev)[:, None], self.stop_cells[None].expand(b, -1)), 1 - hold)
        light = torch.zeros(b, len(self.light_cells), n_phases, dtype=dtype, device=dev)
        dwell = torch.zeros(b, len(self.stop_cells), n_phases, dtype=dtype, device=dev)
        return State(move, torch.zeros_like(move), light, dwell, hold)

    def _step(self, p: dict[str, Tensor], state: "State", n: int | Tensor, sched: Tensor) -> "State":
        """One 1 s transition to step `n` (an int, or `[B, 1]` per trip)."""
        move, queue, light, dwell, hold = state
        dtype, dev = self.dtype, self.device
        b, n_lights, n_stops = move.shape[0], light.shape[1], dwell.shape[1]
        w, light_entry, dwell_entry = p["move_weights"], p["light_entry"], p["dwell_entry"]
        lq, dq = p["light_q"][:, None], p["dwell_q"][:, None]
        zeros_phase = torch.zeros(b, 1, dtype=dtype, device=dev)

        # Queueing: moving buses enter with `queue_cell`, queued ones leave with
        # `queue_exit` and advance. Then scatter each cell's advancing mass.
        a, r = p["queue_cell"], p["queue_exit_cell"]
        advancing = move * (1 - a) + queue * r
        flow = (advancing[:, :, None] * w[None]).reshape(b, -1)
        new_move = torch.zeros(b, self.n_cells, dtype=dtype, device=dev).index_add(
            1, self.move_dest, flow[:, self.move_pos])
        arrivals = torch.zeros(b, self.n_elements, dtype=dtype, device=dev).index_add(
            1, self.arrive_elem, flow[:, self.arrive_pos])
        if "crawl_probs" in p:
            # Queued buses that stay creep forward, arriving at elements as moving ones do.
            creep = (queue * (1 - r))[:, :, None] * p["crawl_probs"][None, None]
            creep = creep.reshape(b, -1)
            new_queue = (move * a).index_add(1, self.move_dest, creep[:, self.move_pos])
            arrivals = arrivals.index_add(1, self.arrive_elem, creep[:, self.arrive_pos])
        else:
            new_queue = move * a + queue * (1 - r)
        at_light = arrivals[:, self.light_elem]
        at_stop = arrivals[:, self.stop_elem]

        # Phase chains: stay with 1 - q, advance with q, leave from the last phase.
        l_adv, d_adv = light * lq, dwell * dq
        new_light = light - l_adv + torch.cat([zeros_phase[:, None].expand(b, n_lights, 1), l_adv[..., :-1]], -1)
        new_dwell = dwell - d_adv + torch.cat([zeros_phase[:, None].expand(b, n_stops, 1), d_adv[..., :-1]], -1)
        new_light = new_light + at_light[:, :, None] * light_entry[None]
        new_dwell = new_dwell + at_stop[:, :, None] * dwell_entry[None]

        # Leaving lights, and stops (held at a timepoint until its scheduled departure).
        new_move = new_move.index_add(1, self.light_cells, l_adv[..., -1] + at_light * (1 - p["p_red"]))
        done = d_adv[..., -1] + at_stop * (1 - p["p_stop"])
        early = n < sched
        h = p["p_hold"][None]
        new_move = new_move.index_add(1, self.stop_cells, torch.where(early, done * (1 - h), done + hold))
        hold = torch.where(early, hold + done * h, torch.zeros_like(done))
        return State(new_move, new_queue, new_light, new_dwell, hold)

    def _positions(self, state: "State") -> Tensor:
        """The distribution over cells, `[B, n_cells]`, whatever the bus is doing there."""
        move, queue, light, dwell, hold = state
        pos = (move + queue).index_add(1, self.light_cells, light.sum(-1))
        return pos.index_add(1, self.stop_cells, dwell.sum(-1) + hold)

    def _observe(self, p: dict[str, Tensor], state: "State", y: Tensor, mask: Tensor) -> tuple["State", Tensor]:
        """Weight by the observation where `mask`, normalise; returns the log normalisers (0 where unobserved)."""
        move, queue, light, dwell, hold = state
        y = torch.where(mask, y, torch.zeros_like(y))
        one = torch.ones((), dtype=self.dtype, device=self.device)

        def lik(centers: Tensor) -> Tensor:
            return torch.where(mask[:, None], self._obs(p, y, centers), one)

        cell_lik = lik(self.centers)
        move, queue = move * cell_lik, queue * cell_lik
        light = light * lik(self.light_centers)[:, :, None]
        stop_lik = lik(self.stop_centers)
        dwell = dwell * stop_lik[:, :, None]
        hold = hold * stop_lik
        c = move.sum(1) + queue.sum(1) + light.sum((1, 2)) + dwell.sum((1, 2)) + hold.sum(1)
        c = torch.where(mask, c, one)
        inv = (1 / c)[:, None]
        state = State(move * inv, queue * inv, light * inv[:, :, None], dwell * inv[:, :, None], hold * inv)
        return state, torch.log(c)
