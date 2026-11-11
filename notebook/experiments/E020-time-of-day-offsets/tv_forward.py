"""E020 prototype: the forward pass with movement and queue entry varying with the clock.

NOT the production model (`forward.py`): a separate class, so this experiment can
ask how much time of day is worth without changing the chain. It inherits
`ForwardModel`'s initial state and observation update and repeats only the
per-step code, with two per-trip, per-second tables:

- `Offsets.tilt [T, G]`: an exponential tilt per (time bin, parameter group),
  added to the group's move logits as `log p_k + tilt * k` (cells per second
  advanced: a positive tilt speeds the group up);
- `Offsets.queue_logit [T, G]`: added to the group's queue-entry logit.

Each trip supplies its clock (seconds since local midnight at its first step)
and day type; at step `n` its bin is `(clock + n) // BIN_S` for its day type.
With all-zero tables this reproduces `ForwardModel` exactly (checked in
`diagnose.py` against the E019 validation scores).
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from aaata_gtfs.model.chain import ModelParams  # noqa: F401 (documentation of the parameter names)
from aaata_gtfs.model.data import ObservationBatch
from aaata_gtfs.model.forward import Forecast, ForwardModel, ParameterSource, State, _logit  # noqa: F401
from aaata_gtfs.model.network import NetworkLayout

BIN_S = 900  # 15-minute time bins
BINS_PER_DAY = 96
N_DAY_TYPES = 3  # weekday, Saturday, Sunday


@dataclass
class Offsets:
    """Per-time-bin, per-group offsets (tensors on the model's device)."""

    tilt: Tensor  # [T, G]; T = BINS_PER_DAY * N_DAY_TYPES
    queue_logit: Tensor  # [T, G]

    @staticmethod
    def zeros(n_groups: int, device: torch.device, dtype: torch.dtype = torch.float64) -> "Offsets":
        t = torch.zeros(BINS_PER_DAY * N_DAY_TYPES, n_groups, dtype=dtype, device=device)
        return Offsets(t, t)


@dataclass
class TripClock:
    """Clock and day type of each trip in a batch."""

    clock_s: Tensor  # [B] seconds after local midnight at the trip's step 0 (float)
    day_type: Tensor  # [B] long: 0 weekday, 1 Saturday, 2 Sunday


class TimeVaryingForward(ForwardModel):
    """`ForwardModel` with `Offsets`: see the module docstring."""

    def __init__(self, nl: NetworkLayout, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float64) -> None:
        super().__init__(nl.layout, device, dtype)
        self.segment_group = torch.as_tensor(nl.segment_group, dtype=torch.long, device=self.device)
        self.advance = torch.arange(self.k, dtype=dtype, device=self.device)

    def _time_tables(self, p: dict[str, Tensor], offsets: Offsets) -> tuple[Tensor, Tensor]:
        """Move weights `[T, S, k]` and queue entry `[T, S]`, per segment."""
        g = self.segment_group
        log_move = torch.log(p["move_probs"].clamp_min(1e-30))
        w = torch.softmax(log_move[None] + offsets.tilt[:, g][:, :, None] * self.advance[None, None], -1)
        entry = p["queue_entry"].clamp(1e-12, 1 - 1e-12)
        a = torch.sigmoid(torch.logit(entry)[None] + offsets.queue_logit[:, g])
        return w, a

    def _time_bins(self, clock: TripClock, n: int | Tensor) -> Tensor:
        """`[B]` the time bin of each row at step `n`."""
        tod = ((clock.clock_s + n) // BIN_S).long().remainder(BINS_PER_DAY)
        return tod + BINS_PER_DAY * clock.day_type

    def _tv_kernel(self, params: ParameterSource, offsets: Offsets) -> tuple[dict[str, Tensor], Tensor, Tensor]:
        p = self._kernel(params)
        w_table, a_table = self._time_tables(p, offsets)
        return p, w_table, a_table

    def _select(self, w_table: Tensor, a_table: Tensor, bins: Tensor) -> tuple[Tensor, Tensor]:
        """The move weights `[B, n_cells, k]` and queue entry `[B, n_cells]` of these bins' rows."""
        b = bins.shape[0]
        seg = self.segment
        w = w_table[bins[:, None], seg[None]]
        w = torch.cat([w[:, :-1], self._end_row[None, None].expand(b, 1, self.k)], 1)
        a = a_table[bins[:, None], seg[None]]
        a = torch.cat([a[:, :-1], torch.zeros(b, 1, dtype=self.dtype, device=self.device)], 1)
        return w, a

    def _tv_step(self, p: dict[str, Tensor], w: Tensor, a: Tensor, state: State, n: int | Tensor, sched: Tensor) -> State:
        """`ForwardModel._step` with per-trip `w` `[B, n_cells, k]` and `a` `[B, n_cells]`."""
        move, queue, light, dwell, hold = state
        dtype, dev = self.dtype, self.device
        b, n_lights, n_stops = move.shape[0], light.shape[1], dwell.shape[1]
        light_entry, dwell_entry = p["light_entry"], p["dwell_entry"]
        lq, dq = p["light_q"][:, None], p["dwell_q"][:, None]
        zeros_phase = torch.zeros(b, 1, dtype=dtype, device=dev)
        r = p["queue_exit_cell"]
        advancing = move * (1 - a) + queue * r
        flow = (advancing[:, :, None] * w).reshape(b, -1)
        new_move = torch.zeros(b, self.n_cells, dtype=dtype, device=dev).index_add(
            1, self.move_dest, flow[:, self.move_pos])
        arrivals = torch.zeros(b, self.n_elements, dtype=dtype, device=dev).index_add(
            1, self.arrive_elem, flow[:, self.arrive_pos])
        new_queue = move * a + queue * (1 - r)
        at_light = arrivals[:, self.light_elem]
        at_stop = arrivals[:, self.stop_elem]
        l_adv, d_adv = light * lq, dwell * dq
        new_light = light - l_adv + torch.cat([zeros_phase[:, None].expand(b, n_lights, 1), l_adv[..., :-1]], -1)
        new_dwell = dwell - d_adv + torch.cat([zeros_phase[:, None].expand(b, n_stops, 1), d_adv[..., :-1]], -1)
        new_light = new_light + at_light[:, :, None] * light_entry[None]
        new_dwell = new_dwell + at_stop[:, :, None] * dwell_entry[None]
        new_move = new_move.index_add(1, self.light_cells, l_adv[..., -1] + at_light * (1 - p["p_red"]))
        done = d_adv[..., -1] + at_stop * (1 - p["p_stop"])
        early = n < sched
        h = p["p_hold"][None]
        new_move = new_move.index_add(1, self.stop_cells, torch.where(early, done * (1 - h), done + hold))
        hold = torch.where(early, hold + done * h, torch.zeros_like(done))
        return State(new_move, new_queue, new_light, new_dwell, hold)

    def log_likelihood_tv(self, params: ParameterSource, batch: ObservationBatch, clock: TripClock,
                          offsets: Offsets) -> Tensor:
        """`[B]` per-trip log-likelihood, as `ForwardModel.log_likelihood`."""
        p, w_table, a_table = self._tv_kernel(params, offsets)
        dtype, dev = self.dtype, self.device
        y = torch.as_tensor(batch.y, dtype=dtype, device=dev)
        mask = torch.as_tensor(batch.mask, device=dev)
        sched = torch.as_tensor(batch.sched_steps, dtype=torch.long, device=dev)
        n_steps = y.shape[1] - 1
        observed_steps = set(np.flatnonzero(batch.mask.any(0)).tolist())
        state = self._initial(p, sched)
        state, _ = self._observe(p, state, y[:, 0], mask[:, 0])
        total = torch.zeros(y.shape[0], dtype=dtype, device=dev)
        for n in range(1, n_steps + 1):
            w, a = self._select(w_table, a_table, self._time_bins(clock, n - 1))
            state = self._tv_step(p, w, a, state, n, sched)
            if n in observed_steps:
                state, log_c = self._observe(p, state, y[:, n], mask[:, n])
                total = total + log_c
        return total

    @torch.no_grad()
    def forecast_tv(self, params: ParameterSource, batch: ObservationBatch, clock: TripClock, offsets: Offsets,
                    horizons: list[int]) -> Forecast:
        """`ForwardModel.forecast` under `offsets`: the clock advances during the forecast."""
        p, w_table, a_table = self._tv_kernel(params, offsets)
        dtype, dev = self.dtype, self.device
        y = torch.as_tensor(batch.y, dtype=dtype, device=dev)
        mask = torch.as_tensor(batch.mask, device=dev)
        sched = torch.as_tensor(batch.sched_steps, dtype=torch.long, device=dev)
        horizons = sorted(set(int(h) for h in horizons))
        origins: list[tuple[Tensor, int]] = []
        saved: list[State] = []
        state = self._initial(p, sched)
        for n in range(y.shape[1]):
            if n:
                w, a = self._select(w_table, a_table, self._time_bins(clock, n - 1))
                state = self._tv_step(p, w, a, state, n, sched)
            if batch.mask[:, n].any():
                state, _ = self._observe(p, state, y[:, n], mask[:, n])
                rows = torch.nonzero(mask[:, n]).reshape(-1)
                origins.append((rows, n))
                saved.append(State(*(part[rows] for part in state)))
        trip = torch.cat([rows for rows, _ in origins])
        start = torch.cat([torch.full((len(rows),), n, dtype=torch.long, device=dev) for rows, n in origins])
        state = State(*(torch.cat([s[i] for s in saved]) for i in range(len(State._fields))))
        row_sched = sched[trip]
        row_clock = TripClock(clock.clock_s[trip], clock.day_type[trip])
        out = torch.zeros(len(trip), len(horizons), self.n_cells, dtype=dtype, device=dev)
        k = 0
        for h in range(horizons[-1] + 1):
            if h:
                w, a = self._select(w_table, a_table, self._time_bins(row_clock, start + h - 1))
                state = self._tv_step(p, w, a, state, (start + h)[:, None], row_sched)
            if h == horizons[k]:
                out[:, k] = self._positions(state)
                k += 1
        return Forecast(trip.cpu().numpy(), start.cpu().numpy(), np.array(horizons), out.cpu().numpy())
