"""Sequential Monte Carlo over a small model protocol, batched over trips × particles.

`run_filter` is both filters:

- **Bootstrap particle filter** (`reference=None`): particles are drawn from
  `p(x_0 | y_0)` (the likelihood is conditional on the first observation,
  as in the discrete model), propagated by the model's simulator and weighted
  at every later ping; multinomial resampling at pings. The product over pings
  of the mean weights is an unbiased estimate of `p(y_1 … y_m | y_0)`.
- **Conditional particle filter with ancestor sampling** (PGAS; Lindsten,
  Jordan & Schön 2014): lane 0 of every trip follows the reference path;
  at each resampling (each ping) its ancestor is drawn with weights
  `w_i · p(x_ref_{t+1:T} | x^i_{0:t})` (the model's `log_ancestor`, up to a
  factor common to all particles), and the model rebuilds lane 0's state from
  the reference and its new ancestor (`continue_reference`), so that latent
  attributes of an episode in progress (e.g. when a wait began) come from
  the ancestor.

With `keep_path`, every lane's state at every step and the ancestors at
pings are kept, and one path per trip is traced back from a lane drawn by
the final weights.

Trips run on one global clock (padded): trip `b` is observed where
`batch.mask[b]`, up to `batch.last[b]`; nothing is resampled after its last
ping. Everything is device-agnostic torch with an explicit `torch.Generator`.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any, Generic, Protocol, Self, TypeVar

import torch
from torch import Tensor

from aaata_gtfs.model.particle.data import TripBatch


@dataclass(frozen=True)
class Tensors:
    """A particle state: a frozen dataclass of tensors with a common leading shape."""

    def map(self, fn: Callable[[Tensor], Tensor]) -> Self:
        return type(self)(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def tensors(self) -> list[tuple[str, Tensor]]:
        return [(f.name, getattr(self, f.name)) for f in fields(self)]


S = TypeVar("S", bound=Tensors)


class SmcModel(Protocol[S]):
    """What the filters need from a model. States are `[B, N]` (trips × particles)."""

    def initial(self, batch: TripBatch, n: int, gen: torch.Generator) -> S:
        """`n` exact draws per trip from `p(x_0 | y_0)`."""
        ...

    def step(self, s: S, t: Tensor, sched: Tensor, gen: torch.Generator) -> S:
        """Simulate one step for every lane, to time `t` (`[B]`), with the
        trips' schedules `sched` (`[B, n_stops]`)."""
        ...

    def log_obs(self, s: S, y: Tensor) -> Tensor:
        """`log p(y | x)`, `[b, N]` for `y` `[b]`."""
        ...

    def reference_aux(self, path: S, batch: TripBatch) -> Any:
        """Anything `log_ancestor` needs about a reference path `[T + 1, B]`."""
        ...

    def log_ancestor(self, s: S, ref_next: S, t: int, rows: Tensor, aux: Any, batch: TripBatch) -> Tensor:
        """`log p(x_ref_{t+1:T} | x^i_{0:t})` up to a term common to all `i`,
        for particles `s` (`[b, N]`, trips `rows`) at time `t` and the
        reference state `ref_next` (`[b]`) at `t + 1`. `-inf` where incompatible."""
        ...

    def continue_reference(self, ref_t: S, prev: S, t: int) -> S:
        """Lane 0's state at `t` (`[B]`): the reference's, with whatever it
        inherits from lane 0's state `prev` at `t - 1` (its ancestor's line)."""
        ...

    def positions(self, s: S) -> Tensor:
        """Distance along the shape (ft) of each state."""
        ...


@dataclass(frozen=True)
class FilterResult(Generic[S]):
    log_lik: Tensor  # [B] log of the estimate of p(y_1 … y_m | y_0)
    ess: Tensor  # [B, max pings] effective sample size / N at each scored ping (nan elsewhere)
    path: S | None  # [T + 1, B] one path per trip (with keep_path)


#: Called at every ping with (trip rows, step, states [b, N], log weights [b, N]).
OnPing = Callable[[Tensor, int, Any, Tensor], None]


def _store_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.int32 if dtype == torch.int64 else dtype


def _set_lane0(s: S, value: S) -> None:
    for (_, f), (_, v) in zip(s.tensors(), value.tensors()):
        f[:, 0] = v


def run_filter(
    model: SmcModel[S],
    batch: TripBatch,
    n: int,
    gen: torch.Generator,
    reference: S | None = None,
    keep_path: bool = False,
    on_ping: OnPing | None = None,
) -> FilterResult[S]:
    """A bootstrap particle filter, or with `reference` (`[T + 1, B]`) the
    conditional particle filter with ancestor sampling."""
    b_size, n_steps, dev = batch.size, batch.n_steps, batch.device
    rows_all = torch.arange(b_size, device=dev)
    mask, last = batch.mask, batch.last
    mask_np = mask.cpu().numpy()
    last_np = last.cpu().numpy()
    resample_at = mask_np & (torch.arange(n_steps + 1).numpy()[None] < last_np[:, None])
    ping_index = (mask.long().cumsum(1) - 1).cpu()
    max_pings = int(mask.sum(1).max())
    ess = torch.full((b_size, max_pings), float("nan"), dtype=torch.float64)

    s = model.initial(batch, n, gen)
    aux = None
    if reference is not None:
        aux = model.reference_aux(reference, batch)
        _set_lane0(s, reference.map(lambda f: f[0]))
    logw = torch.zeros(b_size, n, dtype=torch.float64, device=dev)
    log_lik = torch.zeros(b_size, dtype=torch.float64, device=dev)

    buffers: dict[str, Tensor] = {}
    ancestors: Tensor | None = None
    if keep_path:
        for name, f in s.tensors():
            buffers[name] = torch.empty((n_steps + 1, *f.shape), dtype=_store_dtype(f.dtype), device=dev)
        ancestors = torch.arange(n, dtype=torch.int32, device=dev).expand(n_steps + 1, b_size, n).clone()

    for t in range(n_steps + 1):
        if t > 0:
            prev0 = s.map(lambda f: f[:, 0].clone()) if reference is not None else None
            s = model.step(s, torch.full((b_size,), t, dtype=torch.long, device=dev), batch.sched, gen)
            if reference is not None and prev0 is not None:
                _set_lane0(s, model.continue_reference(reference.map(lambda f: f[t]), prev0, t))
        if keep_path:
            for name, f in s.tensors():
                buffers[name][t] = f
        if not mask_np[:, t].any():
            continue
        rows = torch.as_tensor(mask_np[:, t].nonzero()[0], device=dev)
        s_rows = s.map(lambda f: f[rows])
        if t > 0:
            lw = model.log_obs(s_rows, batch.y[rows, t])
            logw[rows] = lw
            log_lik[rows] += torch.logsumexp(lw, 1) - math.log(n)
            w = torch.softmax(lw, 1)
            ess[rows.cpu(), ping_index[rows.cpu(), t]] = (1.0 / (w * w).sum(1) / n).cpu()
        if on_ping is not None:
            on_ping(rows, t, s_rows, logw[rows])
        if not resample_at[:, t].any():
            continue
        rows = torch.as_tensor(resample_at[:, t].nonzero()[0], device=dev)
        lw = logw[rows]
        anc = torch.multinomial(torch.softmax(lw, 1), n, replacement=True, generator=gen)
        if reference is not None:
            s_rows = s.map(lambda f: f[rows])
            ref_next = reference.map(lambda f: f[t + 1, rows])
            la = lw + model.log_ancestor(s_rows, ref_next, t, rows, aux, batch)
            dead = ~torch.isfinite(la).any(1)
            if dead.any():  # numerically nothing compatible: keep the reference's own line
                la[dead, 0] = 0.0
            anc[:, 0] = torch.multinomial(torch.softmax(la, 1), 1, generator=gen)[:, 0]
        for _, f in s.tensors():
            f[rows] = torch.gather(f[rows], 1, anc)
        if ancestors is not None:
            ancestors[t, rows] = anc.to(torch.int32)
        logw[rows] = 0.0

    path = None
    if keep_path and ancestors is not None:
        lane = torch.multinomial(torch.softmax(logw, 1), 1, generator=gen)[:, 0]
        out = {name: torch.empty((n_steps + 1, b_size), dtype=buf.dtype, device=dev) for name, buf in buffers.items()}
        for t in range(n_steps, -1, -1):
            for name, buf in buffers.items():
                out[name][t] = buf[t, rows_all, lane]
            if t > 0:
                lane = ancestors[t - 1, rows_all, lane].long()
        # Past its last step, a trip's path stays where it was then.
        clip = torch.minimum(torch.arange(n_steps + 1, device=dev)[:, None], last[None]).expand(-1, b_size)
        template = s.map(lambda f: f[:, 0])
        path = type(template)(**{
            name: torch.gather(out[name], 0, clip).to(f.dtype) for name, f in template.tensors()
        })
    return FilterResult(log_lik, ess, path)


def estimate_log_lik(model: SmcModel[S], batch: TripBatch, n: int, gen: torch.Generator, repeats: int) -> Tensor:
    """`[repeats, B]` independent bootstrap estimates of `log p(y_1 … y_m | y_0)`."""
    return torch.stack([run_filter(model, batch, n, gen).log_lik for _ in range(repeats)])
