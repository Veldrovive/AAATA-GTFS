"""The bootstrap filter and the conditional filter with ancestor sampling (JAX).

`run_filter` is both filters, batched over trips × particles:

- **Bootstrap particle filter** (`reference=None`): particles are drawn from
  `p(x_0 | y_0)` (the likelihood is conditional on the first observation,
  as in the grid model), propagated by the model's step and weighted at every
  later ping; multinomial resampling at pings. The product over pings of the
  mean weights is an unbiased estimate of `p(y_1 … y_m | y_0)`.
- **Conditional particle filter with ancestor sampling** (PGAS; Lindsten,
  Jordan & Schön 2014): lane 0 of every trip follows the reference path; at
  each resampling (each ping) its ancestor is drawn with weights
  `w_i · p(x_ref_{t+1:T} | x^i_{0:t})` (the model's `log_ancestor`, up to a
  factor common to all particles), and the model rebuilds lane 0's state from
  the reference and its new ancestor (`continue_reference`), so that latent
  attributes of an episode in progress (when a wait began) come from the
  ancestor.

Static shapes, so that a whole pass compiles to one program:

- **Time** runs through `jax.lax.scan` over steps `1 … T` (step 0, the first
  ping, is handled before it). Trips are padded to a common `T`: trip `b` is
  observed where `mask[b]`, up to `last[b]`; nothing is resampled after its
  last ping.
- **Pings.** `FilterBatch` lists, for every step, the trips that ping then
  (`ping_rows`, padded to the most trips pinging at any one step, `P`). At
  each step those `P` rows are weighted, resampled (multinomial, by inverse
  CDF) and, for the conditional filter, the reference's ancestor is drawn;
  padded slots and rows that don't resample (a trip's last ping) are masked.
  With `skip_idle`, steps where no trip pings skip that work (`lax.cond` on a
  scalar, no host synchronisation).
- **Paths.** With `keep_path`, every lane's state at every step (before
  resampling) and the ancestors of the pinging rows are kept, and one path
  per trip is traced back (a reverse scan) from a lane drawn by the final
  weights. `keep_particles` returns those states and dense ancestors and
  weights instead (for replaying one trip).
- **Observations** may depend on the previous ping (held fixes):
  `FilterBatch.repeat` marks pings that repeat their trip's previous one
  exactly, `log_obs` gets it, and the model's `after_ping` updates a
  particle's state once it has been weighed at a ping. Besides the
  log-likelihood, the filters return its part over the pings that are not
  repeats (`log_lik_fresh`): densities in feet under every observation model,
  so models with and without held fixes can be compared on them.
- **PRNG.** Explicit keys: step `t` uses `fold_in(key, t)`, so a pass is
  reproducible from its key.
- **Devices.** Trips are independent, so a `ShardedBatch` splits them over
  devices (`pmap`): host CPU devices (XLA doesn't spread one filter step over
  threads) or GPUs.

The model is an `SmcModel`: a pytree (its arrays are leaves, so a new
parameter value doesn't recompile; sizes are static fields) with the methods
below, all pure. Importing the package turns on float64 (`jax_enable_x64`).
"""

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, fields
from functools import partial
from typing import Any, Protocol, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from aaata_gtfs.model.particle.data import TripBatch, repeat_flags

S = TypeVar("S")


def pytree[C](*meta: str) -> Callable[[type[C]], type[C]]:
    """Class decorator (above `@dataclass(frozen=True)`): register the
    dataclass as a pytree; fields named in `meta` are static (part of the
    compiled program's cache key), the rest are leaves."""

    def register(cls: type[C]) -> type[C]:
        names = [f.name for f in fields(cls)]  # pyrefly: ignore[bad-argument-type]
        jax.tree_util.register_dataclass(cls, data_fields=[n for n in names if n not in meta], meta_fields=list(meta))
        return cls

    return register


def tree_map(fn: Callable[..., Any], *trees: Any) -> Any:
    return jax.tree_util.tree_map(fn, *trees)


def to_host(tree: Any) -> Any:
    """A pytree of device arrays as numpy arrays."""
    return tree_map(np.asarray, tree)


class CrossingCapExceeded(RuntimeError):
    """A step crossed more elements than the fixed number of crossing passes."""


@pytree()
@dataclass(frozen=True)
class FilterBatch:
    """`TripBatch` on the device, with each step's pinging trips."""

    y: Array  # [B, T + 1] float64
    mask: Array  # [B, T + 1] bool
    last: Array  # [B] int32
    sched: Array  # [B, n_stops] int32 (NO_HOLD = -1)
    resample0: Array  # [B] bool: resample at step 0 (every trip pings there)
    #: Steps 1 … T (row 0 unused): the trips pinging at each step, padded
    #: with B to the most at any step, P.
    ping_rows: Array  # [T + 1, P] int32
    ping_valid: Array  # [T + 1, P] bool
    resample: Array  # [T + 1, P] bool: valid and before the trip's last step
    slot: Array  # [T + 1, B] int32: each trip's slot in ping_rows (-1 if it doesn't ping)
    repeat: Array  # [B, T + 1] bool: the ping repeats the trip's previous one exactly (`data.repeat_flags`)
    tod: Array  # [B] int32 time codes (`data.tod_code`)

    @property
    def size(self) -> int:
        return self.y.shape[0]

    @property
    def n_steps(self) -> int:
        return self.y.shape[1] - 1


def max_pinging(mask: np.ndarray) -> int:
    """The most trips pinging at any one step after the first (at least 1)."""
    return max(int(mask[:, 1:].sum(0).max()) if mask.shape[1] > 1 else 0, 1)


def make_filter_batch(batch: TripBatch, p: int | None = None) -> FilterBatch:
    """For the filters (done once per batch). `p`: pad the pinging rows to
    this many (default: `max_pinging`)."""
    mask = batch.mask
    last = batch.last.astype(np.int32)
    b_size, t1 = mask.shape
    resample = mask & (np.arange(t1)[None] < last[:, None])
    p = max_pinging(mask) if p is None else p
    rows = np.full((t1, p), b_size, dtype=np.int32)
    valid = np.zeros((t1, p), dtype=bool)
    res = np.zeros((t1, p), dtype=bool)
    slot = np.full((t1, b_size), -1, dtype=np.int32)
    for t in range(1, t1):
        r = np.flatnonzero(mask[:, t])
        rows[t, : len(r)] = r
        valid[t, : len(r)] = True
        res[t, : len(r)] = resample[r, t]
        slot[t, r] = np.arange(len(r))
    return FilterBatch(
        jnp.asarray(batch.y, dtype=jnp.float64), jnp.asarray(mask), jnp.asarray(last),
        jnp.asarray(batch.sched.astype(np.int32)), jnp.asarray(resample[:, 0]), jnp.asarray(rows),
        jnp.asarray(valid), jnp.asarray(res), jnp.asarray(slot), jnp.asarray(repeat_flags(batch.y, mask)),
        jnp.asarray(batch.tod_codes.astype(np.int32)))


@dataclass(frozen=True)
class ShardedBatch:
    """Trips split over `D` devices (e.g. host CPU devices from
    `--xla_force_host_platform_device_count`), each shard a `FilterBatch` of
    `b` trips with the same shapes; the last shard is padded with copies of
    the last trip. Trips are independent, so each device runs its own filter."""

    batch: FilterBatch  # every field with a leading axis D
    trips: np.ndarray  # [D, b] each lane's trip in the original batch
    real: np.ndarray  # [D, b] not padding
    n_trips: int

    @property
    def shards(self) -> int:
        return self.trips.shape[0]

    def shard(self, d: int) -> FilterBatch:
        return tree_map(lambda f: f[d], self.batch)

    def split(self, a: Any) -> Any:
        """`[T + 1, B]` arrays (a state path) → `[D, T + 1, b]` (host arrays)."""
        return tree_map(lambda f: np.moveaxis(np.asarray(f)[:, self.trips], 1, 0), a)

    def join(self, a: Any, axis: int) -> Any:
        """Arrays with `[D, …, b, …]` (`b` at `axis` after D) → `[…, B, …]` in the original order (host arrays)."""
        flat = self.trips.reshape(-1)
        inverse = np.zeros(self.n_trips, dtype=int)
        inverse[flat[self.real.reshape(-1)]] = np.flatnonzero(self.real.reshape(-1))

        def one(f: Array) -> np.ndarray:
            g = np.moveaxis(np.asarray(f), 0, axis)  # [..., D, b, ...]
            g = g.reshape(g.shape[:axis] + (-1,) + g.shape[axis + 2:])
            return np.take(g, inverse, axis=axis)

        return tree_map(one, a)


def make_sharded_batch(batch: TripBatch, shards: int) -> ShardedBatch:
    b_size = batch.size
    per = -(-b_size // shards)
    idx = np.minimum(np.arange(shards * per), b_size - 1).reshape(shards, per)
    real = (np.arange(shards * per) < b_size).reshape(shards, per)
    subs = [TripBatch(batch.y[i], batch.mask[i], batch.last[i], batch.sched[i], batch.tod_codes[i]) for i in idx]
    p = max(max_pinging(sub.mask) for sub in subs)
    parts = [make_filter_batch(sub, p) for sub in subs]
    return ShardedBatch(tree_map(lambda *f: jnp.stack(f), *parts), idx, real, b_size)


def filter_batch(batch: TripBatch, shards: int = 1) -> FilterBatch | ShardedBatch:
    """The batch for `run_filter`, split over `shards` devices if more than one."""
    return make_filter_batch(batch) if shards <= 1 else make_sharded_batch(batch, shards)


class SmcModel(Protocol[S]):
    """What the filters need from a model. States are pytrees of `[B, N]` arrays."""

    def trip_data(self, batch: FilterBatch) -> Any:
        """Per-trip data the other methods need (a pytree with leading axis B)."""
        ...

    def initial(self, key: Array, batch: FilterBatch, trip: Any, n: int) -> S:
        """`n` exact draws per trip from `p(x_0 | y_0)`."""
        ...

    def condition_initial(self, s: S, ref0: S) -> S:
        """The conditional filter's initial states (`[B, N]`) given the
        reference's at step 0 (`[B]`): lane 0 set to it (`set_lane0`), and
        anything the model holds fixed per trip in the conditional filter taken from it."""
        ...

    def step(self, key: Array, s: S, t: Array, trip: Any) -> tuple[S, Array]:
        """One step for every lane to time `t` (`[B]`), and `[B, N]` flags of
        lanes whose step was cut short by a fixed-size loop (must be all False)."""
        ...

    def after_ping(self, s: S) -> S:
        """The states once weighed at a ping (before resampling)."""
        ...

    def log_obs(self, s: S, y: Array, repeat: Array) -> Array:
        """`log p(y | x)`, `[P, N]` for `y` `[P]`."""
        ...

    def reference_aux(self, path: S, last: Array, mask: Array | None = None, repeat: Array | None = None) -> Any:
        """Anything `log_ancestor` needs about a reference path `[T + 1, B]` (leading axes T + 1, B)."""
        ...

    def log_ancestor(self, s: S, ref_next: S, t: Array, trip: Any, aux_next: Any) -> Array:
        """`log p(x_ref_{t+1:T} | x^i_{0:t})` up to a term common to all `i`,
        for particles `s` (`[P, N]`) and the reference at `t + 1` (`[P]`);
        `trip` and `aux_next` are those rows' (aux at `t + 1`). `-inf` where incompatible."""
        ...

    def continue_reference(self, ref_t: S, prev: S, t: Array) -> S:
        """Lane 0's state at `t` (`[B]`): the reference's, with what it inherits from lane 0 at `t - 1`."""
        ...

    def positions(self, s: S) -> Array:
        """Distance along the shape (ft) of each state."""
        ...


def multinomial(key: Array, logits: Array, m: int) -> Array:
    """`[P, m]` draws per row of `logits` `[P, N]`, by inverse CDF (O(N log N), not O(N²))."""
    c = jnp.cumsum(jax.nn.softmax(logits, axis=1), axis=1)
    u = jax.random.uniform(key, (logits.shape[0], m), dtype=c.dtype) * c[:, -1:]
    idx = jax.vmap(lambda ci, ui: jnp.searchsorted(ci, ui, side="right"))(c, u)
    return jnp.minimum(idx, logits.shape[1] - 1).astype(jnp.int32)


def set_lane0(s: Any, value: Any) -> Any:
    """States `[B, N]` with lane 0 set to `value` (`[B]`)."""
    return tree_map(lambda f, v: f.at[:, 0].set(v.astype(f.dtype)), s, value)


@pytree()
@dataclass(frozen=True)
class FilterOut:
    log_lik: Array  # [B]
    log_lik_fresh: Array  # [B] the part over pings that are not repeats
    ess: Array  # [T + 1, P] ESS / N at each step's pinging rows (nan where not scored)
    overflow: Array  # [] lanes whose step was cut short
    path: Any  # [T + 1, B] or None
    picks0: Any  # [B, n_pick] states drawn at step 0 (uniformly: nothing weighs them), or None
    picks: Any  # [T + 1, P, n_pick] filtered states drawn by weight at later pings, or None
    particles: Any  # [T + 1, B, N] every lane's state before resampling (keep_particles), or None
    ancestors: Any  # [T + 1, B, N] the ancestors drawn at each step (identity where none), or None
    log_weights: Any  # [T + 1, B, N] log p(y | x) where the trip pinged after step 0 (else 0), or None


def _filter(model: SmcModel[Any], batch: FilterBatch, key: Array, reference: Any, n: int, keep_path: bool,
            n_pick: int, skip_idle: bool, keep_particles: bool) -> FilterOut:
    b_size, t_steps = batch.size, batch.n_steps
    p_size = batch.ping_rows.shape[1]
    conditional = reference is not None
    keep_states = keep_path or keep_particles
    trip = model.trip_data(batch)
    k_init, k_run, k_final = jax.random.split(key, 3)
    s = model.initial(k_init, batch, trip, n)
    aux = None
    if conditional:
        aux = model.reference_aux(reference, batch.last, batch.mask, batch.repeat)
        s = model.condition_initial(s, tree_map(lambda f: f[0], reference))
    logw = jnp.zeros((b_size, n), dtype=jnp.float64)
    log_lik = jnp.zeros(b_size, dtype=jnp.float64)
    log_fresh = jnp.zeros(b_size, dtype=jnp.float64)
    identity = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32), (p_size, n))

    def ping(t: Array, rows: Array, valid: Array, res: Array, s: Any, logw: Array, log_lik: Array,
             log_fresh: Array, key: Array, weigh: bool) -> tuple[Any, ...]:
        """Weigh (if `weigh`) and resample the trips `rows` (padded with B where not `valid`)."""
        ident = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32), (rows.shape[0], n))
        rc = jnp.minimum(rows, b_size - 1)
        s_r = tree_map(lambda f: f[rc], s)
        if weigh:
            repeat = batch.repeat[rc, t]
            lw = model.log_obs(s_r, batch.y[rc, t], repeat)
            lse = jax.nn.logsumexp(lw, axis=1)
            log_lik = log_lik.at[rows].add(jnp.where(valid, lse - math.log(n), 0.0), mode="drop")
            log_fresh = log_fresh.at[rows].add(jnp.where(valid & ~repeat, lse - math.log(n), 0.0), mode="drop")
            w = jnp.exp(lw - lse[:, None])
            ess = jnp.where(valid, 1.0 / (w * w).sum(1) / n, jnp.nan)
        else:
            lw = logw[rc]
            ess = jnp.full(rows.shape[0], jnp.nan)
        s_r = model.after_ping(s_r)
        k_res, k_anc, k_pick = jax.random.split(key, 3)
        anc = multinomial(k_res, lw, n)
        if conditional:
            t1 = jnp.minimum(t + 1, t_steps)
            ref_next = tree_map(lambda f: f[t1, rc], reference)
            aux_next = tree_map(lambda f: f[t1, rc], aux)
            la = lw + model.log_ancestor(s_r, ref_next, t, tree_map(lambda f: f[rc], trip), aux_next)
            dead = ~jnp.isfinite(la).any(1)  # numerically nothing compatible: keep the reference's own line
            la = la.at[:, 0].set(jnp.where(dead, 0.0, la[:, 0]))
            anc = anc.at[:, 0].set(jax.random.categorical(k_anc, la, axis=1).astype(jnp.int32))
        anc = jnp.where(res[:, None], anc, ident)
        picks = None
        if n_pick:
            pick = multinomial(k_pick, lw, n_pick)
            picks = tree_map(lambda f: jnp.take_along_axis(f, pick, 1), s_r)
        s_new = tree_map(lambda f: jnp.take_along_axis(f, anc, 1), s_r)
        s = tree_map(lambda f, g: f.at[rows].set(g, mode="drop"), s, s_new)
        logw = logw.at[rows].set(jnp.where(res[:, None], 0.0, lw), mode="drop")
        obs_lw = lw if weigh else jnp.zeros_like(lw)
        return s, logw, log_lik, log_fresh, ess, anc, picks, obs_lw

    def ping_step(t: Array, s: Any, logw: Array, log_lik: Array, log_fresh: Array, key: Array) -> tuple[Any, ...]:
        args = (t, batch.ping_rows[t], batch.ping_valid[t], batch.resample[t], s, logw, log_lik, log_fresh, key)
        if not skip_idle:
            return ping(*args, weigh=True)

        def idle(*a: Any) -> tuple[Any, ...]:
            picks = None
            if n_pick:
                picks = tree_map(lambda f: jnp.zeros((p_size, n_pick), f.dtype), s)
            return s, logw, log_lik, log_fresh, jnp.full(p_size, jnp.nan), identity, picks, jnp.zeros((p_size, n))

        return jax.lax.cond(batch.ping_valid[t].any(), lambda *a: ping(*a, weigh=True), idle, *args)

    def dense(rows: Array, part: Array, fill: Array) -> Array:
        """`[P, N]` rows of the pinging trips → `[B, N]` (`fill` elsewhere)."""
        return fill.at[rows].set(part, mode="drop")

    # Step 0: every trip pings (nothing to weigh: the initial draws are from p(x_0 | y_0)).
    stored0 = s  # paths keep each step's states before resampling
    s, logw, log_lik, log_fresh, _, anc0, picks0, _ = ping(
        jnp.int32(0), jnp.arange(b_size, dtype=jnp.int32), batch.mask[:, 0], batch.resample0, s, logw, log_lik,
        log_fresh, jax.random.fold_in(k_run, 0), False)
    ident_b = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32), (b_size, n))

    def body(carry: tuple[Any, ...], xs: tuple[Array, Any]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        s, logw, log_lik, log_fresh, overflow = carry
        t, ref_t = xs
        k_step, k_ping = jax.random.split(jax.random.fold_in(k_run, t))
        prev0 = tree_map(lambda f: f[:, 0], s)
        s, cut = model.step(k_step, s, jnp.full(b_size, t, dtype=jnp.int32), trip)
        if conditional:
            s = set_lane0(s, model.continue_reference(ref_t, prev0, t))
            cut = cut.at[:, 0].set(False)
        overflow = overflow + cut.sum(dtype=jnp.int32)
        stored = s if keep_states else None
        s, logw, log_lik, log_fresh, ess, anc, picks, obs_lw = ping_step(t, s, logw, log_lik, log_fresh, k_ping)
        rows = batch.ping_rows[t]
        extra = None
        if keep_particles:
            extra = (dense(rows, anc, ident_b), dense(rows, obs_lw, jnp.zeros((b_size, n))))
        return (s, logw, log_lik, log_fresh, overflow), (stored, anc if keep_path else None, ess, picks, extra)

    ts = jnp.arange(1, t_steps + 1, dtype=jnp.int32)
    ref_xs = tree_map(lambda f: f[1:], reference) if conditional else None
    (s, logw, log_lik, log_fresh, overflow), (stored, ancs, ess, picks, extra) = jax.lax.scan(
        body, (s, logw, log_lik, log_fresh, jnp.zeros((), dtype=jnp.int32)), (ts, ref_xs))

    def cat0(first: Array, rest: Array) -> Array:
        return jnp.concatenate([first[None], rest], 0)

    ess = cat0(jnp.full(p_size, jnp.nan), ess)
    if n_pick:
        picks = tree_map(lambda f: cat0(jnp.zeros_like(f[0]), f), picks)
    path = particles = ancestors = log_weights = None
    if keep_particles:
        particles = tree_map(cat0, stored0, stored)
        ancestors = cat0(anc0, extra[0])
        log_weights = cat0(jnp.zeros((b_size, n)), extra[1])
    if keep_path:
        b_idx = jnp.arange(b_size)
        lane = jax.random.categorical(k_final, logw, axis=1).astype(jnp.int32)

        def back(lane: Array, xs: tuple[Any, Array, Array]) -> tuple[Array, Any]:
            st, anc, sl = xs  # the states at t, and the ancestors drawn at t - 1 (by slot)
            out = tree_map(lambda f: f[b_idx, lane], st)
            lane = jnp.where(sl >= 0, anc[jnp.maximum(sl, 0), lane], lane)
            return lane, out

        # Steps T … 2 go back through the ancestors of steps T - 1 … 1, step 1 through step 0's.
        anc_prev = cat0(jnp.zeros_like(ancs[0]), ancs[:-1])
        lane, path = jax.lax.scan(back, lane, (stored, anc_prev, batch.slot[:-1]), reverse=True)
        lane = jnp.take_along_axis(anc0, lane[:, None], 1)[:, 0]  # (row 0 of the scan isn't used: slot -1)
        path = tree_map(lambda f0, f: cat0(f0[b_idx, lane], f), stored0, path)
        # Past its last step, a trip's path stays where it was then.
        clip = jnp.minimum(jnp.arange(t_steps + 1)[:, None], batch.last[None])
        path = tree_map(lambda f: jnp.take_along_axis(f, clip, 0), path)
    return FilterOut(log_lik, log_fresh, ess, overflow, path, picks0, picks, particles, ancestors, log_weights)


_filter_jit = jax.jit(_filter, static_argnames=("n", "keep_path", "n_pick", "skip_idle", "keep_particles"))


@functools.cache
def _filter_pmap(n: int, keep_path: bool, skip_idle: bool) -> Any:
    return jax.pmap(partial(_filter, n=n, keep_path=keep_path, n_pick=0, skip_idle=skip_idle, keep_particles=False),
                    in_axes=(None, 0, 0, 0))


@dataclass(frozen=True)
class FilterResult:
    log_lik: np.ndarray  # [B] log of the estimate of p(y_1 … y_m | y_0)
    log_lik_fresh: np.ndarray  # [B] its part over the pings that are not repeats (densities in ft)
    ess: np.ndarray  # [B, max pings] ESS / N at each scored ping (nan elsewhere)
    overflow: int  # lanes whose step needed more crossing passes than the cap (0, or an error was raised)
    path: Any  # [T + 1, B] one path per trip (with keep_path)
    picks0: Any  # [B, n_pick] (with n_pick): states at the first ping
    picks: Any  # [T + 1, P, n_pick] (with n_pick): filtered states at later pings, by `FilterBatch.ping_rows`
    particles: Any  # [T + 1, B, N] (with keep_particles): every lane's state before resampling
    ancestors: Any  # [T + 1, B, N] (with keep_particles): ancestors drawn (identity where none)
    log_weights: Any  # [T + 1, B, N] (with keep_particles): observation log-weights at pings after the first


def ess_by_ping(batch: FilterBatch, ess: np.ndarray) -> np.ndarray:
    """`[T + 1, P]` per-step ESS → `[B, max pings]` (the first ping's is nan)."""
    mask = np.asarray(batch.mask)
    rows, valid = np.asarray(batch.ping_rows), np.asarray(batch.ping_valid)
    ping_index = np.cumsum(mask, 1) - 1
    out = np.full((mask.shape[0], int(mask.sum(1).max())), np.nan)
    t, p = np.nonzero(valid)
    keep = t > 0
    t, p = t[keep], p[keep]
    b = rows[t, p]
    out[b, ping_index[b, t]] = ess[t, p]
    return out


def run_filter(model: SmcModel[S], batch: FilterBatch | ShardedBatch, n: int, key: Array,
               reference: S | None = None, keep_path: bool = False, n_pick: int = 0, skip_idle: bool = True,
               check_overflow: bool = True, keep_particles: bool = False) -> FilterResult:
    """A bootstrap particle filter, or with `reference` (`[T + 1, B]`) the
    conditional particle filter with ancestor sampling. Raises
    `CrossingCapExceeded` if any lane's step was cut short (unless
    `check_overflow` is False; the count is in the result either way).

    With a `ShardedBatch`, the trips run on its devices in parallel (the
    model must hold no per-trip arrays; `n_pick` and `keep_particles` need an
    unsharded batch)."""
    if isinstance(batch, ShardedBatch):
        if n_pick or keep_particles:
            raise ValueError("n_pick and keep_particles need an unsharded batch")
        ref = None if reference is None else batch.split(reference)
        out = _filter_pmap(n, keep_path, skip_idle)(model, batch.batch, jax.random.split(key, batch.shards), ref)
        overflow = int(np.asarray(out.overflow).sum())
        ess_parts = [ess_by_ping(batch.shard(d), np.asarray(out.ess[d])) for d in range(batch.shards)]
        width = max(e.shape[1] for e in ess_parts)
        ess = np.concatenate([np.pad(e, ((0, 0), (0, width - e.shape[1])), constant_values=np.nan)
                              for e in ess_parts]).reshape(batch.shards, -1, width)
        log_lik, ess = np.asarray(batch.join(out.log_lik, 0)), np.asarray(batch.join(ess, 0))
        log_fresh = np.asarray(batch.join(out.log_lik_fresh, 0))
        path = None if out.path is None else batch.join(out.path, 1)
        result = FilterResult(log_lik, log_fresh, ess, overflow, path, None, None, None, None, None)
    else:
        out = _filter_jit(model, batch, key, reference, n=n, keep_path=keep_path, n_pick=n_pick,
                          skip_idle=skip_idle, keep_particles=keep_particles)
        result = FilterResult(np.asarray(out.log_lik), np.asarray(out.log_lik_fresh),
                              ess_by_ping(batch, np.asarray(out.ess)), int(out.overflow),
                              out.path, out.picks0, out.picks, out.particles, out.ancestors, out.log_weights)
    if check_overflow and result.overflow:
        raise CrossingCapExceeded(f"{result.overflow} lane-steps crossed more elements than the crossing cap allows")
    return result


def estimate_log_lik(model: SmcModel[S], batch: FilterBatch | ShardedBatch, n: int, key: Array, repeats: int,
                     skip_idle: bool = True) -> np.ndarray:
    """`[repeats, B]` independent bootstrap estimates of `log p(y_1 … y_m | y_0)`."""
    return estimate_log_lik_parts(model, batch, n, key, repeats, skip_idle)[0]


def estimate_log_lik_parts(model: SmcModel[S], batch: FilterBatch | ShardedBatch, n: int, key: Array, repeats: int,
                           skip_idle: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """`estimate_log_lik`, and the same runs' part over the pings that are
    not repeats (`FilterResult.log_lik_fresh`), each `[repeats, B]`."""
    runs = [run_filter(model, batch, n, k, skip_idle=skip_idle) for k in jax.random.split(key, repeats)]
    return np.stack([r.log_lik for r in runs]), np.stack([r.log_lik_fresh for r in runs])
