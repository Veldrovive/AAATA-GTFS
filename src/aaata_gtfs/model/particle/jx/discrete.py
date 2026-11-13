"""The discrete model's chain (`particle.discrete.DiscreteSmc`) for the JAX filters.

For exact checks of the JAX filters on small layouts (dense matrices). The
transition matrix into step `t` depends on `t` only through which stops are
still early (`t < sched_j`), so all `2^n_stops` matrices are built up front
and each lane picks one by its bit pattern. The prior at the first ping is
`chain.initial(sched) · p(y_0 | state)`, computed per trip on the host
(`initial_logits`) and passed in the trip data.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from aaata_gtfs.model.chain import ReferenceChain
from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.jx.smc import JaxBatch, pytree

#: The most stops a dense discrete model is built for (2^n matrices).
MAX_STOPS = 8


@pytree()
@dataclass(frozen=True)
class JDState:
    idx: Array  # int32: index into chain.states


@pytree()
@dataclass(frozen=True)
class JDTrip:
    sched: Array  # [B, n_stops]
    init_logits: Array  # [B, n_states]


@pytree("n_stops")
@dataclass(frozen=True)
class JaxDiscreteModel:
    cum: Array  # [2^n_stops, S, S] row-wise cumulative transition probabilities
    log_mat: Array  # [2^n_stops, S, S]
    centres: Array  # [S] cell centre of each state (ft)
    sigma: Array
    outlier: Array
    total_ft: Array  # n_cells · cell_ft
    init_logits: Array  # [B, S] each trip's prior at its first ping (for one batch)
    n_stops: int

    def _pattern(self, t: Array, sched: Array) -> Array:
        """`[B]` the index of the matrix into step `t` (`[B]`)."""
        early = (t[:, None] < sched).astype(jnp.int32)
        return (early << jnp.arange(self.n_stops, dtype=jnp.int32)[None]).sum(1)

    def trip_data(self, batch: JaxBatch) -> JDTrip:
        return JDTrip(batch.sched, self.init_logits)

    def initial(self, key: Array, batch: JaxBatch, trip: JDTrip, n: int) -> JDState:
        b = trip.init_logits.shape[0]
        return JDState(jax.random.categorical(key, trip.init_logits[:, None, :], axis=-1,
                                              shape=(b, n)).astype(jnp.int32))

    def step(self, key: Array, s: JDState, t: Array, trip: JDTrip) -> tuple[JDState, Array]:
        b, n = s.idx.shape
        rows = self.cum[self._pattern(t, trip.sched)[:, None], s.idx]  # [B, N, S]
        u = (1 - jax.random.uniform(key, (b, n, 1))) * rows[..., -1:]
        idx = jnp.minimum((rows < u).sum(-1), rows.shape[-1] - 1).astype(jnp.int32)
        return JDState(idx), jnp.zeros((b, n), dtype=bool)

    def log_obs(self, s: JDState, y: Array) -> Array:
        z = (y[:, None] - self.centres[s.idx]) / self.sigma
        normal = jnp.exp(-0.5 * z * z) / (self.sigma * jnp.sqrt(2 * jnp.pi))
        return jnp.log((1 - self.outlier) * normal + self.outlier / self.total_ft)

    def reference_aux(self, path: JDState, last: Array) -> None:
        return None

    def log_ancestor(self, s: JDState, ref_next: JDState, t: Array, trip: JDTrip, aux_next: None) -> Array:
        pattern = self._pattern(jnp.broadcast_to(t + 1, (s.idx.shape[0],)), trip.sched)
        return self.log_mat[pattern[:, None], s.idx, ref_next.idx[:, None]]

    def continue_reference(self, ref_t: JDState, prev: JDState, t: Array) -> JDState:
        return ref_t

    def positions(self, s: JDState) -> Array:
        return self.centres[s.idx]


def discrete_model(chain: ReferenceChain, batch: TripBatch) -> JaxDiscreteModel:
    """The chain for the JAX filters on `batch`, with each trip's prior `initial(sched) · p(y_0 | state)`."""
    n_stops = len(chain.layout.stops)
    if n_stops > MAX_STOPS:
        raise ValueError(f"{n_stops} stops: the dense discrete model is for small layouts")
    # Step 1 with schedules that make exactly the stops in each bit pattern early.
    m = np.stack([chain.transition_matrix(1, [2 if pattern >> j & 1 else 0 for j in range(n_stops)])
                  for pattern in range(2**n_stops)])
    cells = np.array([chain.cell(s) for s in chain.states])
    layout, p = chain.layout, chain.params
    y0 = batch.y[:, 0].cpu().numpy()
    sched = batch.sched.cpu().numpy()
    with np.errstate(divide="ignore"):
        log_m = np.log(m)
        logits = np.stack([np.log(chain.initial(list(sched[b])) * chain.obs_likelihood(float(y0[b])))
                           for b in range(len(y0))])
    return JaxDiscreteModel(
        jnp.asarray(np.cumsum(m, 2)), jnp.asarray(log_m), jnp.asarray((cells + 0.5) * layout.cell_ft),
        jnp.asarray(p.sigma_ft, dtype=jnp.float64), jnp.asarray(p.outlier, dtype=jnp.float64),
        jnp.asarray(float(layout.n_cells * layout.cell_ft)), jnp.asarray(logits), n_stops)
