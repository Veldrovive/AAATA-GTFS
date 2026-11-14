"""The grid model's chain (`chain.ReferenceChain`) under the filters' protocol, for exact checks.

The particle filters and PGAS-SAEM are generic over `smc.SmcModel` and
`saem.Family`; on the grid model's chain they can be checked against exact
answers (the dense forward algorithm, forward–backward marginals, the
L-BFGS MLE of `ForwardModel`). So this is built on dense transition
matrices: small layouts only. The state is the index into `chain.states`;
it's Markov, so the ancestor weight is the one-step transition probability
into the reference's next state.

The transition matrix into step `t` depends on `t` only through which stops
are still early (`t < sched_j`), so all `2^n_stops` matrices are built up
front and each lane picks one by its bit pattern. The prior at the first
ping is `chain.initial(sched) · p(y_0 | state)`, computed per trip on the
host and passed in the trip data (so a `DiscreteModel` belongs to one batch).

`discrete_statistics` and `discrete_m_step` are the complete-data MLE of
`ModelParams` (advance counts per segment, P(red) / P(stop), phase-type entry
phases and exit rates, the noise): with the path fixed, only the advance of a
move clipped at an element is latent, and it's drawn from its conditional.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from aaata_gtfs.model.chain import ModelParams, ReferenceChain
from aaata_gtfs.model.data import TripObservations
from aaata_gtfs.model.layout import Layout
from aaata_gtfs.model.particle.data import TripBatch, make_trip_batch
from aaata_gtfs.model.particle.smc import FilterBatch, pytree, set_lane0

#: The most stops a dense discrete model is built for (2^n matrices).
MAX_STOPS = 8


@pytree()
@dataclass(frozen=True)
class DState:
    idx: Array  # int32: index into chain.states


@pytree()
@dataclass(frozen=True)
class DTrip:
    sched: Array  # [B, n_stops]
    init_logits: Array  # [B, n_states]


@pytree("n_stops")
@dataclass(frozen=True)
class DiscreteModel:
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

    def trip_data(self, batch: FilterBatch) -> DTrip:
        return DTrip(batch.sched, self.init_logits)

    def initial(self, key: Array, batch: FilterBatch, trip: DTrip, n: int) -> DState:
        b = trip.init_logits.shape[0]
        return DState(jax.random.categorical(key, trip.init_logits[:, None, :], axis=-1,
                                             shape=(b, n)).astype(jnp.int32))

    def step(self, key: Array, s: DState, t: Array, trip: DTrip) -> tuple[DState, Array]:
        b, n = s.idx.shape
        rows = self.cum[self._pattern(t, trip.sched)[:, None], s.idx]  # [B, N, S]
        u = (1 - jax.random.uniform(key, (b, n, 1))) * rows[..., -1:]
        idx = jnp.minimum((rows < u).sum(-1), rows.shape[-1] - 1).astype(jnp.int32)
        return DState(idx), jnp.zeros((b, n), dtype=bool)

    def after_ping(self, s: DState) -> DState:
        return s

    def log_obs(self, s: DState, y: Array, repeat: Array) -> Array:
        z = (y[:, None] - self.centres[s.idx]) / self.sigma
        normal = jnp.exp(-0.5 * z * z) / (self.sigma * jnp.sqrt(2 * jnp.pi))
        return jnp.log((1 - self.outlier) * normal + self.outlier / self.total_ft)

    def reference_aux(self, path: DState, last: Array, mask: Array | None = None,
                      repeat: Array | None = None) -> None:
        return None

    def log_ancestor(self, s: DState, ref_next: DState, t: Array, trip: DTrip, aux_next: None) -> Array:
        pattern = self._pattern(jnp.broadcast_to(t + 1, (s.idx.shape[0],)), trip.sched)
        return self.log_mat[pattern[:, None], s.idx, ref_next.idx[:, None]]

    def condition_initial(self, s: DState, ref0: DState) -> DState:
        return set_lane0(s, ref0)

    def continue_reference(self, ref_t: DState, prev: DState, t: Array) -> DState:
        return ref_t

    def positions(self, s: DState) -> Array:
        return self.centres[s.idx]


def discrete_model(chain: ReferenceChain, batch: TripBatch) -> DiscreteModel:
    """The chain for the filters on `batch`, with each trip's prior `initial(sched) · p(y_0 | state)`."""
    n_stops = len(chain.layout.stops)
    if n_stops > MAX_STOPS:
        raise ValueError(f"{n_stops} stops: the dense discrete model is for small layouts")
    # Step 1 with schedules that make exactly the stops in each bit pattern early.
    m = np.stack([chain.transition_matrix(1, [2 if pattern >> j & 1 else 0 for j in range(n_stops)])
                  for pattern in range(2**n_stops)])
    cells = np.array([chain.cell(s) for s in chain.states])
    layout, p = chain.layout, chain.params
    y0 = batch.y[:, 0]
    with np.errstate(divide="ignore"):
        log_m = np.log(m)
        logits = np.stack([np.log(chain.initial(list(batch.sched[b])) * chain.obs_likelihood(float(y0[b])))
                           for b in range(len(y0))])
    return DiscreteModel(
        jnp.asarray(np.cumsum(m, 2)), jnp.asarray(log_m), jnp.asarray((cells + 0.5) * layout.cell_ft),
        jnp.asarray(p.sigma_ft, dtype=jnp.float64), jnp.asarray(p.outlier, dtype=jnp.float64),
        jnp.asarray(float(layout.n_cells * layout.cell_ft)), jnp.asarray(logits), n_stops)


def discrete_batch(trips: Sequence[TripObservations]) -> TripBatch:
    """The grid model's trips (schedules at its timepoints) for the filters."""
    return make_trip_batch([t.steps for t in trips], [t.dist_ft for t in trips], [t.sched_steps for t in trips])


@dataclass(frozen=True)
class DiscreteStats:
    move: np.ndarray  # [n_segments, max_advance + 1] advances drawn
    light_arrivals: np.ndarray
    light_reds: np.ndarray
    light_entry: np.ndarray  # [n_lights, P] entry phases
    light_steps: np.ndarray  # steps spent in a phase
    light_advances: np.ndarray  # of which left the phase
    stop_arrivals: np.ndarray
    stop_dwells: np.ndarray
    stop_entry: np.ndarray
    stop_steps: np.ndarray
    stop_advances: np.ndarray
    obs_n: np.ndarray
    obs_outliers: np.ndarray
    obs_sumsq: np.ndarray

    def blend(self, new: "DiscreteStats", gamma: float) -> "DiscreteStats":
        return DiscreteStats(**{f.name: (1 - gamma) * getattr(self, f.name) + gamma * getattr(new, f.name)
                                for f in fields(self)})


def discrete_statistics(chain: ReferenceChain, path: np.ndarray, batch: TripBatch,
                        rng: np.random.Generator) -> DiscreteStats:
    """The statistics of paths `[T + 1, B]` (indices into `chain.states`)."""
    p, layout = chain.params, chain.layout
    n_lights, n_stops, n_ph = len(layout.lights), len(layout.stops), p.n_phases
    st = {
        "move": np.zeros((layout.n_segments, layout.max_advance + 1)),
        "light_arrivals": np.zeros(n_lights), "light_reds": np.zeros(n_lights),
        "light_entry": np.zeros((n_lights, n_ph)), "light_steps": np.zeros(n_lights),
        "light_advances": np.zeros(n_lights),
        "stop_arrivals": np.zeros(n_stops), "stop_dwells": np.zeros(n_stops),
        "stop_entry": np.zeros((n_stops, n_ph)), "stop_steps": np.zeros(n_stops), "stop_advances": np.zeros(n_stops),
    }
    for b in range(path.shape[1]):
        for t in range(1, int(batch.last[b]) + 1):
            prev, cur = chain.states[path[t - 1, b]], chain.states[path[t, b]]
            if prev.kind == "move" and prev.index != layout.end_cell:
                c = prev.index
                seg = chain.segment[c]
                js = np.flatnonzero(chain.dest[c] == chain.cell(cur))
                w = p.move_probs[seg, js]
                j = int(rng.choice(js, p=w / w.sum()))
                st["move"][seg, j] += 1
                e = int(chain.arrival[c, j])
                if e >= 0:
                    cell = int(chain.dest[c, j])
                    if cell in chain.light_index:
                        i = chain.light_index[cell]
                        st["light_arrivals"][i] += 1
                        if cur.kind == "light":
                            st["light_reds"][i] += 1
                            st["light_entry"][i, cur.phase] += 1
                    else:
                        js_ = chain.stop_index[cell]
                        st["stop_arrivals"][js_] += 1
                        if cur.kind == "dwell":
                            st["stop_dwells"][js_] += 1
                            st["stop_entry"][js_, cur.phase] += 1
            elif prev.kind == "light":
                st["light_steps"][prev.index] += 1
                st["light_advances"][prev.index] += cur != prev
            elif prev.kind == "dwell":
                st["stop_steps"][prev.index] += 1
                st["stop_advances"][prev.index] += cur != prev
    cells = np.array([chain.cell(s) for s in chain.states])
    centres = (cells + 0.5) * layout.cell_ft
    mask = batch.mask.T
    y = batch.y.T[mask]
    x = centres[path[mask]]
    normal = (1 - p.outlier) * np.exp(-0.5 * ((y - x) / p.sigma_ft) ** 2) / (p.sigma_ft * np.sqrt(2 * np.pi))
    out_lik = p.outlier / (layout.n_cells * layout.cell_ft)
    out = rng.random(len(y)) < out_lik / (out_lik + normal)
    return DiscreteStats(**st, obs_n=np.asarray(float(len(y))), obs_outliers=np.asarray(float(out.sum())),
                         obs_sumsq=np.asarray(float(((y - x) ** 2)[~out].sum())))


def discrete_m_step(st: DiscreteStats, weight: float = 0.01) -> ModelParams:
    """Complete-data MLE with `weight` pseudo-counts (uniform advances and
    phases, probabilities 1/2, 20 ft noise, 1% outliers)."""
    w = weight

    def rows(counts: np.ndarray) -> np.ndarray:
        return (counts + w / counts.shape[1]) / (counts.sum(1, keepdims=True) + w)

    def prop(k: np.ndarray, n: np.ndarray, p0: float = 0.5) -> np.ndarray:
        return (k + w * p0) / (n + w)

    n_in = st.obs_n - st.obs_outliers
    return ModelParams(
        move_probs=rows(st.move),
        p_red=prop(st.light_reds, st.light_arrivals),
        light_pi=rows(st.light_entry),
        light_q=np.clip(prop(st.light_advances, st.light_steps), 1e-6, 1 - 1e-6),
        p_stop=prop(st.stop_dwells, st.stop_arrivals),
        dwell_pi=rows(st.stop_entry),
        dwell_q=np.clip(prop(st.stop_advances, st.stop_steps), 1e-6, 1 - 1e-6),
        sigma_ft=float(np.sqrt((st.obs_sumsq + w * 20.0**2) / (n_in + w))),
        outlier=float(prop(st.obs_outliers, st.obs_n, 0.01)),
    )


@dataclass(frozen=True)
class DiscreteFamily:
    """The grid model's chain as a `saem.Family` (for checking SAEM against the MLE)."""

    layout: Layout
    weight: float = 0.01

    def model(self, params: ModelParams, batch: TripBatch, options: object = None) -> DiscreteModel:
        return discrete_model(ReferenceChain(self.layout, params), batch)

    def gibbs(self, params: ModelParams, model: DiscreteModel, path: DState, batch: TripBatch,
              rng: np.random.Generator) -> DState:
        return path

    def statistics(self, params: ModelParams, model: DiscreteModel, path: DState, batch: TripBatch,
                   rng: np.random.Generator) -> DiscreteStats:
        return discrete_statistics(ReferenceChain(self.layout, params), np.asarray(path.idx), batch, rng)

    def m_step(self, stats: DiscreteStats) -> ModelParams:
        return discrete_m_step(stats, self.weight)
