"""The discrete model's chain (`chain.ReferenceChain`) under the SMC protocol.

Used to check the generic filters and PGAS-SAEM against exact answers (the
dense forward algorithm and `ForwardModel`), so it's built on the dense
transition matrices: small layouts only. The state is the index into
`chain.states`; it's Markov, so the ancestor weight is the one-step
transition probability into the reference's next state.

`discrete_statistics` and `discrete_m_step` are the complete-data MLE of
`ModelParams` (advance counts per segment, P(red) / P(stop), phase-type entry
phases and exit rates, the noise): with the path fixed, only the advance of a
move clipped at an element is latent, and it's drawn from its conditional.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch
from torch import Tensor

from aaata_gtfs.model.chain import ModelParams, ReferenceChain
from aaata_gtfs.model.layout import Layout
from aaata_gtfs.model.particle.data import TripBatch
from aaata_gtfs.model.particle.smc import SmcModel, Tensors


@dataclass(frozen=True)
class DState(Tensors):
    idx: Tensor  # long: index into chain.states


class DiscreteSmc:
    """`ReferenceChain` for the filters (CPU, dense)."""

    def __init__(self, chain: ReferenceChain) -> None:
        self.chain = chain
        self.n_states = len(chain.states)
        cells = np.array([chain.cell(s) for s in chain.states])
        self.centres = torch.as_tensor((cells + 0.5) * chain.layout.cell_ft, dtype=torch.float64)
        self._cache: dict[tuple[bool, ...], tuple[Tensor, Tensor]] = {}

    def matrix(self, step: int, sched: Sequence[int]) -> tuple[Tensor, Tensor]:
        """The transition matrix into `step` and its row-wise cumulative sums.
        It depends on the step only through which stops are still early."""
        key = tuple(step < s for s in sched)
        if key not in self._cache:
            m = torch.as_tensor(self.chain.transition_matrix(step, list(sched)), dtype=torch.float64)
            self._cache[key] = (m, torch.cumsum(m, 1))
        return self._cache[key]

    def initial(self, batch: TripBatch, n: int, gen: torch.Generator) -> DState:
        out = []
        for b in range(batch.size):
            sched = batch.sched[b].tolist()
            alpha = self.chain.initial(sched) * self.chain.obs_likelihood(float(batch.y[b, 0]))
            out.append(torch.multinomial(torch.as_tensor(alpha / alpha.sum()), n, replacement=True, generator=gen))
        return DState(torch.stack(out))

    def step(self, s: DState, t: Tensor, sched: Tensor, gen: torch.Generator) -> DState:
        b, n = s.idx.shape
        cums = torch.stack([self.matrix(int(t[r]), sched[r].tolist())[1] for r in range(b)])
        rows = cums[torch.arange(b)[:, None], s.idx]  # [b, n, n_states]
        u = (1 - torch.rand((b, n, 1), dtype=torch.float64, generator=gen)) * rows[..., -1:]
        return DState(torch.searchsorted(rows, u)[..., 0].clamp(max=self.n_states - 1))

    def log_obs(self, s: DState, y: Tensor) -> Tensor:
        out = torch.empty(s.idx.shape, dtype=torch.float64)
        for r in range(s.idx.shape[0]):
            lik = torch.as_tensor(self.chain.obs_likelihood(float(y[r])), dtype=torch.float64)
            out[r] = torch.log(lik[s.idx[r]])
        return out

    def reference_aux(self, path: DState, batch: TripBatch) -> Any:
        return None

    def log_ancestor(self, s: DState, ref_next: DState, t: int, rows: Tensor, aux: Any, batch: TripBatch) -> Tensor:
        out = torch.empty(s.idx.shape, dtype=torch.float64)
        for r, b in enumerate(rows.tolist()):
            m, _ = self.matrix(t + 1, batch.sched[b].tolist())
            out[r] = torch.log(m[s.idx[r], ref_next.idx[r]])
        return out

    def continue_reference(self, ref_t: DState, prev: DState, t: int) -> DState:
        return ref_t

    def positions(self, s: DState) -> Tensor:
        return self.centres[s.idx]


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


def discrete_statistics(model: DiscreteSmc, path: DState, batch: TripBatch, gen: torch.Generator) -> DiscreteStats:
    chain, p = model.chain, model.chain.params
    layout = chain.layout
    rng = np.random.default_rng(int(torch.randint(0, 2**62, (1,), generator=gen)))
    n_lights, n_stops, n_ph = len(layout.lights), len(layout.stops), p.n_phases
    st = {
        "move": np.zeros((layout.n_segments, layout.max_advance + 1)),
        "light_arrivals": np.zeros(n_lights), "light_reds": np.zeros(n_lights),
        "light_entry": np.zeros((n_lights, n_ph)), "light_steps": np.zeros(n_lights),
        "light_advances": np.zeros(n_lights),
        "stop_arrivals": np.zeros(n_stops), "stop_dwells": np.zeros(n_stops),
        "stop_entry": np.zeros((n_stops, n_ph)), "stop_steps": np.zeros(n_stops), "stop_advances": np.zeros(n_stops),
    }
    idx = path.idx.numpy()
    last = batch.last.numpy()
    for b in range(idx.shape[1]):
        for t in range(1, int(last[b]) + 1):
            prev, cur = chain.states[idx[t - 1, b]], chain.states[idx[t, b]]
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
    mask = batch.mask.numpy().T
    y = batch.y.numpy().T[mask]
    x = model.centres.numpy()[idx[mask]]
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
    layout: Layout
    weight: float = 0.01

    def model(self, params: ModelParams) -> DiscreteSmc:
        return DiscreteSmc(ReferenceChain(self.layout, params))

    def statistics(self, model: SmcModel[DState], path: DState, batch: TripBatch,
                   gen: torch.Generator) -> DiscreteStats:
        assert isinstance(model, DiscreteSmc)
        return discrete_statistics(model, path, batch, gen)

    def m_step(self, stats: DiscreteStats) -> ModelParams:
        return discrete_m_step(stats, self.weight)
