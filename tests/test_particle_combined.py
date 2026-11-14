"""The particle model with E031's parts on together, against independent references.

E031 fits acceleration from standstill (E029), time-of-day offsets (E030),
Student-t errors (E028) and, on one GPU, the per-trip speed factor (E027),
each tested alone in its own file. Here they are on at once (σ free):

1. the simulator against the spec: each drawn step's log length is
   `seg_mu + accel[a] + tod[h] + u` plus a normal of the segment's sd;
2. the filters' step against the simulator in distribution (positions,
   modes, kinds, the acceleration zone), on a trip whose clock crosses a
   time-of-day bin edge, with power checks (the step without the offsets,
   or without `u`, must fail);
3. `log_ancestor` against Monte Carlo one-step transitions of `step`, with
   power checks (weights blind to the offsets, to the acceleration zone, or
   to `u`);
4. Geweke's joint test of PGAS with the Gibbs step for `u` and Student-t
   pings (small: N 4, 600 chains);
5. the joint M-step of the step law: a stationary point (zero gradient, no
   better neighbour) of its objective with acceleration, time-of-day offsets
   and regimes sharing steps; and the complete-data M-step on true paths
   recovers the parts.
"""

import math
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from aaata_gtfs.model.particle.data import ParticleTrip, make_trip_batch  # noqa: E402
from aaata_gtfs.model.particle.forecast import propagate  # noqa: E402
from aaata_gtfs.model.particle.model import MODEL_META, ParticleModel, RefAux, State  # noqa: E402
from aaata_gtfs.model.particle.params import N_TOD, ParticleParams, tod_bin  # noqa: E402
from aaata_gtfs.model.particle.saem import ParticleFamily  # noqa: E402
from aaata_gtfs.model.particle.simulate import (  # noqa: E402
    AT, DONE, DWELL, DWELL_HOLD, HOLD, LIGHT, MOVE, NONE, QUEUE, START, episode_departures, sample_initial,
    simulate_path,
)
from aaata_gtfs.model.particle.smc import make_filter_batch, pytree, run_filter, to_host, tree_map  # noqa: E402
from aaata_gtfs.model.particle.stats import (  # noqa: E402
    Prior, SuffStats, m_step, path_statistics, step_law_mstep, step_law_objective,
)
from aaata_gtfs.model.particle.tables import ModelTables  # noqa: E402
from tests.test_particle import TINY_EDGES, broken, key, tiny_params, tiny_playout, two_sample_ok, within  # noqa: E402

#: A trip time code 20 s before the 7:00 weekday bin edge: steps from 20 on are in the next bin.
EDGE_CODE = 7 * 3600 - 20
#: Strong acceleration factors (K = 4) and clearly different offsets either side of the edge.
ACCEL = np.log([0.15, 0.35, 0.6, 0.85])
TOD = np.where(np.arange(N_TOD) == 1, 0.35, -0.3)
NU = 4.0
TRIP_TAU = 0.3


def combined_params(trip: bool = True) -> ParticleParams:
    """`tiny_params` with acceleration, time-of-day offsets, Student-t errors and (if `trip`) the trip factor."""
    return replace(tiny_params(), accel_log_factor=ACCEL.copy(), tod_offset=TOD.copy(), obs_nu=NU,
                   speed_trip_tau=TRIP_TAU if trip else 0.0)


def clanes(n: int, x: float, k: int, mode: int, kind: int, entry: int, u: np.ndarray | float,
           model: ParticleModel) -> State:
    """`n` lanes of one trip (`[1, n]`) in one state, with trip factors `u` (if the model has them)."""
    s = State(jnp.full((1, n), x, dtype=jnp.float64), *(jnp.full((1, n), v, dtype=jnp.int32)
                                                        for v in (k, mode, kind, entry)))
    if model.speed_trip:
        s = replace(s, u=jnp.asarray(np.broadcast_to(np.asarray(u, dtype=float), (n,))[None]))
    return s


def trip_data(model: ParticleModel, sched: np.ndarray, code: int) -> Any:
    return model.sched_elements(jnp.asarray(sched[None]), jnp.asarray([code]))


# ------------------------------------------------------------------ 1. simulator


def test_simulator_matches_spec_combined() -> None:
    layout, p = tiny_playout(), combined_params()
    rng = np.random.default_rng(5)
    resid, cells = [], []
    for _ in range(2000):
        path = simulate_path(layout, p, np.array([10, 30, 75]), rng, linger=0, start_tod=EDGE_CODE)
        assert path.step_accel is not None and path.step_tods is not None
        acc = np.where(path.step_accel >= 0, p.accel_log_factor[np.maximum(path.step_accel, 0)], 0.0)
        mean = p.seg_mu[path.step_segments] + acc + TOD[path.step_tods] + path.speed_u
        resid.append((path.log_steps - mean) / p.seg_sigma[path.step_segments])
        cells.append(np.stack([path.step_accel, path.step_tods]))
        # Each drawn step's bin is its clock time's (the step's end), and its shift is the trip's u.
        assert np.allclose(path.step_shift, path.speed_u)
    r, c = np.concatenate(resid), np.concatenate(cells, 1)
    assert abs(r.mean()) < 0.01 and abs(r.std() - 1) < 0.01
    for a in range(-1, len(ACCEL)):
        for h in (0, 1):
            v = r[(c[0] == a) & (c[1] == h)]
            if len(v) > 200:
                assert within(v.mean(), 0.0, 1 / math.sqrt(len(v))) and abs(v.std() - 1) < 0.1, (a, h)
    assert set(np.unique(c[1])) == {0, 1}
    assert int(tod_bin(EDGE_CODE, 19)) == 0 and int(tod_bin(EDGE_CODE, 20)) == 1


# ------------------------------------------------------------------ 2. the step against the simulator


def step_failures(model: ParticleModel, p: ParticleParams, start_x: float | None = None) -> list[str]:
    """The filters' step from prior trip factors against the simulator (with all of `p`'s parts), after 8–70
    steps: positions overall and of red waits, modes, kinds and the acceleration zone. Returns what differs."""
    layout = tiny_playout()
    sched = np.array([10, 30, 75])
    checks = (8, 25, 45, 70)
    n_sim, n = 3000, 4000
    rng = np.random.default_rng(2)
    start = None if start_x is None else (start_x, None)
    sims = [simulate_path(layout, p, sched, rng, max_steps=70, linger=10**6, start=start, start_tod=EDGE_CODE)
            for _ in range(n_sim)]
    u0 = p.speed_trip_tau * rng.standard_normal(n)
    s0 = (clanes(n, 0.0, 1, AT, START, 0, u0, model) if start_x is None else
          clanes(n, start_x, layout.element_segment_of(start_x), MOVE, NONE, -1, u0, model))
    states, cut = propagate(model, s0, jnp.zeros(1, jnp.int32), trip_data(model, sched, EDGE_CODE), key(1), 70)
    assert int(cut) == 0
    fails = []

    def close(a: float, b: float) -> bool:
        return within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * (1 / n + 1 / n_sim)))

    for t in checks:
        x, mode, kind, entry = (np.asarray(getattr(states, f)[t - 1, 0]) for f in ("x", "mode", "kind", "entry"))
        sx = np.array([q.x[t] for q in sims])
        smode = np.array([q.mode[t] for q in sims])
        skind = np.array([q.kind[t] for q in sims])
        sentry = np.array([q.entry[t] for q in sims])
        if not two_sample_ok(x, sx, TINY_EDGES):
            fails.append(f"x at {t}")
        red, sred = (mode == AT) & (kind == LIGHT), (smode == AT) & (skind == LIGHT)
        if sred.sum() > 50 and not two_sample_ok(x[red], sx[sred], TINY_EDGES):
            fails.append(f"red waits at {t}")
        for c in (AT, QUEUE, DONE):
            if not close((mode == c).mean(), (smode == c).mean()):
                fails.append(f"mode {c} at {t}")
        for c in (LIGHT, DWELL, DWELL_HOLD, HOLD):
            if not close(((mode == AT) & (kind == c)).mean(), ((smode == AT) & (skind == c)).mean()):
                fails.append(f"kind {c} at {t}")
        for a in range(len(ACCEL)):  # the acceleration zone: moving, the next step's index a
            got = ((mode == MOVE) & (entry >= 0) & (t + 1 - entry == a)).mean()
            exp = ((smode == MOVE) & (sentry >= 0) & (t + 1 - sentry == a)).mean()
            if not close(got, exp):
                fails.append(f"zone {a} at {t}")
    return fails


def test_step_matches_simulator_combined() -> None:
    layout, p = tiny_playout(), combined_params()
    model = ParticleModel.build(layout, p)
    assert model.n_acc and model.use_tod and model.student and model.speed_trip
    assert step_failures(model, p) == []
    assert step_failures(model, p, start_x=330.0) == []
    # Power: the step without the time-of-day offsets, or without the trip factor (a larger one here, so the
    # test can see it), can't pass for the simulator.
    assert step_failures(ParticleModel.build(layout, replace(p, tod_offset=np.zeros(N_TOD))), p) != []
    wide = replace(p, speed_trip_tau=0.7)
    assert step_failures(ParticleModel.build(layout, replace(wide, speed_trip_tau=0.0)), wide) != []


# ------------------------------------------------------------------ 3. ancestor weights


@pytree(*MODEL_META)
@dataclass(frozen=True)
class TodBlindAncestors(ParticleModel):
    """Deliberately broken (power): ancestor weights without the time-of-day offsets."""

    def log_ancestor(self, s: State, ref_next: State, t: Any, trip: Any, aux_next: Any) -> Any:
        return ParticleModel.log_ancestor(replace(self, use_tod=False), s, ref_next, t, trip, aux_next)


@pytree(*MODEL_META)
@dataclass(frozen=True)
class AccelBlindAncestors(ParticleModel):
    """Deliberately broken (power): ancestor weights as if there were no acceleration zone."""

    def log_ancestor(self, s: State, ref_next: State, t: Any, trip: Any, aux_next: Any) -> Any:
        return ParticleModel.log_ancestor(replace(self, n_acc=0), s, ref_next, t, trip, aux_next)


@pytree(*MODEL_META)
@dataclass(frozen=True)
class TripBlindAncestors(ParticleModel):
    """Deliberately broken (power): ancestor weights that ignore the trip factor in the step's law."""

    def _ancestor_shift(self, s: State, ref: State) -> Any:
        return self._z(ref)


T_ANC = 20  # the reference's step T_ANC + 1 = 21 is in the next time-of-day bin
U_ANC = 0.2
ANC_PARTICLES = [  # (x, k, mode, kind, entry, u); a = the next step's index after a standstill (K = 4)
    (240.0, 1, MOVE, NONE, -1, U_ANC),  # 0 before the stop, cruising
    (243.0, 1, MOVE, NONE, T_ANC - 1, U_ANC),  # 1 before the stop, a = 2
    (250.0, 2, AT, DWELL, T_ANC - 6, U_ANC),  # 2 dwelling at the stop: departs with its hazard, then a = 0
    (251.0, 2, QUEUE, NONE, -1, U_ANC),  # 3 queued: resumes, then a = 0
    (255.0, 2, MOVE, NONE, T_ANC - 1, U_ANC),  # 4 a = 2
    (262.0, 2, MOVE, NONE, T_ANC - 2, U_ANC),  # 5 a = 3, the zone's last step
    (259.0, 2, MOVE, NONE, -1, U_ANC),  # 6 cruising
    (230.0, 1, MOVE, NONE, -1, U_ANC),  # 7 further back, cruising
    (255.0, 2, MOVE, NONE, -1, -0.2),  # 8 another trip factor: incompatible
]
ANC_REFS = [  # the reference at T_ANC + 1 (its u is U_ANC), with the half-width of its position bin
    ((253.0, 2, MOVE, NONE, T_ANC + 1), 2.0),  # just started moving (from a dwell or the queue)
    ((270.0, 2, MOVE, NONE, T_ANC - 1), 6.0),  # in the zone
    ((285.0, 2, MOVE, NONE, -1), 8.0),  # cruising, or just left the zone
    ((250.0, 2, AT, DWELL, T_ANC + 1), 0.0),  # dwells at the stop
    ((300.0, 3, AT, LIGHT, T_ANC + 1), 6.0),  # stopped for the red short of the light
]


def ancestor_failures(model: ParticleModel) -> list[str]:
    """`log_ancestor` ratios between particles against Monte Carlo one-step transitions of `step` (as
    `test_particle_stops.ancestor_failures`, with trip factors and a time code). Returns the failed checks."""
    t = T_ANC
    trip = trip_data(model, np.array([10, 30, 75]), EDGE_CODE)
    n = 400_000
    nxt = []
    for i, (x, k, mode, kind, entry, u) in enumerate(ANC_PARTICLES):
        s, _ = propagate(model, clanes(n, x, k, mode, kind, entry, u, model), jnp.full(1, t, jnp.int32), trip,
                         key(13 + i), 1)
        nxt.append({f: np.asarray(getattr(s, f)[0, 0]) for f in ("x", "k", "mode", "kind", "entry")}
                   | {"u": np.asarray(s.u[0, 0]) if s.u is not None else np.zeros(n)})
    m = len(ANC_PARTICLES)
    cols = list(zip(*ANC_PARTICLES))
    log_ancestor = jax.jit(lambda mdl, *a: mdl.log_ancestor(*a))
    fails = []
    for (rx, rk, rmode, rkind, rentry), half in ANC_REFS:
        counts = []
        for c in nxt:
            hit = ((c["k"] == rk) & (c["mode"] == rmode) & (c["kind"] == rkind) & (c["entry"] == rentry)
                   & (np.abs(c["x"] - rx) <= half) & (c["u"] == (U_ANC if model.speed_trip else 0.0)))
            counts.append(int(hit.sum()))
        grid = np.linspace(rx - half, rx + half, 21) if half else np.array([rx])
        g = len(grid)
        ref = State(jnp.asarray(grid), *(jnp.full(g, v, jnp.int32) for v in (rk, rmode, rkind, rentry)),
                    u=jnp.full(g, U_ANC) if model.speed_trip else None)
        ps = State(*(jnp.broadcast_to(jnp.asarray(cols[i], dtype=jnp.float64 if i == 0 else jnp.int32), (g, m))
                     for i in range(5)),
                   u=jnp.broadcast_to(jnp.asarray(cols[5]), (g, m)) if model.speed_trip else None)
        dep = jnp.full(g, t + 10 if (rmode == AT and rentry < t + 1) else -1, jnp.int32)
        la_grid = np.asarray(log_ancestor(model, ps, ref, jnp.int32(t), jnp.broadcast_to(trip, (g, trip.shape[1])),
                                          RefAux(dep, jnp.zeros(g, bool))))
        la = np.logaddexp.reduce(la_grid, 0) - math.log(g)
        ok = [i for i, c in enumerate(counts) if c >= 400]
        if len(ok) < 2:
            fails.append(f"ref {rx}/{rentry}: too few particles reach it ({counts})")
            continue
        for i, c in enumerate(counts):
            if c == 0 and np.isfinite(la[i]) and la[i] - la[ok[0]] >= math.log(30 / counts[ok[0]]):
                fails.append(f"ref {rx}/{rentry}: particle {i} unseen but weighted")
            if not np.isfinite(la[i]) and c:
                fails.append(f"ref {rx}/{rentry}: particle {i} seen but weight 0")
        base = ok[0]
        for i in ok[1:]:
            mc = math.log(counts[i] / counts[base])
            se = math.sqrt(1 / counts[i] + 1 / counts[base])
            if abs((la[i] - la[base]) - mc) >= 4.5 * se + 0.01:
                fails.append(f"ref {rx}/{rentry}: particle {i} vs {base}: {la[i] - la[base]:.3f} vs {mc:.3f}")
    return fails


def test_ancestor_weights_match_step_combined() -> None:
    layout = tiny_playout()
    p = replace(combined_params(), seg_mu=np.log([20.0, 30.0, 30.0, 18.0, 22.0]),
                seg_sigma=np.array([0.3, 0.5, 0.5, 0.25, 0.35]), seg_queue=np.full(5, 0.1),
                p_stop=np.array([0.5, 0.4, 0.4]))
    model = ParticleModel.build(layout, p)
    assert ancestor_failures(model) == []
    for cls in (TodBlindAncestors, AccelBlindAncestors, TripBlindAncestors):
        assert ancestor_failures(broken(model, cls)) != [], cls.__name__


# ------------------------------------------------------------------ 4. PGAS (Geweke)


GEWEKE_SCHED = np.array([12, 35, 80])
SUMMARY_TABLES = ModelTables.build(tiny_playout(), combined_params())
GEWEKE_STEPS = np.arange(0, 151, 25)


def t_pings(x: np.ndarray, p: ParticleParams, length_ft: float, rng: np.random.Generator) -> np.ndarray:
    """Pings with Student-t errors (ν `p.obs_nu`, scale σ) and uniform outliers, as `simulate.observe`."""
    outlier = rng.random(len(x)) < p.outlier
    err = rng.standard_normal(len(x)) / np.sqrt(rng.gamma(p.obs_nu / 2, 2 / p.obs_nu, len(x)))
    return np.where(outlier, rng.uniform(0, length_ft, len(x)), x + p.sigma_ft * err)


def combined_summary(path: dict[str, np.ndarray], b: int) -> np.ndarray:
    """Summaries that see every part: the acceleration zone and the distance in the first 3 s after each
    standstill, distance covered before and after the time-of-day edge, `u` and `u` times the distance
    at 75 s (a fast trip gets further), and the plain dynamics."""
    x, k, mode, kind, entry = (path[f][:, b] for f in ("x", "k", "mode", "kind", "entry"))
    u = float(path["u"][0, b])
    t = np.arange(len(x))
    zone = (mode == MOVE) & (entry >= 0)
    first = np.flatnonzero(zone & (entry == t))
    after = [float(x[min(s + 2, len(x) - 1)] - x[s - 1]) for s in first if s >= 1]
    dep = episode_departures(mode, k, entry)
    starts = (mode == AT) & (entry == t)
    waits = [dep[s] - s for s in np.flatnonzero(starts)]
    # u against the path's own speed: the mean residual log step (log D - seg_mu - tod) of whole cruising steps.
    tb = SUMMARY_TABLES
    whole = (mode[:-1] == MOVE) & (mode[1:] == MOVE) & (x[1:] > x[:-1]) & (entry[:-1] < 0) & (entry[1:] < 0)
    seg = tb.law(x[:-1], k[:-1].astype(np.int64))
    resid = (np.log(np.maximum(x[1:] - x[:-1], 1e-300)) - tb.params.seg_mu[seg]
             - TOD[tod_bin(EDGE_CODE, np.arange(1, len(x)))])
    r_mean = float(resid[whole].mean()) if whole.any() else 0.0
    return np.array([
        float(zone.sum()), float(np.mean(after)) if after else 0.0, float(x[20] - x[0]), float(x[60] - x[20]),
        u, u * float(x[75]), u * r_mean, float(np.diff(x).max()), float((mode == QUEUE).sum()),
        float(((mode == AT) & (kind == LIGHT)).sum()), float(np.sum(waits)) if waits else 0.0, float(x[-1]),
    ])


class PriorTripFamily(ParticleFamily):
    """Deliberately broken (power): `u` redrawn from its prior, ignoring the path."""

    def gibbs(self, params: ParticleParams, model: ParticleModel, path: State, batch: Any,
              rng: np.random.Generator) -> State:
        from aaata_gtfs.model.particle.stats import with_trip_speed

        return with_trip_speed(path, params.speed_trip_tau * rng.standard_normal(batch.size))


def geweke_failures(model_cls: type | None = None, family_cls: type = ParticleFamily) -> list[int]:
    """Geweke's joint test: from prior draws of (path, u), alternately redraw the pings given the path and one
    sweep (PGAS with N 4, then the Gibbs step for u); the summaries must stay at their prior distribution."""
    layout, p = tiny_playout(), combined_params()
    rng = np.random.default_rng(31)
    n_steps = int(GEWEKE_STEPS[-1])

    def prior_path() -> dict[str, np.ndarray]:
        q = simulate_path(layout, p, GEWEKE_SCHED, rng, max_steps=n_steps, linger=10**6,
                          start=sample_initial(layout, GEWEKE_SCHED, rng), start_tod=EDGE_CODE)
        return {"x": q.x, "k": q.k, "mode": q.mode, "kind": q.kind, "entry": q.entry,
                "u": np.full(len(q.x), q.speed_u)}

    def stack(paths: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        return {f: np.stack([q[f] for q in paths], -1) for f in paths[0]}

    ref = stack([prior_path() for _ in range(3000)])
    reference = np.array([combined_summary(ref, b) for b in range(3000)])
    start = stack([prior_path() for _ in range(600)])
    chains = start["x"].shape[-1]
    model = ParticleModel.build(layout, p)
    if model_cls is not None:
        model = broken(model, model_cls)
    family = family_cls(layout, obs_nu=NU)
    path = State(*(jnp.asarray(start[f], dtype=jnp.float64 if f == "x" else jnp.int32)
                   for f in ("x", "k", "mode", "kind", "entry")), u=jnp.asarray(start["u"]))
    for sweep in range(12):
        x = np.asarray(path.x)
        ys = [t_pings(x[GEWEKE_STEPS, b], p, layout.length_ft, rng) for b in range(chains)]
        batch = make_trip_batch([GEWEKE_STEPS] * chains, ys, [GEWEKE_SCHED] * chains, tod=[EDGE_CODE] * chains)
        new = run_filter(model, make_filter_batch(batch), 4, key(40 + sweep), reference=path, keep_path=True).path
        path = tree_map(jnp.asarray, family.gibbs(p, model, to_host(new), batch, rng))
    got_path = {f.name: np.asarray(getattr(path, f.name)) for f in fields(State) if getattr(path, f.name) is not None}
    got = np.array([combined_summary(got_path, b) for b in range(chains)])
    fails = []
    for q in range(reference.shape[1]):
        se = math.sqrt(reference[:, q].var() / len(reference) + got[:, q].var() / chains)
        if not within(got[:, q].mean(), reference[:, q].mean(), se):
            fails.append(q)
    return fails


def test_pgas_geweke_combined() -> None:
    assert geweke_failures() == []
    # Power: u drawn from its prior (ignoring the path) is caught. (The ancestor weights' power checks are in
    # `test_ancestor_weights_match_step_combined`: at this cadence Geweke's test doesn't see them.)
    assert geweke_failures(family_cls=PriorTripFamily) != []


# ------------------------------------------------------------------ 5. M-step


def random_cells(rng: np.random.Generator, s: int, k: int, h: int, c: int, truth: dict[str, Any]
                 ) -> SuffStats:
    """Statistics of normal log steps in random cells [S, 1 + K, H, C] with the given true parts."""
    n = rng.integers(0, 120, (s, 1 + k, h, c)).astype(float)
    n[:, 0] += 200  # every segment has plain steps
    sm, ss = np.zeros(n.shape), np.zeros(s)
    acc = np.concatenate([[0.0], truth["acc"]])
    for i in range(s):
        for a in range(1 + k):
            for j in range(h):
                for r in range(c):
                    v = rng.normal(truth["mu"][i] + acc[a] + truth["tod"][j] + r * truth["shift"], truth["sig"][i],
                                   int(n[i, a, j, r]))
                    sm[i, a, j, r], ss[i] = v.sum(), ss[i] + (v**2).sum()
    zero = {f.name: np.zeros(()) for f in fields(SuffStats)}
    return SuffStats(**{**zero, "seg_n": n.sum((1, 2, 3)), "seg_sum": sm.sum((1, 2, 3)), "seg_sumsq": ss,
                        "step_cell_n": n, "step_cell_sum": sm})


@pytest.mark.parametrize("use_tod, regimes", [(True, False), (True, True), (False, True)])
def test_step_law_mstep_is_a_stationary_point(use_tod: bool, regimes: bool) -> None:
    """With acceleration (K 3), time-of-day offsets and / or regimes sharing steps, `step_law_mstep` lands on
    a stationary point of its objective: the numerical gradient in every parameter is ~0 and no small move
    improves it; and it recovers the parts."""
    rng = np.random.default_rng(11)
    s, k, h, c = 5, 3, 4 if use_tod else 1, 2 if regimes else 1
    truth = {"mu": rng.normal(3.3, 0.3, s), "sig": rng.uniform(0.2, 0.5, s), "acc": np.log([0.2, 0.5, 0.8]),
             "tod": np.array([0.0, 0.2, -0.15, 0.1])[:h] if use_tod else np.zeros(1),
             "shift": -0.5 if regimes else 0.0}
    st = random_cells(rng, s, k, h, c, truth)
    prior = Prior()
    mu, sig, acc, tod, shift = step_law_mstep(st, prior, use_tod, regimes)
    tod_v = tod if tod is not None else np.zeros(0)
    assert np.allclose(acc, truth["acc"], atol=0.06)
    if use_tod:
        assert np.allclose(tod_v - tod_v[0], truth["tod"] - truth["tod"][0], atol=0.06)
    if regimes:
        assert abs(shift - truth["shift"]) < 0.06

    def f(theta: np.ndarray) -> float:
        i = 0
        m, ls = theta[i:i + s], theta[i + s:i + 2 * s]
        i += 2 * s
        a = theta[i:i + k]
        i += k
        d = theta[i:i + (h if use_tod else 0)]
        i += h if use_tod else 0
        sh = float(theta[i]) if regimes else 0.0
        return step_law_objective(st, prior, m, ls, a, d, sh, use_tod, regimes)

    theta = np.concatenate([mu, np.log(sig), acc, tod_v, [shift] if regimes else []])
    base = f(theta)
    for i in range(len(theta)):
        e = np.zeros(len(theta))
        e[i] = 1e-5
        grad = (f(theta + e) - f(theta - e)) / 2e-5
        assert abs(grad) < 1e-3 * max(1.0, abs(base) / 1e4), (i, grad)
        for eps in (1e-3, -1e-3):
            th = theta.copy()
            th[i] += eps
            assert f(th) <= base + 1e-9, (i, eps)


def test_m_step_on_true_paths_combined() -> None:
    """The complete-data M-step from the statistics of many true paths (with their true u) recovers the
    acceleration factors, the time-of-day offsets either side of the edge (relative to each other), the
    segments' laws and the trip factor's sd."""
    layout, p = tiny_playout(), combined_params()
    rng = np.random.default_rng(6)
    n, n_steps = 1500, 90
    cols, us, ys = [], [], []
    for _ in range(n):
        sched = np.array([10, 30, 75])
        q = simulate_path(layout, p, sched, rng, max_steps=n_steps, linger=10**6, start_tod=EDGE_CODE)
        cols.append(np.stack([q.x, q.k, q.mode, q.kind, q.entry]))
        us.append(q.speed_u)
        ys.append(q.x + p.sigma_ft * rng.standard_normal(len(q.x)))
    a = np.stack(cols, -1)
    u = np.broadcast_to(np.array(us)[None], a[0].shape).copy()
    state = State(a[0], *(a[i].astype(np.int64) for i in range(1, 5)), u=u)  # pyrefly: ignore[bad-argument-type]
    batch = make_trip_batch([np.arange(n_steps + 1)] * n, ys, [np.array([10, 30, 75])] * n, tod=[EDGE_CODE] * n)
    dep = np.stack([episode_departures(a[2, :, b], a[1, :, b], a[4, :, b]) for b in range(n)], -1)
    cens = (a[2] == AT) & (dep >= batch.last[None])
    st = path_statistics(ModelTables.build(layout, p), state, batch, dep, cens, np.random.default_rng(7))
    assert st.step_cell_n.shape == (layout.n_segments, 1 + len(ACCEL), N_TOD, 1)
    fit = m_step(st, obs_nu=NU)
    assert np.abs(fit.accel_log_factor - p.accel_log_factor).max() < 0.08, fit.accel_log_factor
    assert fit.tod_offset is not None
    assert abs((fit.tod_offset[1] - fit.tod_offset[0]) - (TOD[1] - TOD[0])) < 0.05
    assert np.abs((fit.seg_mu + fit.tod_offset[0])[1:4] - (p.seg_mu + TOD[0])[1:4]).max() < 0.06
    assert np.abs(fit.seg_sigma[1:4] - p.seg_sigma[1:4]).max() < 0.05
    assert abs(fit.speed_trip_tau - TRIP_TAU) < 0.03 and fit.obs_nu == NU


# ------------------------------------------------------------------ 6. folding close lights (segment 44)


def test_merge_close_lights() -> None:
    """A light within the distance after another light (nothing between) is folded into it; runs of lights
    merge into their first while within the distance of it; stops break a run; None keeps everything."""
    from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout, merge_close_lights, with_merged_lights

    els = [ParticleElement("stop", 0.0, "s0", 1), ParticleElement("light", 100.0, "a"),
           ParticleElement("light", 400.0, "b"), ParticleElement("light", 550.0, "c"),
           ParticleElement("stop", 600.0, "s1", 2), ParticleElement("light", 700.0, "d"),
           ParticleElement("light", 1300.0, "e")]
    assert merge_close_lights(els, None) == list(range(7))
    assert merge_close_lights(els, 450.0) == [0, 1, 3, 4, 5, 6]  # b folds into a; c is 450 ft from a: kept
    assert merge_close_lights(els, 500.0) == [0, 1, 4, 5, 6]  # b and c fold into a; d after a stop is kept
    assert merge_close_lights(els, 600.0) == [0, 1, 4, 5, 6] and merge_close_lights(els, 601.0) == [0, 1, 4, 5]
    layout = ParticleLayout("t", 1500.0, tuple(els), (650.0,))
    merged = with_merged_lights(layout, 500.0)
    assert [e.ref for e in merged.lights] == ["a", "d", "e"] and merged.boundaries == (650.0,)
    assert merged.n_segments == layout.n_segments - 2 and with_merged_lights(layout, None) is layout
