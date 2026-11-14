"""The particle model's persistent speed parts (E027): a per-trip log speed
factor `u` and an AR(1) log speed deviation `z` (`ParticleParams.speed_trip`
/ `speed_ar`), against independent references, as `test_particle.py` checks
the plain model:

1. the simulator against the spec;
2. the filters' step against the simulator in distribution (power: the
   plain model's step against the variant's simulator fails);
3. `log_ancestor` against Monte Carlo one-step transitions of `step`
   (power: dropping the AR(1) transition density, moving with the
   particle's old `z` instead of the reference's new one, and equal
   weights all fail);
4. Geweke's joint test of PGAS with the Gibbs steps for `u` and `z`'s path
   (FFBS) (power: the AR(1) density dropped from the ancestor weights, `u`
   drawn from its prior instead of its conditional, and `z` redrawn with the
   wrong sd, fail);
5. the AR(1) M-step against a direct maximisation, and SAEM recovery of
   `tau` and `rho` on simulated trips.

Run with `JAX_PLATFORMS=cpu`.
"""

import math
from dataclasses import dataclass, fields, replace
from typing import Any, Literal

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from aaata_gtfs.model.chain import ping_steps  # noqa: E402
from aaata_gtfs.model.particle.data import ParticleTrip, batch_of  # noqa: E402
from aaata_gtfs.model.particle.forecast import propagate  # noqa: E402
from aaata_gtfs.model.particle.layout import ParticleElement, ParticleLayout  # noqa: E402
from aaata_gtfs.model.particle.model import MODEL_META, ParticleModel, RefAux, State  # noqa: E402
from aaata_gtfs.model.particle.params import ParticleParams, uninformed_params  # noqa: E402
from aaata_gtfs.model.particle.saem import ParticleFamily, SaemConfig, saem  # noqa: E402
from aaata_gtfs.model.particle.simulate import (  # noqa: E402
    AT, DONE, DWELL, LIGHT, MOVE, NONE, QUEUE, START, nominal_departures, observe, sample_initial, schedules,
    simulate_path,
)
from aaata_gtfs.model.particle.smc import make_filter_batch, pytree, run_filter, to_host, tree_map  # noqa: E402
from aaata_gtfs.model.particle.stats import SuffStats, ar1_mle, m_step  # noqa: E402
from aaata_gtfs.model.particle.tables import ModelTables  # noqa: E402
from tests.test_particle import (  # noqa: E402
    GEWEKE_SCHED, GEWEKE_STEPS, TINY_EDGES, broken, geweke_summary, key, observe_x, tiny_params, tiny_playout,
    two_sample_ok, within,
)

VARIANTS: dict[str, dict[str, float]] = {
    "trip": dict(speed_trip_tau=0.3),
    "ar": dict(speed_ar_rho=0.9, speed_ar_tau=0.3),
    "both": dict(speed_trip_tau=0.25, speed_ar_rho=0.9, speed_ar_tau=0.25),
}


def speed_params(variant: str) -> ParticleParams:
    v = VARIANTS[variant]
    return replace(tiny_params(), speed_trip_tau=v.get("speed_trip_tau", 0.0), speed_ar_rho=v.get("speed_ar_rho", 0.0),
                   speed_ar_tau=v.get("speed_ar_tau", 0.0))


def zpath(q: Any) -> np.ndarray:
    """A simulated path's z (it has one)."""
    assert q.speed_z is not None
    return q.speed_z


def speed_lanes(n: int, x: float, k: int, mode: int, kind: int, entry: int, u: np.ndarray | float,
                z: np.ndarray | float, model: ParticleModel) -> State:
    """`n` lanes of one trip (`[1, n]`) in one position state, with speed states `u`, `z`."""
    def f(v: Any) -> Any:
        return jnp.asarray(np.broadcast_to(np.asarray(v, dtype=float), (n,))[None])

    s = State(jnp.full((1, n), x, dtype=jnp.float64), *(jnp.full((1, n), v, dtype=jnp.int32)
                                                        for v in (k, mode, kind, entry)))
    return replace(s, u=f(u) if model.speed_trip else None, z=f(z) if model.speed_ar else None)


# ------------------------------------------------------------------ 1. simulator


def test_simulator_matches_spec() -> None:
    """u ~ N(0, τ_u²) once per trip; z stationary AR(1) every second; log D
    around seg_mu + u + z_t with the segment's sd."""
    layout, p = tiny_playout(), speed_params("both")
    rng = np.random.default_rng(1)
    paths = [simulate_path(layout, p, np.array([10, 30, 75]), rng, linger=200) for _ in range(2000)]
    u = np.array([q.speed_u for q in paths])
    assert within(u.mean(), 0.0, 0.25 / math.sqrt(len(u))) and abs(u.std() / 0.25 - 1) < 0.08
    z = np.concatenate([zpath(q) for q in paths])
    z0 = np.array([zpath(q)[0] for q in paths])
    assert abs(z0.std() / 0.25 - 1) < 0.08 and abs(z.std() / 0.25 - 1) < 0.05
    lag = np.concatenate([zpath(q)[:-1] * zpath(q)[1:] for q in paths]).mean() / np.concatenate(
        [zpath(q)[:-1] ** 2 for q in paths]).mean()
    assert abs(lag - 0.9) < 0.01
    innov = np.concatenate([zpath(q)[1:] - 0.9 * zpath(q)[:-1] for q in paths])
    assert abs(innov.std() / (0.25 * math.sqrt(1 - 0.81)) - 1) < 0.02
    resid = np.concatenate([(q.log_steps - p.seg_mu[q.step_segments] - q.step_shift) / p.seg_sigma[q.step_segments]
                            for q in paths])
    assert abs(resid.mean()) < 0.01 and abs(resid.std() - 1) < 0.01
    for q in paths[:50]:  # each step's shift is the trip's u plus that second's z
        assert np.isin(np.round(q.step_shift - q.speed_u, 12), np.round(zpath(q)[1:], 12)).all()
    # The plain model draws exactly as before the speed parts existed (same stream, no speed state).
    plain = simulate_path(layout, tiny_params(), np.array([10, 30, 75]), np.random.default_rng(5))
    assert plain.speed_z is None and plain.speed_u == 0.0 and (plain.step_shift == 0).all()


# ------------------------------------------------------------------ 2. the step against the simulator


def step_failures(variant: str, model: ParticleModel, start_x: float | None = None) -> list[str]:
    """The filters' step from prior speed states against the simulator: the
    positions (overall and of red waits), modes and kinds, and the speed
    state, after 8–70 steps. Returns what differs."""
    layout, p = tiny_playout(), speed_params(variant)
    sched = np.array([10, 30, 75])
    checks = (8, 25, 45, 70)
    n_sim, n = 3000, 4000
    rng = np.random.default_rng(2)
    start = None if start_x is None else (start_x, None)
    sims = [simulate_path(layout, p, sched, rng, max_steps=70, linger=10**6, start=start) for _ in range(n_sim)]
    u0 = p.speed_trip_tau * rng.standard_normal(n)
    z0 = p.speed_ar_tau * rng.standard_normal(n)
    s0 = (speed_lanes(n, 0.0, 1, AT, START, 0, u0, z0, model) if start_x is None else
          speed_lanes(n, start_x, layout.element_segment_of(start_x), MOVE, NONE, -1, u0, z0, model))
    states, cut = propagate(model, s0, jnp.zeros(1, jnp.int32), model.sched_elements(jnp.asarray(sched[None])),
                            key(1), 70)
    assert int(cut) == 0
    fails = []
    for t in checks:
        x, mode, kind = (np.asarray(getattr(states, f)[t - 1, 0]) for f in ("x", "mode", "kind"))
        sx = np.array([q.x[t] for q in sims])
        smode = np.array([q.mode[t] for q in sims])
        skind = np.array([q.kind[t] for q in sims])
        if not two_sample_ok(x, sx, TINY_EDGES):
            fails.append(f"x at {t}")
        red, sred = (mode == AT) & (kind == LIGHT), (smode == AT) & (skind == LIGHT)
        if sred.sum() > 50 and not two_sample_ok(x[red], sx[sred], TINY_EDGES):
            fails.append(f"red waits at {t}")
        for c in (AT, QUEUE, DONE):
            a, b = (mode == c).mean(), (smode == c).mean()
            if not within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * (1 / n + 1 / n_sim))):
                fails.append(f"mode {c} at {t}")
        a, b = ((mode == AT) & (kind == DWELL)).mean(), ((smode == AT) & (skind == DWELL)).mean()
        if not within(a, b, math.sqrt(max(b * (1 - b), 1e-4) * (1 / n + 1 / n_sim))):
            fails.append(f"dwells at {t}")
        if model.speed_ar and p.speed_ar:
            z, sz = np.asarray(states.z[t - 1, 0]), np.array([zpath(q)[t] for q in sims])
            if not two_sample_ok(z, sz, np.linspace(-1, 1, 11)):
                fails.append(f"z at {t}")
    return fails


@pytest.mark.parametrize("variant", ["trip", "ar", "both"])
def test_step_matches_simulator(variant: str) -> None:
    model = ParticleModel.build(tiny_playout(), speed_params(variant))
    assert step_failures(variant, model) == []
    if variant == "both":
        assert step_failures(variant, model, start_x=330.0) == []


def test_step_power() -> None:
    """The plain model's step can't pass for a variant's simulator (large τ, so the test can see it)."""
    big = dict(speed_trip_tau=0.6)
    VARIANTS["big"] = big
    try:
        assert step_failures("big", ParticleModel.build(tiny_playout(), tiny_params())) != []
    finally:
        del VARIANTS["big"]


# ------------------------------------------------------------------ 3. ancestor weights


@pytree(*MODEL_META)
@dataclass(frozen=True)
class NoArParticle(ParticleModel):
    """Deliberately broken (power check): no AR(1) transition density in the ancestor weights."""

    def _log_ar(self, z: Any, z_next: Any) -> Any:
        return jnp.zeros(jnp.broadcast_shapes(jnp.shape(z), jnp.shape(z_next)))


@pytree(*MODEL_META)
@dataclass(frozen=True)
class OldZParticle(ParticleModel):
    """Deliberately broken (power check): the reference's move weighed with the particle's old `z`."""

    def _ancestor_shift(self, s: State, ref: State) -> Any:
        return self._u(s) + self._z(s)


@pytree(*MODEL_META)
@dataclass(frozen=True)
class EqualWeightsSpeed(ParticleModel):
    def log_ancestor(self, s: State, ref_next: State, t: Any, trip: Any, aux_next: Any) -> Any:
        return jnp.zeros(s.x.shape)


def ancestor_failures(model: ParticleModel) -> list[str]:
    """`log_ancestor` ratios between particles that differ in position, mode
    and speed state, against Monte Carlo one-step transitions of `step`, for
    references moving (binned in `x` and `z`), stopping at an element and
    still waiting. The particles share the trip's `u` (as in the conditional
    filter) except one, whose weight must be 0 and which never reaches the
    reference. Returns the failed checks."""
    t = 50
    trip = model.sched_elements(jnp.asarray([[10, 30, 75]]))
    u = 0.15
    #            x      k  mode   kind   entry   u      z
    particles = [(250.0, 2, MOVE, -1, -1, u, 0.0),  # 0
                 (250.0, 2, MOVE, -1, -1, u, 0.12),  # 1 same place, faster
                 (250.0, 2, MOVE, -1, -1, u, -0.12),  # 2 slower
                 (270.0, 2, MOVE, -1, -1, u, 0.05),  # 3 part-way along the light's approach
                 (280.0, 2, QUEUE, -1, -1, u, 0.0),  # 4 queued
                 (250.0, 2, AT, DWELL, t - 6, u, 0.08),  # 5 dwelling (departs with its hazard)
                 (420.0, 3, AT, LIGHT, t - 3, u, -0.05),  # 6 waiting for the red at 420
                 (420.0, 3, AT, LIGHT, t - 3, u, 0.2),  # 7 ... with another z
                 (250.0, 2, MOVE, -1, -1, -0.1, 0.0)]  # 8 another u: incompatible
    refs = [((285.0, 2, MOVE, -1, -1), 2.0),  # moved along the approach
            ((300.0, 3, AT, LIGHT, t + 1), 6.0),  # stopped for the red at 300
            ((420.0, 3, AT, LIGHT, t - 3), 0.0)]  # still waiting at 420
    z_ref, z_half = 0.03, 0.04
    n = 1_200_000
    nxt = []
    for i, (x, k, mode, kind, entry, pu, pz) in enumerate(particles):
        s, _ = propagate(model, speed_lanes(n, x, k, mode, kind, entry, pu, pz, model), jnp.full(1, t, jnp.int32),
                         trip, key(13 + i), 1)
        nxt.append({f: np.asarray(getattr(s, f)[0, 0]) for f in ("x", "k", "mode", "kind", "entry")}
                   | {"u": np.asarray(s.u[0, 0]) if model.speed_trip else np.zeros(n),
                      "z": np.asarray(s.z[0, 0]) if model.speed_ar else np.zeros(n)})
    m = len(particles)
    cols = list(zip(*particles))
    ps = State(*(jnp.asarray([cols[i]], dtype=jnp.float64 if i == 0 else jnp.int32) for i in range(5)))
    ps = model._with_speed(ps, jnp.asarray([cols[5]]), jnp.asarray([cols[6]]))
    log_ancestor = jax.jit(lambda mdl, *a: mdl.log_ancestor(*a))
    fails = []
    for (rx, rk, rmode, rkind, rentry), half in refs:
        counts = []
        for c in nxt:
            hit = ((c["k"] == rk) & (c["mode"] == rmode) & (c["kind"] == rkind) & (c["entry"] == rentry)
                   & (np.abs(c["x"] - rx) <= half) & (c["u"] == (u if model.speed_trip else 0.0)))
            if model.speed_ar:
                hit &= np.abs(c["z"] - z_ref) <= z_half
            counts.append(int(hit.sum()))
        xs = np.linspace(rx - half, rx + half, 21) if half else np.array([rx])
        zs = np.linspace(z_ref - z_half, z_ref + z_half, 9) if model.speed_ar else np.array([z_ref])
        gx, gz = (a.ravel() for a in np.meshgrid(xs, zs))
        g = len(gx)
        ref = State(jnp.asarray(gx), *(jnp.full(g, v, jnp.int32) for v in (rk, rmode, rkind, rentry)))
        ref = model._with_speed(ref, jnp.full(g, u), jnp.asarray(gz))
        dep = jnp.full(g, t + 10 if rentry < t + 1 else -1, jnp.int32)
        la_grid = np.asarray(log_ancestor(model, model._with_speed(
            State(*(jnp.broadcast_to(f, (g, m)) for f in (ps.x, ps.k, ps.mode, ps.kind, ps.entry))),
            jnp.broadcast_to(jnp.asarray([cols[5]]), (g, m)), jnp.broadcast_to(jnp.asarray([cols[6]]), (g, m))),
            ref, jnp.int32(t), jnp.broadcast_to(trip, (g, trip.shape[1])), RefAux(dep, jnp.zeros(g, bool))))
        la = np.logaddexp.reduce(la_grid, 0) - math.log(g)
        ok = [i for i, c in enumerate(counts) if c >= 300]
        if len(ok) < 2:
            return [f"ref {rx}: too few particles reach it ({counts})"]
        for i, c in enumerate(counts):
            if c == 0 and np.isfinite(la[i]) and la[i] - la[ok[0]] >= math.log(30 / counts[ok[0]]):
                fails.append(f"ref {rx}: particle {i} unseen but weighted")
            if not np.isfinite(la[i]) and c:
                fails.append(f"ref {rx}: particle {i} seen but weight 0")
        base = ok[0]
        for i in ok[1:]:
            mc = math.log(counts[i] / counts[base])
            se = math.sqrt(1 / counts[i] + 1 / counts[base])
            if abs((la[i] - la[base]) - mc) >= 4.5 * se + 0.01:
                fails.append(f"ref {rx}: particle {i} vs {base}: {la[i] - la[base]:.3f} vs {mc:.3f}")
    return fails


def test_ancestor_weights_match_step() -> None:
    layout = tiny_playout()
    p = replace(speed_params("both"), seg_mu=np.log([20.0, 30.0, 30.0, 18.0, 22.0]),
                seg_sigma=np.array([0.3, 0.5, 0.5, 0.25, 0.35]))
    model = ParticleModel.build(layout, p)
    assert ancestor_failures(model) == []
    trip_only = ParticleModel.build(layout, replace(p, speed_ar_tau=0.0, speed_ar_rho=0.0))
    assert ancestor_failures(trip_only) == []
    # Power: each deliberately broken weight is caught.
    for cls in (NoArParticle, OldZParticle, EqualWeightsSpeed):
        assert ancestor_failures(broken(model, cls)) != [], cls.__name__


# ------------------------------------------------------------------ 4. PGAS with the Gibbs step for u


class PriorTripFamily(ParticleFamily):
    """Deliberately broken (power check): `u` redrawn from its prior, ignoring the path."""

    def gibbs(self, params: ParticleParams, model: ParticleModel, path: State, batch: Any,
              rng: np.random.Generator) -> State:
        from aaata_gtfs.model.particle.stats import with_trip_speed

        return with_trip_speed(path, params.speed_trip_tau * rng.standard_normal(batch.size))


class WideArFamily(ParticleFamily):
    """Deliberately broken (power check): `z`'s path redrawn (FFBS) with twice its sd."""

    def gibbs(self, params: ParticleParams, model: ParticleModel, path: State, batch: Any,
              rng: np.random.Generator) -> State:
        from aaata_gtfs.model.particle.stats import draw_ar_speed, with_ar_speed

        path = super().gibbs(params, model, path, batch, rng)
        wide = replace(params, speed_ar_tau=2 * params.speed_ar_tau)
        return with_ar_speed(path, draw_ar_speed(ModelTables.build(self.layout, wide), path, batch, rng))


def speed_summary(path: dict[str, np.ndarray], b: int) -> np.ndarray:
    """`geweke_summary` plus the speed state: `u`, `u` times when the bus
    reached the light (a slow trip gets there late), the mean `z`, `z`
    times the largest one-second advance, and the largest and summed squared
    AR(1) innovations (a wrong ancestor weight joins pieces of `z` that don't
    fit), and `u` times the mean residual log step (`u` must go with the
    path's own speed)."""
    x, k, mode, kind, entry = (path[f][:, b] for f in ("x", "k", "mode", "kind", "entry"))
    base = geweke_summary(x, k, mode, kind, entry)
    u = float(path["u"][0, b])
    z = path["z"][:, b]
    reached = np.flatnonzero(x >= 520.0)
    when = float(reached[0]) if len(reached) else float(GEWEKE_STEPS[-1] + 1)
    innov = z[1:] - VARIANTS["both"]["speed_ar_rho"] * z[:-1]  # how z's pieces join up (path dynamics)
    # u against the steps' own speed: the mean residual log D - seg_mu - z_t of the steps that ended moving.
    tb = SUMMARY_TABLES
    whole = (mode[:-1] == MOVE) & (mode[1:] == MOVE) & (x[1:] > x[:-1])
    seg = tb.law(x[:-1], k[:-1].astype(np.int64))
    resid = np.log(np.maximum(x[1:] - x[:-1], 1e-300)) - tb.params.seg_mu[seg] - z[1:]
    r_mean = float(resid[whole].mean()) if whole.any() else 0.0
    return np.concatenate([base, [u, u * when, float(z.mean()), float(z.mean() * np.diff(x).max()),
                                  float(np.abs(innov).max()), float((innov**2).sum()), u * r_mean]])


SUMMARY_TABLES = ModelTables.build(tiny_playout(), speed_params("both"))


@pytest.fixture(scope="module")
def speed_geweke_case() -> dict[str, Any]:
    layout, p = tiny_playout(), speed_params("both")
    rng = np.random.default_rng(31)
    n_steps = int(GEWEKE_STEPS[-1])

    def prior_path() -> dict[str, np.ndarray]:
        q = simulate_path(layout, p, GEWEKE_SCHED, rng, max_steps=n_steps, linger=10**6,
                          start=sample_initial(layout, GEWEKE_SCHED, rng))
        return {"x": q.x, "k": q.k, "mode": q.mode, "kind": q.kind, "entry": q.entry,
                "u": np.full(len(q.x), q.speed_u), "z": zpath(q)}

    def stack(paths: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        return {f: np.stack([q[f] for q in paths], -1) for f in paths[0]}

    ref = stack([prior_path() for _ in range(4000)])
    reference = np.array([speed_summary(ref, b) for b in range(4000)])
    return {"layout": layout, "p": p, "reference": reference, "start": stack([prior_path() for _ in range(800)])}


def speed_geweke_failures(case: dict[str, Any], model_cls: type | None = None,
                          family_cls: type = ParticleFamily, ar_gibbs: bool = True) -> list[int]:
    """Geweke's joint test as `test_particle.geweke_failures`, a sweep being
    one PGAS pass (N = 4) and the Gibbs step for `u`. Returns the summaries that drift."""
    layout, p, reference, start = case["layout"], case["p"], case["reference"], case["start"]
    chains = start["x"].shape[-1]
    rng = np.random.default_rng(33)
    model = ParticleModel.build(layout, p)
    if model_cls is not None:
        model = broken(model, model_cls)
    family = family_cls(layout, ar_gibbs=ar_gibbs)
    path = State(*(jnp.asarray(start[f], dtype=jnp.float64 if f == "x" else jnp.int32)
                   for f in ("x", "k", "mode", "kind", "entry")), u=jnp.asarray(start["u"]), z=jnp.asarray(start["z"]))
    for sweep in range(12):
        x = np.asarray(path.x)
        ys = [observe_x(x[GEWEKE_STEPS, b], p, layout.length_ft, rng) for b in range(chains)]
        batch = batch_of([ParticleTrip(GEWEKE_STEPS, y, GEWEKE_SCHED, np.zeros(3, dtype=bool)) for y in ys])
        new = run_filter(model, make_filter_batch(batch), 4, key(40 + sweep), reference=path, keep_path=True).path
        path = tree_map(jnp.asarray, family.gibbs(p, model, to_host(new), batch, rng))
    got_path = {f.name: np.asarray(getattr(path, f.name)) for f in fields(State)}
    got = np.array([speed_summary(got_path, b) for b in range(chains)])
    fails = []
    for q in range(reference.shape[1]):
        se = math.sqrt(reference[:, q].var() / len(reference) + got[:, q].var() / chains)
        if not within(got[:, q].mean(), reference[:, q].mean(), se):
            fails.append(q)
    return fails


def test_pgas_geweke_with_speed(speed_geweke_case: dict[str, Any]) -> None:
    assert speed_geweke_failures(speed_geweke_case) == []
    # Without z's FFBS step, PGAS alone keeps the joint too (it samples z with the positions).
    assert speed_geweke_failures(speed_geweke_case, ar_gibbs=False) == []
    # Power: the AR(1) density dropped from the ancestor weights (caught without FFBS, which repairs z's
    # joins), u drawn from its prior, and z redrawn with twice its sd, are caught.
    assert speed_geweke_failures(speed_geweke_case, NoArParticle, ar_gibbs=False) != []
    assert speed_geweke_failures(speed_geweke_case, family_cls=PriorTripFamily) != []
    assert speed_geweke_failures(speed_geweke_case, family_cls=WideArFamily) != []


# ------------------------------------------------------------------ 5. M-step and SAEM


def test_ar1_mle_matches_direct_maximisation() -> None:
    """`ar1_mle` (profile over ρ, τ² closed form) against a grid over both,
    on statistics of simulated AR(1) series; and `m_step` turns the parts
    on only when their statistics are there."""
    rng = np.random.default_rng(3)
    rho, tau, b, t_len = 0.97, 0.3, 20, 400
    z = np.zeros((t_len + 1, b))
    z[0] = tau * rng.standard_normal(b)
    for t in range(1, t_len + 1):
        z[t] = rho * z[t - 1] + tau * math.sqrt(1 - rho**2) * rng.standard_normal(b)
    zero = {f.name: np.zeros(()) for f in fields(SuffStats)}
    st = SuffStats(**{**zero, "ar_n0": np.asarray(b * 1.0), "ar_s0": np.asarray((z[0] ** 2).sum()),
                      "ar_n": np.asarray(b * t_len * 1.0), "ar_s00": np.asarray((z[:-1] ** 2).sum()),
                      "ar_s11": np.asarray((z[1:] ** 2).sum()), "ar_s01": np.asarray((z[:-1] * z[1:]).sum())})
    from aaata_gtfs.model.particle.stats import Prior

    prior = Prior(weight=0.0)
    r_hat, t_hat = ar1_mle(st, prior)

    def loglik(r: float, s: float) -> float:
        v = s**2 * (1 - r**2)
        return float(-0.5 * b * math.log(s**2) - (z[0] ** 2).sum() / (2 * s**2)
                     - 0.5 * b * t_len * math.log(v) - ((z[1:] - r * z[:-1]) ** 2).sum() / (2 * v))

    rs, ss = np.linspace(0.9, 0.995, 96), np.linspace(0.15, 0.6, 91)
    grid = np.array([[loglik(r, s) for s in ss] for r in rs])
    i, j = np.unravel_index(grid.argmax(), grid.shape)
    assert abs(r_hat - rs[i]) <= 0.0011 and abs(t_hat - ss[j]) <= 0.0051
    assert loglik(r_hat, t_hat) >= grid.max() - 1e-6
    assert abs(r_hat - rho) < 0.01 and abs(t_hat - tau) < 0.08
    # m_step: the parts are on only with their statistics.
    fake = SuffStats(**{f.name: np.ones(np.shape(getattr(st, f.name))) for f in fields(SuffStats)})
    off = m_step(replace(fake, trip_n=np.zeros(()), ar_n=np.zeros(())))
    assert not off.speed_trip and not off.speed_ar
    on = m_step(fake)
    assert on.speed_trip and on.speed_ar


def mile_layout() -> ParticleLayout:
    """A mile with three stops (besides the first) and three lights."""
    el: list[tuple[Literal["stop", "light"], float]] = [("stop", 0.0), ("stop", 1300.0), ("light", 2000.0), ("stop", 2700.0), ("light", 3400.0),
          ("stop", 4000.0), ("light", 4700.0)]
    return ParticleLayout("mile", 5280.0, tuple(
        ParticleElement(kind, d, f"{kind}{i}", i + 1 if kind == "stop" else None) for i, (kind, d) in enumerate(el)))


def mile_truth(layout: ParticleLayout, speed_trip_tau: float = 0.0, speed_ar_rho: float = 0.0,
               speed_ar_tau: float = 0.0) -> ParticleParams:
    n_seg, nl, ns = layout.n_segments, len(layout.lights), len(layout.stops)
    sig = 0.4
    return ParticleParams(
        seg_mu=np.log(np.linspace(22.0, 34.0, n_seg)) - sig**2 / 2, seg_sigma=np.full(n_seg, sig),
        seg_queue=np.full(n_seg, 0.01), queue_exit=0.2, p_red=np.full(nl, 0.4), red_log_mean=np.full(nl, np.log(40.0)),
        red_tau=0.3, red_q_log_mean=np.full(nl, np.log(80.0)), red_q_sigma=0.5, p_stop=np.full(ns, 0.5),
        dwell_mu=np.full(ns, np.log(12.0)), dwell_sigma=np.full(ns, 0.5), p_hold=np.full(ns, 0.3), sigma_ft=30.0,
        outlier=0.01, speed_trip_tau=speed_trip_tau, speed_ar_rho=speed_ar_rho, speed_ar_tau=speed_ar_tau)


def mile_trips(layout: ParticleLayout, truth: ParticleParams, n: int, seed: int) -> list[ParticleTrip]:
    """Trips pinging every 25–35 s (the feed's cadence)."""
    rng = np.random.default_rng(seed)
    plain = replace(truth, speed_trip_tau=0.0, speed_ar_rho=0.0, speed_ar_tau=0.0)
    nominal = nominal_departures(layout, plain, rng)
    out = []
    for _ in range(n):
        sched = schedules(nominal, rng)
        path = simulate_path(layout, truth, sched, rng, linger=30)
        steps = np.array(ping_steps(path.n_steps, rng, 25, 35))
        out.append(ParticleTrip(steps, observe(path, steps, truth, layout.length_ft, rng), sched,
                                np.zeros(len(layout.stops), dtype=bool), true_dist_ft=path.x.copy()))
    return out


@pytest.mark.parametrize("variant", ["trip", "ar"])
def test_saem_recovers_speed_parts(variant: str) -> None:
    """SAEM from uninformed values (and τ_u 0.1, or ρ 0.97 and τ_z 0.15)
    recovers the per-trip factor's sd, or the AR(1) deviation's ρ and τ, on a
    mile of simulated trips, and the step spread with it. (EM moves the AR(1)
    part slowly: from ρ 0.9, whose memory is shorter than the pings' 30 s,
    it hardly moves in 100 iterations; hence `--speed-ar-rho 0.99` by default.)"""
    layout = mile_layout()
    truth = (mile_truth(layout, speed_trip_tau=0.3) if variant == "trip"
             else mile_truth(layout, speed_ar_rho=0.98, speed_ar_tau=0.25))
    trips = mile_trips(layout, truth, 50, seed=4)
    start = replace(uninformed_params(layout), sigma_ft=30.0)
    start = (replace(start, speed_trip_tau=0.1) if variant == "trip"
             else replace(start, speed_ar_rho=0.97, speed_ar_tau=0.15))
    res = saem(ParticleFamily(layout), start, batch_of(trips), SaemConfig(40, 60, 30), 5)
    fitted = res.params
    if variant == "trip":
        assert abs(fitted.speed_trip_tau - 0.3) < 0.1, fitted.speed_trip_tau
        assert not fitted.speed_ar
    else:
        assert 0.96 < fitted.speed_ar_rho < 0.995, fitted.speed_ar_rho
        assert 0.15 < fitted.speed_ar_tau < 0.4, fitted.speed_ar_tau
        assert not fitted.speed_trip
    assert abs(np.median(fitted.seg_sigma) - 0.4) < 0.1, fitted.seg_sigma


def test_forecasts_are_calibrated_at_the_truth_with_speed() -> None:
    """At the true θ (both speed parts) the forecast distribution of the true
    position is calibrated (randomised PIT uniform at horizons 0–60 s): the
    bootstrap filter's `u`, `z` and their propagation forecast correctly."""
    from aaata_gtfs.model.particle.forecast import forecast_horizons
    from tests.test_particle import tiny_trips

    layout, p = tiny_playout(), speed_params("both")
    trips = tiny_trips(30, seed=60, cadence=(8, 16), p=p)
    fb = make_filter_batch(batch_of(trips))
    model = ParticleModel.build(layout, p)
    horizons = [0, 10, 30, 60]
    fc = forecast_horizons(model, fb, horizons, 300, 200, key(61), chunk=128)
    rng = np.random.default_rng(62)
    for k, h in enumerate(horizons):
        steps = fc.origin_step + h
        ok = np.array([s < len(trips[b].true_dist_ft) for b, s in zip(fc.trip, steps)])
        truth = np.array([trips[b].true_dist_ft[s] for b, s in zip(fc.trip[ok], steps[ok])])
        smp = fc.samples[ok, k]
        pit = ((smp < truth[:, None]).sum(1) + rng.random(len(truth)) * ((smp == truth[:, None]).sum(1) + 1)) \
            / (smp.shape[1] + 1)
        counts = np.bincount(np.minimum((pit * 5).astype(int), 4), minlength=5)
        expected = len(pit) / 5
        assert ((counts - expected) ** 2 / expected).sum() < 25, (h, counts)
