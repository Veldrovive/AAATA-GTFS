"""E020 stage 2: offline GLM estimates of time-of-day offsets, applied to the fitted model.

Exposure tables: every training trip's ping intervals, each interval's time (s) and
distance (ft) allocated to parameter groups along the distance covered (a stationary
interval's time goes to the group it sits in), and summed per (group, 15-min bin, day
type). A Poisson GLM with a log-exposure offset, `log E[time] = log dist + a_g + eta(g, t)`,
is fitted to those tables with penalties on `eta`, a sum of components, each
`coef[label(g)] . basis(t)` (`labels`: all one label (global), route clusters, groups)
or a kernel-weighted `Z[g, .] @ coef . basis(t)`. Because the group mean pace is free,
`eta` centred per group (exposure-weighted) is each group's relative pace across the day.

`offsets_from` turns such a relative pace into model `Offsets`, as a multiplier
on each group's moving speed (exponential tilt) and/or queue entry.

All of this is cheap (CPU); scoring in `run_options.py`.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from e020_common import Prepared  # pyrefly: ignore[missing-import]
from tv_forward import BIN_S, BINS_PER_DAY, N_DAY_TYPES, Offsets  # pyrefly: ignore[missing-import]

T = BINS_PER_DAY * N_DAY_TYPES


@dataclass
class Exposure:
    y_s: np.ndarray  # [G, T] seconds
    x_ft: np.ndarray  # [G, T] feet
    route_ft: np.ndarray  # [G, n_routes] training feet driven per group per route
    routes: list[str]


def build_exposure(prepared: Prepared, cache: Path = Path("/tmp/e020/exposure.npz")) -> Exposure:
    """See the module docstring. Cached."""
    routes = sorted({s.route for s in prepared.shapes})
    route_ix = {r: i for i, r in enumerate(routes)}
    if cache.exists():
        z = np.load(cache)
        return Exposure(z["y_s"], z["x_ft"], z["route_ft"], routes)
    from e020_common import clocks  # pyrefly: ignore[missing-import]

    G = prepared.rows.n_groups
    y = np.zeros((G, T))
    x = np.zeros((G, T))
    rf = np.zeros((G, len(routes)))
    for s in prepared.shapes:
        layout = s.nl.layout
        cell_group = s.nl.segment_group[layout.segment_of_cell()]
        cell_ft = layout.cell_ft
        n_cells = layout.n_cells
        r = route_ix[s.route]
        c = clocks(s.train, torch.device("cpu"))
        for t, clk, dt_type in zip(s.train, c.clock_s.numpy(), c.day_type.numpy()):
            d = np.maximum.accumulate(np.clip(t.dist_ft, 0.0, (n_cells - 1) * cell_ft))
            dts = np.diff(t.steps).astype(float)
            mids = clk + (t.steps[:-1] + t.steps[1:]) / 2.0
            bins = ((mids // BIN_S).astype(int) % BINS_PER_DAY) + BINS_PER_DAY * int(dt_type)
            for i in range(len(dts)):
                dt = dts[i]
                if dt <= 0 or dt > 180:
                    continue
                d0, d1 = d[i], d[i + 1]
                c0, c1 = int(d0 // cell_ft), int(d1 // cell_ft)
                b = bins[i]
                if d1 - d0 < 0.5 * cell_ft:
                    y[cell_group[c0], b] += dt  # stationary: all its time, no distance
                    continue
                cells = np.arange(c0, c1 + 1)
                lo = np.maximum(cells * cell_ft, d0)
                hi = np.minimum((cells + 1) * cell_ft, d1)
                span = np.maximum(hi - lo, 0.0)
                frac = span / span.sum()
                gs = cell_group[cells]
                np.add.at(y[:, b], gs, dt * frac)
                np.add.at(x[:, b], gs, span)
                np.add.at(rf[:, r], gs, span)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, y_s=y, x_ft=x, route_ft=rf)
    return Exposure(y, x, rf, routes)


def time_basis(kind: str, day_types: int = 2) -> np.ndarray:
    """A basis `[T, K]` over (15-min bin, day type): `day_types` 2 pools Sat and Sun.
    kinds: `hourly` (one indicator per hour and day type), `fourier-m`, `spline-m` (periodic cubic B-spline, m knots)."""
    day_of = np.array([0, 1, 2] if day_types == 3 else [0, 1, 1])
    n = BINS_PER_DAY
    t = (np.arange(n) + 0.5) * BIN_S / 3600.0  # hours of day
    if kind == "hourly":
        one = np.zeros((n, 24))
        one[np.arange(n), (t // 1).astype(int)] = 1.0
    elif kind.startswith("fourier-"):
        m = int(kind.split("-")[1])
        cols = [np.ones(n)]
        for k in range(1, m + 1):
            cols.append(np.cos(2 * np.pi * k * t / 24))
            cols.append(np.sin(2 * np.pi * k * t / 24))
        one = np.stack(cols, 1)
    elif kind.startswith("spline-"):
        m = int(kind.split("-")[1])
        centres = np.arange(m) * 24.0 / m
        h = 24.0 / m
        # Periodic cubic B-spline: bump of width 4 knot spacings.
        def bump(u: np.ndarray) -> np.ndarray:
            u = np.abs(u)
            return np.where(u < 1, 2 / 3 - u**2 + u**3 / 2, np.where(u < 2, (2 - u) ** 3 / 6, 0.0))
        one = np.stack([bump(((t - c + 12) % 24 - 12) / h) for c in centres], 1)
    else:
        raise ValueError(kind)
    nd = max(day_of) + 1
    basis = np.zeros((T, one.shape[1] * nd))
    for day in range(3):
        d = day_of[day]
        basis[day * BINS_PER_DAY:(day + 1) * BINS_PER_DAY, d * one.shape[1]:(d + 1) * one.shape[1]] = one
    return basis


@dataclass
class Component:
    name: str
    basis: np.ndarray  # [T, K]
    #: the group's label `[G]` (`z` None) ..., or None with `z`: kernel weights `[G, P]`.
    labels: np.ndarray | None
    z: np.ndarray | None
    lam: float  # ridge penalty on the coefficients
    smooth: float = 0.0  # ridge penalty on first differences in the basis index (for `hourly` / `spline`)


def fit_glm(exp: Exposure, components: list[Component], max_iter: int = 300, verbose: bool = False) -> tuple[np.ndarray, list[np.ndarray]]:
    """Penalised Poisson GLM on the exposure tables: returns `a_g` and each component's coefficients."""
    G, _ = exp.y_s.shape
    mask = exp.x_ft > 0
    g, t = np.nonzero(mask)
    g_t = torch.as_tensor(g, dtype=torch.long)
    t_t = torch.as_tensor(t, dtype=torch.long)
    x = torch.as_tensor(exp.x_ft[g, t], dtype=torch.float64)
    y = torch.as_tensor(exp.y_s[g, t], dtype=torch.float64)
    global_pace = float(y.sum() / x.sum())
    per_group_pace = (torch.zeros(G, dtype=torch.float64).index_add(0, g_t, y) + 1.0
                      ) / (torch.zeros(G, dtype=torch.float64).index_add(0, g_t, x) + 1.0 / global_pace)
    alpha = torch.nn.Parameter(torch.log(per_group_pace))
    coefs: list[torch.nn.Parameter] = []
    bases: list[torch.Tensor] = []
    labels: list[torch.Tensor | None] = []
    zs: list[torch.Tensor | None] = []
    for c in components:
        basis = torch.as_tensor(c.basis, dtype=torch.float64)
        bases.append(basis)
        if c.z is not None:
            zs.append(torch.as_tensor(c.z, dtype=torch.float64))
            labels.append(None)
            coefs.append(torch.nn.Parameter(torch.zeros(c.z.shape[1], basis.shape[1], dtype=torch.float64)))
        else:
            assert c.labels is not None
            lab = torch.as_tensor(c.labels, dtype=torch.long)
            labels.append(lab)
            zs.append(None)
            coefs.append(torch.nn.Parameter(torch.zeros(int(lab.max()) + 1, basis.shape[1], dtype=torch.float64)))
    params = [alpha, *coefs]
    opt = torch.optim.LBFGS(params, max_iter=max_iter, history_size=30, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-7, tolerance_change=1e-10)
    scale = float(y.sum())

    def eta() -> torch.Tensor:
        total = alpha[g_t]
        for c, bas, lab, z in zip(coefs, bases, labels, zs):
            if z is not None:
                total = total + ((z[g_t] @ c) * bas[t_t]).sum(-1)
            else:
                assert lab is not None
                total = total + (c[lab[g_t]] * bas[t_t]).sum(-1)
        return total

    def closure() -> torch.Tensor:
        opt.zero_grad()
        lin = eta()
        mu = x * torch.exp(lin)
        loss = (mu - y * (torch.log(x) + lin)).sum()
        for comp, c_ in zip(components, coefs):
            loss = loss + comp.lam * (c_**2).sum()
            if comp.smooth > 0:
                loss = loss + comp.smooth * ((c_[..., 1:] - c_[..., :-1]) ** 2).sum()
        loss = loss / scale
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        lin = eta()
        mu = x * torch.exp(lin)
        dev = 2 * ((torch.where(y > 0, y * torch.log(y / mu), torch.zeros_like(y)) - (y - mu)).sum() / scale)
    if verbose:
        print(f"  GLM: deviance per observed second {float(dev):.4f}")
    return alpha.detach().numpy(), [c.detach().numpy() for c in coefs]


def group_eta(components: list[Component], coefs: list[np.ndarray], G: int) -> np.ndarray:
    """`[G, T]` the fitted relative pace (log) of every group at every time bin, uncentered."""
    out = np.zeros((G, T))
    for comp, c in zip(components, coefs):
        if comp.z is not None:
            part = comp.z @ c @ comp.basis.T  # [G, T]
        else:
            assert comp.labels is not None
            part = (c @ comp.basis.T)[comp.labels]
        out += part
    return out


def centre(eta_gt: np.ndarray, exp: Exposure) -> np.ndarray:
    """`eta` centred per group so that the exposure-weighted mean pace is unchanged."""
    w = exp.x_ft
    g_mean = np.log(np.maximum((w * np.exp(eta_gt)).sum(1), 1e-12) / np.maximum(w.sum(1), 1e-12))
    return eta_gt - g_mean[:, None]


# ---------------------------------------------------------------------- to model offsets


@torch.no_grad()
def offsets_from(eta_centred: np.ndarray, move_probs: np.ndarray, queue_entry: np.ndarray, queue_exit: float,
                 mode: str, kappa: float, device: torch.device) -> Offsets:
    """`Offsets` that multiply each group's speed by `exp(-kappa * eta)`.

    `tilt`: all through the moving speed. `queue`: slowdowns through queue entry,
    speed-ups through the moving speed. `half`: slowdowns half each (of the log),
    speed-ups through the moving speed."""
    beta = kappa * eta_centred
    G, Tn = beta.shape
    adv = np.arange(4.0)
    p = np.maximum(move_probs, 1e-12)
    p = p / p.sum(1, keepdims=True)
    m0 = (p * adv).sum(1)

    def tilt_for(multiplier: np.ndarray) -> np.ndarray:
        """Tilt `[G, T]` with mean moving speed `multiplier * m0` (bisection)."""
        target = np.minimum(m0[:, None] * multiplier, 2.999)
        lo, hi = np.full(beta.shape, -8.0), np.full(beta.shape, 8.0)
        P = p[:, None, :]
        for _ in range(60):
            mid = (lo + hi) / 2
            w = P * np.exp(mid[..., None] * adv)
            m = (w * adv).sum(-1) / w.sum(-1)
            lo = np.where(m < target, mid, lo)
            hi = np.where(m >= target, mid, hi)
        return (lo + hi) / 2

    if mode == "tilt":
        tilt = tilt_for(np.exp(-beta))
        q = np.zeros_like(beta)
    elif mode in ("queue", "half"):
        slow = np.maximum(beta, 0.0)
        fast = np.minimum(beta, 0.0)
        queue_share = 1.0 if mode == "queue" else 0.5
        # Speed-up through the moving speed; of a slowdown, the part not through the queue too.
        tilt = tilt_for(np.exp(-(fast + (1 - queue_share) * slow)))
        a = np.clip(queue_entry, 1e-9, 0.999)[:, None]
        r = queue_exit
        new_a = np.minimum((r + a) * np.exp(queue_share * slow) - r, 0.5)
        new_a = np.maximum(new_a, 1e-9)
        q = np.log(new_a / (1 - new_a)) - np.log(a / (1 - a))
        q = np.where(slow > 0, q, 0.0)
    else:
        raise ValueError(mode)
    assert (G, Tn) == beta.shape
    return Offsets(torch.as_tensor(tilt.T, dtype=torch.float64, device=device),
                   torch.as_tensor(q.T, dtype=torch.float64, device=device))
