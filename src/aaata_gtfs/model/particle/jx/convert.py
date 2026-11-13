"""Between the torch states (`PState`, `DState`) and the JAX ones (`JState`, `JDState`)."""

from dataclasses import fields
from typing import Any, overload

import jax.numpy as jnp
import numpy as np
import torch

from aaata_gtfs.model.particle.discrete import DState
from aaata_gtfs.model.particle.jx.discrete import JDState
from aaata_gtfs.model.particle.jx.particle import JState
from aaata_gtfs.model.particle.model import PState
from aaata_gtfs.model.particle.smc import Tensors

_TO_JAX: dict[type, type] = {PState: JState, DState: JDState}
_TO_TORCH: dict[type, type] = {v: k for k, v in _TO_JAX.items()}


@overload
def to_jax(s: PState) -> JState: ...


@overload
def to_jax(s: DState) -> JDState: ...


def to_jax(s: Tensors) -> Any:
    """A torch state as the JAX one (integers as int32)."""
    cls = _TO_JAX[type(s)]
    out = {}
    for name, f in s.tensors():
        a = f.cpu().numpy()
        out[name] = jnp.asarray(a.astype(np.int32) if np.issubdtype(a.dtype, np.integer) else a)
    return cls(**out)


@overload
def to_torch(s: JState, device: torch.device | str = "cpu") -> PState: ...


@overload
def to_torch(s: JDState, device: torch.device | str = "cpu") -> DState: ...


def to_torch(s: Any, device: torch.device | str = "cpu") -> Any:
    """A JAX state as the torch one (integers as long)."""
    cls = _TO_TORCH[type(s)]
    out = {}
    for f in fields(s):
        a = np.array(getattr(s, f.name))
        out[f.name] = torch.as_tensor(a.astype(np.int64) if np.issubdtype(a.dtype, np.integer) else a, device=device)
    return cls(**out)
