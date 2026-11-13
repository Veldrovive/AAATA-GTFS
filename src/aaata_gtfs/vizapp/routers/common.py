"""Helpers shared by the routers."""

from typing import Any

import numpy as np
from fastapi import Response
from pydantic import BaseModel

from aaata_gtfs.vizapp.binpack import MEDIA_TYPE, pack


def binary(meta: BaseModel, arrays: dict[str, np.ndarray]) -> Response:
    """A `binpack` response: `meta` as the JSON header, then the arrays."""
    return Response(pack(meta.model_dump(mode="json"), arrays), media_type=MEDIA_TYPE)


def finite_or_none(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def as_list(a: Any) -> list[Any]:
    return np.asarray(a).tolist()
