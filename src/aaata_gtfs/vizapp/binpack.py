"""A compact binary format for bulky arrays: a small JSON header, then raw arrays.

Layout (all little-endian): a `uint32` header length `H`, `H` bytes of UTF-8
JSON, zero padding to a multiple of 8, then each array's bytes at the offset
the header gives (relative to the end of the padding, 8-byte aligned). The
header is `{"meta": {...}, "arrays": {name: {"dtype", "shape", "offset"}}}`;
dtypes are `float32`, `float64`, `uint8`, `uint16`, `int32`. The frontend's
`web/src/api/binpack.ts` reads it into typed arrays.
"""

import json
import struct
from typing import Any

import numpy as np

MEDIA_TYPE = "application/x-vizpack"

_DTYPES = {"float32", "float64", "uint8", "uint16", "int32"}


def _align(n: int) -> int:
    return (n + 7) // 8 * 8


def pack(meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> bytes:
    specs: dict[str, dict[str, Any]] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        dtype = a.dtype.name
        if dtype not in _DTYPES:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        data = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        specs[name] = {"dtype": dtype, "shape": list(a.shape), "offset": offset}
        chunks.append(data + b"\0" * (_align(len(data)) - len(data)))
        offset += _align(len(data))
    header = json.dumps({"meta": meta, "arrays": specs}, separators=(",", ":")).encode()
    pad = _align(4 + len(header)) - 4 - len(header)
    return struct.pack("<I", len(header)) + header + b"\0" * pad + b"".join(chunks)


def unpack(payload: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The inverse of `pack` (for tests)."""
    (h,) = struct.unpack_from("<I", payload)
    header = json.loads(payload[4:4 + h])
    base = _align(4 + h)
    arrays = {}
    for name, spec in header["arrays"].items():
        dt = np.dtype(spec["dtype"]).newbyteorder("<")
        count = int(np.prod(spec["shape"])) if spec["shape"] else 1
        start = base + spec["offset"]
        arrays[name] = np.frombuffer(payload, dtype=dt, count=count, offset=start).reshape(spec["shape"])
    return header["meta"], arrays


def quantize_density(density: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`[T, B]` probabilities as uint8 scaled by each row's maximum, and the maxima."""
    peak = density.max(axis=-1).astype(np.float32)
    scale = np.where(peak > 0, 255.0 / np.maximum(peak, 1e-30), 0.0)
    return np.round(density * scale[..., None]).astype(np.uint8), peak


def quantize_positions(x: np.ndarray, length_ft: float) -> tuple[np.ndarray, float]:
    """Distances in `[0, length_ft]` as uint16 and the feet per unit."""
    ft_per_unit = max(length_ft, 1.0) / 65535.0
    return np.round(np.clip(x, 0, length_ft) / ft_per_unit).astype(np.uint16), ft_per_unit
