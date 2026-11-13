"""Elements at their exact distances along a shape, for the particle model.

Unlike the discrete `Layout`, nothing is rounded to cells and no element is
dropped: elements sit at their exact distances, sorted (ties keep stop-before-
light order of distance sort, then input order). **Segments** are the
stretches between consecutive elements: segment `s` is where a bus is after
it has dealt with the first `s` elements, so segment 0 is before the first
element (unused when the first stop is at 0) and segment `E` after the last.

The trip's last stop isn't an element: reaching `length_ft` ends the trip.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from aaata_gtfs.geometry import ShapeGeometry
from aaata_gtfs.model.layout import Layout
from aaata_gtfs.osm import LightPosition


@dataclass(frozen=True)
class ParticleElement:
    kind: Literal["stop", "light"]
    dist_ft: float
    #: The GTFS stop_id, or the light's OSM node ids joined by "+".
    ref: str
    stop_sequence: int | None = None


@dataclass(frozen=True)
class ParticleLayout:
    """Elements along one shape (with one trip's stop list), at exact distances."""

    key: str
    length_ft: float
    elements: tuple[ParticleElement, ...]  # sorted by distance

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def n_segments(self) -> int:
        return len(self.elements) + 1

    @property
    def stops(self) -> list[ParticleElement]:
        return [e for e in self.elements if e.kind == "stop"]

    @property
    def lights(self) -> list[ParticleElement]:
        return [e for e in self.elements if e.kind == "light"]

    def positions(self) -> np.ndarray:
        return np.array([e.dist_ft for e in self.elements], dtype=float)

    def previous_positions(self) -> np.ndarray:
        """`[n_segments]`: where segment `k` starts (element `k - 1`'s
        distance, 0 for segment 0); a light's queue is clipped there."""
        return np.concatenate([[0.0], self.positions()])

    def is_light(self) -> np.ndarray:
        return np.array([e.kind == "light" for e in self.elements], dtype=bool)

    def kind_index(self) -> np.ndarray:
        """Each element's index among the lights (for a light) or the stops."""
        out = np.zeros(self.n_elements, dtype=int)
        n_light = n_stop = 0
        for i, e in enumerate(self.elements):
            if e.kind == "light":
                out[i], n_light = n_light, n_light + 1
            else:
                out[i], n_stop = n_stop, n_stop + 1
        return out

    def segment_lengths_ft(self) -> np.ndarray:
        """Length of each segment (`n_segments`)."""
        edges = np.concatenate([[0.0], np.clip(self.positions(), 0, self.length_ft), [self.length_ft]])
        return np.diff(edges)

    def segment_of(self, dist_ft: float) -> int:
        """The segment of a bus at `dist_ft` that has passed every element at or before it."""
        return int(np.searchsorted(self.positions(), dist_ft, side="right"))


def _sorted(candidates: list[ParticleElement]) -> tuple[ParticleElement, ...]:
    return tuple(sorted(candidates, key=lambda e: e.dist_ft))


def build_particle_layout(geometry: ShapeGeometry, lights: Sequence[LightPosition] = ()) -> ParticleLayout:
    """Elements for a shape: its stops (except the last) and lights, at their
    exact distances. Lights at or past the end are left out."""
    length = geometry.length_ft
    candidates = [ParticleElement("stop", s.dist_along_ft, s.stop_id, s.stop_sequence) for s in geometry.stops[:-1]]
    candidates += [
        ParticleElement("light", light.dist_along_ft, "+".join(map(str, light.osm_ids)))
        for light in lights if light.dist_along_ft < length
    ]
    return ParticleLayout(geometry.key, length, _sorted(candidates))


def layout_from_discrete(layout: Layout, length_ft: float) -> ParticleLayout:
    """The discrete layout's elements at their exact distances (elements the
    discrete layout dropped for want of a free cell stay dropped)."""
    return ParticleLayout(
        layout.key, length_ft,
        _sorted([ParticleElement(e.kind, e.dist_ft, e.ref, e.stop_sequence) for e in layout.elements]),
    )
