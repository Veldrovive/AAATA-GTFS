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
from typing import Any, Literal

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
    #: Speed-law changes between elements (sorted, each strictly between its neighbouring elements).
    boundaries: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        b = np.asarray(self.boundaries, dtype=float)
        if len(b):
            pos = self.positions()
            if (np.diff(b) <= 0).any() or b[0] <= 0 or b[-1] >= self.length_ft:
                raise ValueError(f"{self.key}: boundaries must be increasing and inside (0, length)")
            if len(pos) and np.isin(b, pos).any():
                raise ValueError(f"{self.key}: a boundary at an element")

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def n_segments(self) -> int:
        """Speed segments: element segments, split at the boundaries."""
        return len(self.elements) + 1 + len(self.boundaries)

    @property
    def n_element_segments(self) -> int:
        return len(self.elements) + 1

    def boundary_positions(self) -> np.ndarray:
        return np.asarray(self.boundaries, dtype=float)

    @property
    def stops(self) -> list[ParticleElement]:
        return [e for e in self.elements if e.kind == "stop"]

    @property
    def lights(self) -> list[ParticleElement]:
        return [e for e in self.elements if e.kind == "light"]

    def positions(self) -> np.ndarray:
        return np.array([e.dist_ft for e in self.elements], dtype=float)

    def previous_positions(self) -> np.ndarray:
        """`[n_element_segments]`: where element segment `k` starts (element `k - 1`'s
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

    def segment_starts_ft(self) -> np.ndarray:
        """Where each speed segment starts (`n_segments`)."""
        breaks = np.concatenate([np.clip(self.positions(), 0, self.length_ft), self.boundary_positions()])
        return np.concatenate([[0.0], np.sort(breaks, kind="stable")])

    def segment_lengths_ft(self) -> np.ndarray:
        """Length of each speed segment (`n_segments`)."""
        return np.diff(np.concatenate([self.segment_starts_ft(), [self.length_ft]]))

    def element_segment_of(self, dist_ft: float) -> int:
        """The element segment of a bus at `dist_ft` that has passed every element at or before it."""
        return int(np.searchsorted(self.positions(), dist_ft, side="right"))

    def segment_of(self, dist_ft: float) -> int:
        """The speed segment of a bus at `dist_ft` that has passed every element at or before it."""
        return self.element_segment_of(dist_ft) + int(np.searchsorted(self.boundary_positions(), dist_ft, side="right"))


    def to_dict(self) -> dict[str, object]:
        """JSON-able (`from_dict` reads it back)."""
        return {"key": self.key, "length_ft": self.length_ft, "boundaries": list(self.boundaries),
                "elements": [{"kind": e.kind, "dist_ft": e.dist_ft, "ref": e.ref, "stop_sequence": e.stop_sequence}
                             for e in self.elements]}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ParticleLayout":
        return ParticleLayout(
            str(d["key"]), float(d["length_ft"]),
            tuple(ParticleElement(e["kind"], float(e["dist_ft"]), str(e["ref"]),
                                  None if e.get("stop_sequence") is None else int(e["stop_sequence"]))
                  for e in d["elements"]),
            tuple(float(b) for b in d.get("boundaries", ())),
        )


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


def merge_close_lights(elements: Sequence[ParticleElement], merge_ft: float | None) -> list[int]:
    """Indices of the `elements` (sorted by distance) to keep when a light that follows another light within
    `merge_ft` (nothing in between) is folded into it: the pair acts as one signal at the first light, whose
    queue reaches back from there (E031: the signal pair of the US-23 interchange on Washtenaw, 412 ft apart,
    where buses almost never stop at the second). Chains merge into their first light. None: keep all."""
    keep: list[int] = []
    for i, e in enumerate(elements):
        # (The previous element is a light, so the last kept one heads this run of lights.)
        if (merge_ft is not None and e.kind == "light" and i > 0 and elements[i - 1].kind == "light"
                and e.dist_ft - elements[keep[-1]].dist_ft < merge_ft):
            continue
        keep.append(i)
    return keep


def with_merged_lights(layout: ParticleLayout, merge_ft: float | None) -> ParticleLayout:
    """`layout` with lights within `merge_ft` after a light folded into it (`merge_close_lights`)."""
    keep = merge_close_lights(layout.elements, merge_ft)
    if len(keep) == layout.n_elements:
        return layout
    return ParticleLayout(layout.key, layout.length_ft, tuple(layout.elements[i] for i in keep), layout.boundaries)


def layout_from_discrete(layout: Layout, length_ft: float) -> ParticleLayout:
    """The discrete layout's elements at their exact distances (elements the
    discrete layout dropped for want of a free cell stay dropped)."""
    return ParticleLayout(
        layout.key, length_ft,
        _sorted([ParticleElement(e.kind, e.dist_ft, e.ref, e.stop_sequence) for e in layout.elements]),
    )
