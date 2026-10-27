"""Map of what fitted bus position models learned, run by run, against the pings.

One layer per fitted run: its segments colored by mean speed with waits
included (`model.summary.SegmentSummary.overall_mph`), and its stops and lights
sized by their mean delay per pass. One "observed" layer per route layout,
colored the same way from the trips' crossing times, so a run's layer can be
compared with what the buses did. Hover for each segment's or element's
numbers. A panel lists every run's scores, with an optional figure (e.g. speed
and time profiles along the route).
"""

import base64
import html
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import branca.colormap as cm
import folium
from branca.element import Figure
from xyzservices import providers

from aaata_gtfs.config import THERIDE_CREDIT
from aaata_gtfs.geometry import ShapeGeometry
from aaata_gtfs.model.chain import ModelParams
from aaata_gtfs.model.layout import Layout
from aaata_gtfs.model.summary import (
    ElementSummary, FitScores, ObservedSegments, SavedFit, SegmentSummary, element_summary, segment_summary,
)
from aaata_gtfs.osm import OSM_CREDIT
from aaata_gtfs.visualization.route_paths import ANN_ARBOR

#: Sequential blue ramp (light = slow), steps 250–700 of the reference palette,
#: so the slowest segments still stand out from the gray basemap.
SPEED_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
SPEED_RANGE_MPH = (0.0, 35.0)
#: Element markers: categorical slots kept apart from the blue ramp.
STOP_COLOR = "#eb6834"  # orange
LIGHT_COLOR = "#6250d6"  # violet
#: The color of a segment with no data.
NO_DATA_COLOR = "#8a8a8a"


@dataclass(frozen=True)
class RunDrawing:
    """One fitted run, ready to draw."""

    name: str
    fit: SavedFit
    scores: FitScores
    layout: Layout
    geometry: ShapeGeometry
    #: Stop indices (in `layout.stops`) that are timepoints for some trip.
    timepoints: frozenset[int] = frozenset()

    @property
    def params(self) -> ModelParams:
        return self.fit.params

    @property
    def segments(self) -> SegmentSummary:
        return segment_summary(self.params, self.layout)

    @property
    def elements(self) -> list[ElementSummary]:
        return element_summary(self.params, self.layout)

    def parts(self) -> str:
        """The model's optional parts, in words."""
        p = self.params
        kinds = self.fit.kinds
        parts = [" + ".join(f"{k}s" for k in kinds) if kinds else "segments only"]
        if p.queue_entry is not None:
            parts.append("queue")
        if p.light_queue_entry is not None:
            parts.append(f"light zones {p.light_queue_ft:g} ft")
        if p.crawl_probs is not None:
            parts.append("crawl")
        if p.p_hold is not None:
            parts.append("soft holds")
        elif self.fit.holds:
            parts.append("holds")
        if self.fit.trim_terminals:
            parts.append("trimmed")
        parts.append(f"{self.layout.cell_ft:g} ft × {self.layout.max_advance}")
        return ", ".join(parts)


@dataclass(frozen=True)
class ObservedDrawing:
    """The trips of one layout, measured as the model's segments are."""

    name: str
    layout: Layout
    geometry: ShapeGeometry
    segments: ObservedSegments
    n_trips: int


def _fmt(value: float | None, spec: str = ".1f", none: str = "–") -> str:
    return none if value is None or value != value else format(value, spec)


def _speed_color(colormap: cm.LinearColormap, mph: float) -> str:
    if mph != mph:  # NaN
        return NO_DATA_COLOR
    lo, hi = SPEED_RANGE_MPH
    return colormap(min(max(mph, lo), hi))


def _add_run(run: RunDrawing, observed: ObservedDrawing | None, colormap: cm.LinearColormap,
             layer: folium.FeatureGroup) -> None:
    seg = run.segments
    elements = run.elements
    starting = {e.segment: e for e in elements}
    obs = observed.segments if observed is not None else None
    overall = seg.overall_mph
    for s in range(run.layout.n_segments):
        if seg.length_ft[s] <= 0:
            continue
        e = starting.get(s)
        lines = [
            f"<b>{html.escape(run.name)}</b> &middot; segment {s}",
            f"{seg.start_ft[s]:,.0f}–{seg.end_ft[s]:,.0f} ft ({seg.length_ft[s]:,.0f} ft)",
            f"mean speed, waits included: <b>{_fmt(overall[s])} mph</b>"
            + (f" (observed {_fmt(obs.overall_mph[s])} mph, {obs.n_trips[s]} trips)" if obs is not None else ""),
            f"expected time {seg.time_s[s]:.0f} s"
            + (f" (observed mean {_fmt(obs.mean_time_s[s], '.0f')} s)" if obs is not None else ""),
            f"moving: {seg.moving_mph[s]:.1f} mph mean advance, P(no advance) {seg.p_halt[s]:.2f} per s",
        ]
        if run.params.queue_entry is not None:
            mean_queue = 1 / run.params.queue_exit
            lines.append(f"queue: entered {seg.queue_entry[s]:.1%} of moving seconds, "
                         f"{seg.queue_share[s]:.0%} of time queued (mean queue {mean_queue:.0f} s)")
        if e is not None:
            lines.append(f"starts at a {e.kind}: {seg.element_delay_s[s]:.1f} s mean delay")
        folium.PolyLine(
            run.geometry.path_between(float(seg.start_ft[s]), float(seg.end_ft[s])),
            color=_speed_color(colormap, float(overall[s])),
            weight=6,
            opacity=0.9,
            tooltip="<br>".join(lines),
        ).add_to(layer)
    for e in elements:
        hold = ""
        if e.kind == "stop":
            j = sum(1 for x in elements if x.kind == "stop" and x.dist_ft < e.dist_ft)
            if j in run.timepoints:
                hold = ("<br>timepoint: holds when early" if e.p_hold is None
                        else f"<br>timepoint: P(hold | early) {e.p_hold:.2f}")
        what = "P(stop)" if e.kind == "stop" else "P(red)"
        tooltip = (f"<b>{e.kind} {html.escape(e.ref)}</b> at {e.dist_ft:,.0f} ft<br>"
                   f"{what} {e.p_wait:.2f}, mean wait {e.mean_wait_s:.0f} s when it waits<br>"
                   f"mean delay per pass <b>{e.delay_s:.1f} s</b>{hold}")
        folium.CircleMarker(
            run.geometry.point_at(e.dist_ft),
            radius=3 + 1.5 * min(e.delay_s, 60) ** 0.5,
            color=STOP_COLOR if e.kind == "stop" else LIGHT_COLOR,
            weight=2,
            fill=True,
            fill_color="white",
            fill_opacity=0.9,
            tooltip=tooltip,
        ).add_to(layer)


def _add_observed(observed: ObservedDrawing, colormap: cm.LinearColormap, layer: folium.FeatureGroup) -> None:
    seg = observed.segments
    overall = seg.overall_mph
    for s in range(len(seg.start_ft)):
        if seg.end_ft[s] <= seg.start_ft[s]:
            continue
        folium.PolyLine(
            observed.geometry.path_between(float(seg.start_ft[s]), float(seg.end_ft[s])),
            color=_speed_color(colormap, float(overall[s])),
            weight=6,
            opacity=0.9,
            tooltip=(f"<b>{html.escape(observed.name)}</b> &middot; segment {s}<br>"
                     f"{seg.start_ft[s]:,.0f}–{seg.end_ft[s]:,.0f} ft<br>"
                     f"mean speed, waits and holds included: <b>{_fmt(overall[s])} mph</b><br>"
                     f"mean crossing time {_fmt(seg.mean_time_s[s], '.0f')} s over {seg.n_trips[s]} trips"),
        ).add_to(layer)


def _scores_table(runs: Sequence[RunDrawing], observed: dict[str, ObservedDrawing]) -> str:
    horizons = sorted({h for r in runs for h in (r.scores.crps_ft or {}) if h in (60, 300, 600, 900)})
    head = ("<tr><th>run</th><th>model</th><th>trips<br>train / held out</th><th>σ (ft)</th>"
            "<th>log-lik / obs<br>train</th><th>held out</th>"
            + "".join(f"<th>CRPS<br>{h} s</th>" for h in horizons)
            + "<th>expected trip<br>(min, no holds)</th><th>observed<br>(min)</th></tr>")
    rows = []
    for r in runs:
        crps = r.scores.crps_ft or {}
        obs = observed.get(r.layout.key + f"@{r.layout.cell_ft:g}")
        observed_min = float(obs.segments.mean_time_s[obs.segments.end_ft > obs.segments.start_ft].sum()) / 60 \
            if obs is not None else None
        rows.append(
            f"<tr><td>{html.escape(r.name)}</td><td>{html.escape(r.parts())}</td>"
            f"<td>{r.fit.n_train} / {r.fit.n_test}</td><td>{r.params.sigma_ft:.0f}</td>"
            f"<td>{_fmt(r.scores.train_ll, '.3f')}</td><td><b>{_fmt(r.scores.test_ll, '.3f')}</b></td>"
            + "".join(f"<td>{_fmt(crps.get(h), ',.0f')}</td>" for h in horizons)
            + f"<td>{r.segments.time_s.sum() / 60:.1f}</td><td>{_fmt(observed_min)}</td></tr>"
        )
    return f"<table>{head}{''.join(rows)}</table>"


def plot_model_runs(
    runs: Sequence[RunDrawing],
    observed: Sequence[ObservedDrawing] = (),
    figure_png: bytes | None = None,
) -> folium.Map:
    """A map with one toggleable layer per run (the first shown) and per observed layout."""
    basemap = providers.query_name("Esri.WorldGrayCanvas")
    fmap = folium.Map(
        location=ANN_ARBOR,
        zoom_start=13,
        tiles=basemap.build_url(),
        attr=f"{basemap.html_attribution} | {THERIDE_CREDIT} | Traffic signals {OSM_CREDIT}",
        max_zoom=basemap.max_zoom,
    )
    lo, hi = SPEED_RANGE_MPH
    colormap = cm.LinearColormap(SPEED_RAMP, vmin=lo, vmax=hi,
                                 caption=f"Mean speed over each segment, waits included (mph; ≥ {hi:g} darkest)")
    colormap.add_to(fmap)
    by_key = {f"{o.layout.key}@{o.layout.cell_ft:g}": o for o in observed}
    for i, run in enumerate(runs):
        layer = folium.FeatureGroup(name=html.escape(run.name), show=i == 0)
        _add_run(run, by_key.get(f"{run.layout.key}@{run.layout.cell_ft:g}"), colormap, layer)
        layer.add_to(fmap)
    for o in observed:
        layer = folium.FeatureGroup(name=html.escape(f"observed: {o.name}"), show=False)
        _add_observed(o, colormap, layer)
        layer.add_to(fmap)

    coords = [c for r in runs for c in r.geometry.coordinates]
    if coords:
        lats, lons = zip(*coords)
        fmap.fit_bounds([(min(lats), min(lons)), (max(lats), max(lons))], padding=(20, 20))
    folium.LayerControl(collapsed=False).add_to(fmap)

    figure = ""
    if figure_png is not None:
        data = base64.b64encode(figure_png).decode()
        figure = f'<img src="data:image/png;base64,{data}" alt="speed and time profiles along each route">'
    legend = (f'<p><span style="color:{STOP_COLOR}">&#9711;</span> stop &nbsp; '
              f'<span style="color:{LIGHT_COLOR}">&#9711;</span> traffic light &nbsp; '
              "(size: mean delay per pass; hover for numbers). Pick a run, or an observed layout, "
              "in the layer list; one at a time reads best.</p>")
    panel = f"""
    <style>
      .model-runs-panel {{ position: fixed; left: 10px; bottom: 24px; z-index: 1000; max-width: min(95vw, 1100px);
        max-height: 70vh; overflow: auto; background: #fcfcfb; color: #0b0b0b; padding: 6px 10px;
        border-radius: 6px; box-shadow: 0 1px 5px rgba(0,0,0,0.4); font: 12px/1.35 sans-serif; }}
      .model-runs-panel table {{ border-collapse: collapse; }}
      .model-runs-panel th, .model-runs-panel td {{ padding: 2px 6px; border-bottom: 1px solid #e0dfdb;
        text-align: right; vertical-align: top; }}
      .model-runs-panel td:nth-child(-n+2), .model-runs-panel th:nth-child(-n+2) {{ text-align: left; }}
      .model-runs-panel th {{ color: #52514e; font-weight: 600; }}
      .model-runs-panel img {{ max-width: 100%; }}
      .model-runs-panel summary {{ cursor: pointer; font-weight: 600; }}
    </style>
    <details class="model-runs-panel" open>
      <summary>Fitted runs</summary>
      {legend}
      {_scores_table(runs, by_key)}
      {figure}
    </details>
    """
    cast(Figure, fmap.get_root()).html.add_child(folium.Element(panel))
    return fmap
