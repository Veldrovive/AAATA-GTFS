"""
Plans a loop of bus rides that starts and ends at one stop, for recording
ground-truth phone GPS tracks on TheRide's buses, and replans the way back
mid-loop when buses run off schedule. See README "Planning a ride to collect
ground truth".

    uv run scripts/plan_ride.py -d 2026-11-16 -t 09:00 -s "Pontiac + Taylor" -l 3h
    uv run scripts/plan_ride.py replan -a "Nixon + Plymouth"            # waiting at a stop
    uv run scripts/plan_ride.py replan -r 65 -a 1350 --live             # on a route 65 bus, next stop 1350

`plan` saves its plans to <data>/ride_plan.json; `replan` reads the return stop,
the target end time and what has been ridden from it.
"""
import argparse
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

from aaata_gtfs import db
from aaata_gtfs.config import DATA_PATH, LOCAL_TZ, THERIDE_CREDIT, db_path
from aaata_gtfs.queries import all_trip_modifications
from aaata_gtfs.ride_planner import (
    RECORDING_REMINDER,
    AmbiguousStop,
    Origin,
    Plan,
    PlanOptions,
    SavedPlan,
    Stop,
    StopNotFound,
    TripNotFound,
    Weights,
    all_stops,
    apply_live,
    current_trip,
    delay_trip,
    detour_notes,
    fetch_trip_updates,
    fmt_duration,
    fmt_time,
    format_plan,
    load_saved_plan,
    load_timetable,
    local_start,
    plan_json,
    plan_rides,
    resolve_stop,
    ridden_legs,
    saved_plan_json,
)
from aaata_gtfs.static_gtfs import StaticGtfs

PLAN_FILE = "ride_plan.json"


def parse_duration(value: str) -> float:
    """`3h`, `150m`, `2h30m`, `2:30` or plain minutes, to seconds."""
    v = value.strip().lower().replace(" ", "")
    if ":" in v:
        h, mi = v.split(":")
        return (int(h) * 60 + int(mi)) * 60.0
    match = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?:in)?)?", v)
    if match and (match.group(1) or match.group(2)):
        return (float(match.group(1) or 0) * 60 + float(match.group(2) or 0)) * 60.0
    try:
        return float(v) * 60.0
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a duration: {value!r} (try 3h, 150m or 2h30m)") from None


def parse_routes(value: str) -> frozenset[str]:
    return frozenset(r.strip() for r in value.split(",") if r.strip())


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help=f"Data directory (default: {DATA_PATH})")
    parser.add_argument("--transfer-min", type=float, default=2.0, help="Minimum wait between buses, min (2)")
    parser.add_argument("--transfer-max", type=float, default=12.0, help="Maximum wait between buses, min (12)")
    parser.add_argument("--transfer-target", type=float, default=5.0, help="Preferred wait, min (5)")
    parser.add_argument("--min-ride", type=float, default=10.0,
                        help="Shortest ride worth taking, min (10; the ride home is exempt)")
    parser.add_argument("-w", "--max-walk-ft", type=float, default=500.0,
                        help="Walking transfers between stops this close, ft (500: across an intersection; "
                             "0: same stop only)")
    parser.add_argument("--routes", type=parse_routes, default=None, help="Only these routes, e.g. 4,22,104")
    parser.add_argument("-p", "--prefer-routes", type=parse_routes, default=frozenset(),
                        help="Favour these routes, e.g. 4,104")
    parser.add_argument("--prefer-weight", type=float, default=0.5,
                        help="Bonus per minute on a preferred route, in cost minutes (0.5; 2 to insist)")
    parser.add_argument("--allow-repeat", action="store_true",
                        help="Allow riding a stop-to-stop stretch twice before the ride home (default: avoid)")
    parser.add_argument("-k", "--alternatives", type=int, default=3, help="How many plans to show (3)")
    parser.add_argument("--beam-width", type=int, default=600, help="Search breadth (600)")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    parser.add_argument("--map", type=Path, default=None, help="Write a folium map of the plans to this HTML file")
    parser.add_argument("--kml", type=Path, default=None,
                        help="Write the plans as KML (one folder per plan) to open on a phone: import it in Google "
                             "My Maps (it then shows in Google Maps under Saved > Maps) or any KML viewer")
    parser.add_argument("--no-detours", action="store_true", help="Don't look up detours in the stored RT data")


def options(args: argparse.Namespace, duration_s: float, **extra: Any) -> PlanOptions:
    return PlanOptions(
        duration_s=duration_s, transfer_min_s=args.transfer_min * 60, transfer_max_s=args.transfer_max * 60,
        transfer_target_s=args.transfer_target * 60, min_ride_s=args.min_ride * 60,
        max_walk_ft=args.max_walk_ft, avoid_repeat=not args.allow_repeat, prefer_routes=args.prefer_routes,
        alternatives=args.alternatives, beam_width=args.beam_width,
        weights=Weights(preferred=args.prefer_weight), **extra,
    )


def resolve_or_exit(stops: dict[str, Stop], query: str, route: str | None = None) -> Stop:
    try:
        return resolve_stop(stops, query, route)
    except StopNotFound as e:
        sys.exit(str(e))
    except AmbiguousStop as e:
        print(f"{len(e.candidates)} stops match {e.query!r}; pass a stop_id (id:N) or code (code:N):",
              file=sys.stderr)
        for s in e.candidates[:60]:
            routes = ", ".join(s.routes) if s.routes else "no service that day"
            print(f"  id:{s.stop_id:<6} code:{s.code or '-':<6} {s.name}  [routes {routes}]", file=sys.stderr)
        sys.exit(2)


def print_plans(plans: list[Plan], problems: list[str], modifications: list[Any], header: str) -> None:
    print(header + "\n")
    for problem in problems:
        print(f"! {problem}")
    if problems:
        print()
    for n, plan in enumerate(plans, 1):
        print(format_plan(plan, n))
        for note in detour_notes(plan, modifications):
            print(f"  Detour: {note}")
        print()
    if plans:
        print(RECORDING_REMINDER)
    print(f"\n{THERIDE_CREDIT}")


def draw_map(plans: list[Plan], static: StaticGtfs, path: Path) -> None:
    import folium
    from xyzservices import providers

    from aaata_gtfs.visualization.route_paths import ANN_ARBOR, ROUTE_COLORS

    basemap = providers.query_name("Esri.WorldGrayCanvas")
    fmap = folium.Map(location=ANN_ARBOR, zoom_start=13, tiles=basemap.build_url(),
                      attr=f"{basemap.html_attribution} | {THERIDE_CREDIT}", max_zoom=basemap.max_zoom)
    bounds: list[tuple[float, float]] = []
    for n, plan in enumerate(plans, 1):
        layer = folium.FeatureGroup(name=f"Plan {n}", show=n == 1)
        for i, leg in enumerate(plan.legs):
            color = ROUTE_COLORS[i % len(ROUTE_COLORS)]
            line = leg_line(static, leg.version, leg.shape_id, leg.trip_id, leg.board_index, leg.alight_index)
            bounds.extend(line)
            tip = (f"{i + 1}. Route {leg.route_name} to {leg.headsign or '?'}: {fmt_time(leg.depart)} "
                   f"{leg.board_stop.label()} → {fmt_time(leg.arrive)} {leg.alight_stop.label()}")
            folium.PolyLine(line, color=color, weight=5, opacity=0.85, tooltip=tip).add_to(layer)
            for stop, what in ((leg.board_stop, f"board {fmt_time(leg.depart)}"),
                               (leg.alight_stop, f"alight {fmt_time(leg.arrive)}")):
                folium.CircleMarker((stop.lat, stop.lon), radius=6, color=color, fill=True, fill_opacity=0.9,
                                    tooltip=f"{stop.label()}: {what} (leg {i + 1}, route {leg.route_name})"
                                    ).add_to(layer)
        layer.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    if bounds:
        lats, lons = [p[0] for p in bounds], [p[1] for p in bounds]
        fmap.fit_bounds([(min(lats), min(lons)), (max(lats), max(lons))])
    fmap.save(str(path))


def write_kml(plans: list[Plan], static: StaticGtfs, path: Path) -> None:
    """The plans as KML: each leg's stretch of its shape, a marker at every boarding and alighting stop
    with its time, and the walks between stops; plan 1 visible, the others hidden."""
    from xml.sax.saxutils import escape

    from aaata_gtfs.visualization.route_paths import ROUTE_COLORS

    def kml_color(hex_rgb: str) -> str:  # KML is aabbggrr
        r, g, b = hex_rgb[1:3], hex_rgb[3:5], hex_rgb[5:7]
        return f"ff{b}{g}{r}"

    def coords(points: list[tuple[float, float]]) -> str:
        return " ".join(f"{lon:.6f},{lat:.6f},0" for lat, lon in points)

    def placemark(name: str, desc: str, style: str, geometry: str, visible: bool) -> str:
        return (f"<Placemark><name>{escape(name)}</name><description>{escape(desc)}</description>"
                f"<visibility>{int(visible)}</visibility><styleUrl>#{style}</styleUrl>{geometry}</Placemark>")

    styles = [f'<Style id="leg{i}"><LineStyle><color>{kml_color(c)}</color><width>5</width></LineStyle>'
              f"<IconStyle><color>{kml_color(c)}</color></IconStyle></Style>" for i, c in enumerate(ROUTE_COLORS)]
    styles.append('<Style id="walk"><LineStyle><color>ff808080</color><width>3</width></LineStyle></Style>')
    folders = []
    for n, plan in enumerate(plans, 1):
        visible = n == 1
        marks = []
        for i, leg in enumerate(plan.legs):
            style = f"leg{i % len(ROUTE_COLORS)}"
            what = f"{i + 1}. Route {leg.route_name} to {leg.headsign or '?'}"
            line = leg_line(static, leg.version, leg.shape_id, leg.trip_id, leg.board_index, leg.alight_index)
            marks.append(placemark(
                what, f"{fmt_time(leg.depart)} {leg.board_stop.label()} → {fmt_time(leg.arrive)} "
                f"{leg.alight_stop.label()} (trip {leg.trip_id})", style,
                f"<LineString><tessellate>1</tessellate><coordinates>{coords(line)}</coordinates></LineString>",
                visible))
            for stop, verb, t in ((leg.board_stop, "board", leg.depart), (leg.alight_stop, "alight", leg.arrive)):
                marks.append(placemark(f"{i + 1} {verb} {fmt_time(t)}: {stop.label()}",
                                       f"{verb} route {leg.route_name} at {fmt_time(t)}", style,
                                       f"<Point><coordinates>{stop.lon:.6f},{stop.lat:.6f},0</coordinates></Point>",
                                       visible))
            if i + 1 < len(plan.legs):
                nxt = plan.legs[i + 1].board_stop
                if nxt.stop_id != leg.alight_stop.stop_id:
                    marks.append(placemark(
                        f"walk to {nxt.label()}", f"after leg {i + 1}", "walk",
                        f"<LineString><coordinates>"
                        f"{coords([(leg.alight_stop.lat, leg.alight_stop.lon), (nxt.lat, nxt.lon)])}"
                        f"</coordinates></LineString>", visible))
        first, last = plan.legs[0], plan.legs[-1]
        folders.append(f"<Folder><name>Plan {n}: {fmt_time(first.depart)}–{fmt_time(last.arrive)}</name>"
                       f"<visibility>{int(visible)}</visibility>{''.join(marks)}</Folder>")
    doc = ('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
           f"<name>Bus ride {fmt_time(plans[0].legs[0].depart)}</name>"
           f"<description>{escape(THERIDE_CREDIT)}</description>{''.join(styles)}{''.join(folders)}"
           "</Document></kml>\n")
    path.write_text(doc, encoding="utf-8")


def leg_line(static: StaticGtfs, version: str, shape_id: str | None, trip_id: str, board_index: int,
             alight_index: int) -> list[tuple[float, float]]:
    """The leg's stretch of its shape (by the agency's shape distances), else straight lines between stops."""
    stop_times = static.stop_times(version, trip_id)
    stops = static.stops(version)
    ends = [stops[st.stop_id] for st in (stop_times[board_index], stop_times[alight_index]) if st.stop_id in stops]
    if shape_id is not None and len(ends) == 2:
        d0, d1 = stop_times[board_index].shape_dist_m, stop_times[alight_index].shape_dist_m
        points = static.shape_points(version, shape_id)
        if d0 is not None and d1 is not None and points and all(p.dist_m is not None for p in points):
            line = [(p.lat, p.lon) for p in points if d0 - 1 <= (p.dist_m or 0.0) <= d1 + 1]
            if len(line) >= 2:
                return [(ends[0].lat, ends[0].lon), *line, (ends[1].lat, ends[1].lon)]
    return [(stops[st.stop_id].lat, stops[st.stop_id].lon)
            for st in stop_times[board_index:alight_index + 1] if st.stop_id in stops]


def open_static(data_path: Path) -> tuple[Any, StaticGtfs]:
    path = db_path(data_path)
    if not path.exists():
        sys.exit(f"no database at {path}")
    session = db.connect(path, read_only=True)
    static = StaticGtfs(session)
    if static.latest_version() is None:
        sys.exit("no static GTFS in the database")
    return session, static


def run_plan(args: argparse.Namespace) -> None:
    session, static = open_static(args.data_path)
    day: date = args.date or datetime.now(LOCAL_TZ).date()
    start = local_start(day, args.start)
    start_stop = resolve_or_exit(all_stops(static, day), args.stop)
    opts = options(args, args.duration, tolerance=args.tolerance, max_initial_wait_s=args.max_initial_wait * 60)
    window_end = start + opts.max_initial_wait_s + args.duration * (1 + opts.tolerance) + 3600
    tt = load_timetable(static, day, start - 3600, window_end, args.routes, args.max_walk_ft)
    target = tt.stops.get(start_stop.stop_id, start_stop)
    result = plan_rides(tt, Origin(target.stop_id, start), target, opts)
    modifications = [] if args.no_detours else all_trip_modifications(session)
    saved = saved_plan_json(day, target, start, args.duration, result.plans, problems=result.problems,
                            credit=THERIDE_CREDIT)
    if result.plans and not args.no_save:
        args.save.write_text(json.dumps(saved, indent=2))
        print(f"saved: {args.save} (replan assumes plan 1; --choice N for another)", file=sys.stderr)
    if args.json:
        shown = {**saved, "plans": [{**plan_json(p), "detours": detour_notes(p, modifications)}
                                    for p in result.plans]}
        print(json.dumps(shown, indent=2))
    else:
        routes = ", ".join(target.routes) or "none"
        print_plans(result.plans, result.problems, modifications,
                    f"{day:%A %Y-%m-%d}, from {target.label()} [routes {routes}] at {args.start}, "
                    f"{fmt_duration(args.duration)} ±{opts.tolerance:.0%} (scheduled times, static GTFS "
                    f"{static.version_for(day.strftime('%Y%m%d'))})")
    if args.map is not None and result.plans:
        draw_map(result.plans, static, args.map)
        print(f"map: {args.map}", file=sys.stderr)
    if args.kml is not None and result.plans:
        write_kml(result.plans, static, args.kml)
        print(f"kml: {args.kml}", file=sys.stderr)
    if not result.plans:
        sys.exit(1)


def run_replan(args: argparse.Namespace) -> None:
    session, static = open_static(args.data_path)
    saved: SavedPlan | None = None
    plan_path: Path | None = args.plan
    if plan_path is not None and plan_path.exists():
        try:
            saved = load_saved_plan(json.loads(plan_path.read_text()), args.choice)
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            sys.exit(f"can't read {plan_path}: {e}")
    elif args.plan_given:
        sys.exit(f"no saved plan at {plan_path}")
    day: date = args.date or (saved.date if saved else None) or datetime.now(LOCAL_TZ).date()
    now = local_start(day, args.now) if args.now else datetime.now(LOCAL_TZ).timestamp()
    stops = all_stops(static, day)
    here = resolve_or_exit(stops, args.at_stop, args.on_route)
    if args.return_to:
        home = resolve_or_exit(stops, args.return_to)
    elif saved is not None:
        home = stops[saved.return_stop_id]
    else:
        sys.exit("give --to (the stop to return to) or --plan (a saved plan)")
    if args.by:
        end_by = local_start(day, args.by)
    elif saved is not None:
        end_by = saved.end
    else:
        sys.exit("give --by (when to be back) or --plan (a saved plan)")

    opts = options(args, max(end_by - now, 0.0), early_s=args.early * 60, late_s=args.late * 60,
                   max_initial_wait_s=args.transfer_max * 60 * 2)
    since = min([now] + [leg.depart for leg in (saved.legs if saved else ())])
    tt = load_timetable(static, day, since - 3600, max(now, end_by) + 4 * 3600, args.routes, args.max_walk_ft)
    live_note = "scheduled times"
    if args.live:
        try:
            updates = fetch_trip_updates()
            tt, changed = apply_live(tt, updates, now)
            live_note = f"live predictions for {changed} trips, schedule elsewhere"
        except Exception as e:  # noqa: BLE001 - any failure falls back to the schedule
            live_note = f"scheduled times (live fetch failed: {e})"
    origin = Origin(here.stop_id, now, walk=True)
    on = ""
    if args.on_route:
        try:
            ti, k = current_trip(tt, args.on_route, here.stop_id, now, args.trip_id, args.headsign,
                                 prefer=[leg.trip_id for leg in (saved.legs if saved else ())])
        except TripNotFound as e:
            sys.exit(str(e))
        trip = tt.trips[ti]
        late = now - trip.arrivals[k]
        # Without a live prediction, the rider's own position says how late the bus is.
        tt = delay_trip(tt, ti, k, now)
        origin = Origin(here.stop_id, now, trip_index=ti, stop_index=k)
        on = f" on route {trip.route_name} to {trip.headsign or '?'} (trip {trip.trip_id}"
        on += f", {fmt_duration(late)} behind schedule)" if late >= 60 else ")"
    # After any delay is applied, so the bus being ridden counts as ridden only up to here.
    ridden = ridden_legs(tt, saved.legs, now) if saved is not None else []
    target = tt.stops.get(home.stop_id, home)
    result = plan_rides(tt, origin, target, opts, end_by=end_by, ridden=ridden)
    modifications = [] if args.no_detours else all_trip_modifications(session)
    earliest = result.earliest_return
    if args.json:
        print(json.dumps({
            "now": datetime.fromtimestamp(now, LOCAL_TZ).isoformat(), "at": here.stop_id, "on_route": args.on_route,
            "return_to": target.stop_id, "return_by": datetime.fromtimestamp(end_by, LOCAL_TZ).isoformat(),
            "earliest_return": (datetime.fromtimestamp(earliest, LOCAL_TZ).isoformat() if earliest else None),
            "times": live_note, "plans": [{**plan_json(p), "detours": detour_notes(p, modifications)}
                                          for p in result.plans],
            "problems": result.problems, "credit": THERIDE_CREDIT,
        }, indent=2))
    else:
        header = (f"Replan at {fmt_time(now)} from {here.label()}{on}, back to {target.label()} by "
                  f"{fmt_time(end_by)} ({live_note})")
        if earliest is not None:
            header += f"\nEarliest possible return: about {fmt_time(earliest)}."
        print_plans(result.plans, result.problems, modifications, header)
    if args.map is not None and result.plans:
        draw_map(result.plans, static, args.map)
        print(f"map: {args.map}", file=sys.stderr)
    if args.kml is not None and result.plans:
        write_kml(result.plans, static, args.kml)
        print(f"kml: {args.kml}", file=sys.stderr)
    if not result.plans:
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("plan", "replan", "-h", "--help"):
        argv.insert(0, "plan")
    parser = argparse.ArgumentParser(description="Plan a loop of bus rides from and back to one stop, "
                                                 "or replan the way back mid-loop.")
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="Plan a loop (the default command)")
    plan.add_argument("-d", "--date", type=date.fromisoformat, default=None,
                      help="YYYY-MM-DD (default: today, local)")
    plan.add_argument("-t", "--start", default="09:00", help="Local start time HH:MM (default: 09:00)")
    plan.add_argument("-s", "--stop", required=True,
                      help="Start stop: GTFS stop_id, stop code (the sign's number), or a name fragment; "
                           "'id:N' / 'code:N' to force one reading")
    plan.add_argument("-l", "--duration", type=parse_duration, default=parse_duration("3h"),
                      help="Desired total length, e.g. 3h, 150m, 2h30m (default: 3h)")
    plan.add_argument("--tolerance", type=float, default=0.15, help="Allowed fraction off the length (0.15)")
    plan.add_argument("--max-initial-wait", type=float, default=30.0,
                      help="Latest first departure after --start, min (30)")
    plan.add_argument("--save", type=Path, default=None,
                      help=f"Save the plans for `replan` here (default: <data>/{PLAN_FILE})")
    plan.add_argument("--no-save", action="store_true", help="Don't save the plans")
    add_common(plan)

    replan = sub.add_parser("replan", help="From where you are now, back to the start by the planned end")
    replan.add_argument("-a", "--at", "--at-stop", dest="at_stop", required=True,
                        help="The stop you're at, or (with --on-route) the bus's current or next stop")
    replan.add_argument("-n", "--now", default=None, help="Local time HH:MM (default: the current time)")
    replan.add_argument("-r", "--on-route", default=None, help="You're on a bus of this route")
    replan.add_argument("--trip-id", default=None, help="...on this trip (default: the one at --at around now)")
    replan.add_argument("--headsign", default=None, help="...with this headsign (a fragment)")
    replan.add_argument("--to", "--return-to", dest="return_to", default=None,
                        help="Stop to return to (default: the saved plan's start)")
    replan.add_argument("--by", "--return-by", dest="by", default=None,
                        help="Be back by HH:MM (default: the saved plan's end)")
    replan.add_argument("--plan", type=Path, default=None, help=f"Saved plan (default: <data>/{PLAN_FILE})")
    replan.add_argument("-c", "--choice", type=int, default=1, help="Which saved plan you followed (1)")
    replan.add_argument("-d", "--date", type=date.fromisoformat, default=None,
                        help="YYYY-MM-DD (default: the saved plan's, else today)")
    replan.add_argument("--early", type=float, default=20.0, help="Back up to this early, min (20)")
    replan.add_argument("--late", type=float, default=10.0, help="...or this late, min (10)")
    replan.add_argument("--live", action="store_true",
                        help="Adjust times with one fetch of TheRide's real-time trip updates")
    add_common(replan)

    args = parser.parse_args(argv)
    if args.command == "plan":
        if args.save is None:
            args.save = args.data_path / PLAN_FILE
        run_plan(args)
    else:
        args.plan_given = args.plan is not None
        if args.plan is None:
            args.plan = args.data_path / PLAN_FILE
        run_replan(args)


if __name__ == "__main__":
    main()
