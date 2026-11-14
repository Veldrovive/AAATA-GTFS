"""The ride planner: synthetic timetables for the search, the static fixture for loading,
stop lookup and times past midnight, and a mocked feed for live replanning."""

import json
import subprocess
import sys
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from aaata_gtfs import db
from aaata_gtfs import ride_planner as rp
from aaata_gtfs.config import LOCAL_TZ, TRIPS_URL, db_path
from aaata_gtfs.realtime import StopTimeRecord, TripUpdateRecord
from aaata_gtfs.service_dates import schedule_ts
from aaata_gtfs.static_gtfs import StaticGtfs, load_static_file

from .conftest import STATIC_ZIP, fixture_bytes

T0 = datetime(2026, 11, 16, 9, 0, tzinfo=LOCAL_TZ).timestamp()
MIN = 60.0

# A small town: stops 0.5 mi apart (so no two are within walking distance).
COORDS = {
    "A": (42.28, -83.75), "B": (42.29, -83.75), "C": (42.30, -83.75), "D": (42.30, -83.73),
    "E": (42.29, -83.73), "F": (42.28, -83.73), "G": (42.31, -83.75),
}


def stops() -> dict[str, rp.Stop]:
    return {sid: rp.Stop(sid, f"{ord(sid)}", f"{sid} St + Main", lat, lon) for sid, (lat, lon) in COORDS.items()}


def run(trip_id: str, route: str, stop_ids: str, start_min: float, step_min: float = 5.0,
        block: str | None = None) -> rp.TripRun:
    n = len(stop_ids)
    times = tuple(T0 + (start_min + i * step_min) * MIN for i in range(n))
    return rp.TripRun(
        trip_id=trip_id, service_date="20261116", route_id=route, route_name=route, headsign=f"to {stop_ids[-1]}",
        direction_id=0, block_id=block, shape_id=None, version="v", stop_ids=tuple(stop_ids),
        arrivals=times, departures=times, dist_m=(None,) * n, pickup=(True,) * n, dropoff=(True,) * n,
        stop_sequences=tuple(range(1, n + 1)),
    )


def options(duration_min: float, **kw: Any) -> rp.PlanOptions:
    return replace(rp.PlanOptions(duration_s=duration_min * MIN), **kw)


def loop_timetable(second_departs_min: float = 25.0) -> rp.Timetable:
    """Route X runs A-B-C (0 to 20 min); route Y runs C-D-E-F-A, leaving C at `second_departs_min`."""
    return rp.Timetable(stops(), [
        run("x1", "X", "ABCG", 0, step_min=10),
        run("y1", "Y", "CDEFA", second_departs_min, step_min=5),
        run("x2", "X", "ABCG", 60, step_min=10),
    ])


def test_finds_known_loop() -> None:
    tt = loop_timetable()
    result = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(45))
    assert result.plans, result.problems
    plan = result.plans[0]
    assert [leg.trip_id for leg in plan.legs] == ["x1", "y1"]
    assert plan.legs[0].board_stop.stop_id == "A" and plan.legs[-1].alight_stop.stop_id == "A"
    assert plan.legs[0].alight_stop.stop_id == "C"
    assert plan.transfers[0].wait_s == 5 * MIN
    assert plan.elapsed_s == 45 * MIN
    assert plan.n_transfers == 1
    text = rp.format_plan(plan)
    assert "board  09:00  A St + Main" in text and "alight 09:45  A St + Main" in text


@pytest.mark.parametrize("departs_min", [21.0, 40.0])
def test_respects_the_transfer_window(departs_min: float) -> None:
    """1 min (under the 2 min minimum) or 20 min (over the 12 min maximum) to change: no loop."""
    tt = loop_timetable(departs_min)
    result = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(departs_min + 20, tolerance=0.3))
    assert not result.plans
    assert any("transfer window" in p for p in result.problems)


def test_transfer_window_is_configurable() -> None:
    tt = loop_timetable(40.0)
    result = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(60, transfer_max_s=25 * MIN))
    assert [leg.trip_id for leg in result.plans[0].legs] == ["x1", "y1"]


def test_infeasible_length_suggests_one_that_works() -> None:
    tt = loop_timetable()
    result = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(180))
    assert not result.plans
    assert any("45 min" in p for p in result.problems)


def test_service_ended() -> None:
    tt = loop_timetable()
    result = rp.plan_rides(tt, rp.Origin("A", T0 + 3 * 3600), tt.stops["A"], options(45))
    assert not result.plans
    assert any("has ended" in p for p in result.problems)


def test_min_ride_skips_short_hops_but_not_the_ride_home() -> None:
    """X's stops are 10 min apart, so alighting at B (10 min) is allowed but a 5 min
    hop isn't; the 5 min-per-stop ride home on Y is exempt."""
    tt = rp.Timetable(stops(), [
        run("x1", "X", "ABC", 0, step_min=4),  # A-C is 8 min: too short
        run("y1", "Y", "CDEFA", 13, step_min=5),
    ])
    result = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(33, tolerance=0.3))
    assert not result.plans
    result = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(33, tolerance=0.3, min_ride_s=5 * MIN))
    assert [leg.trip_id for leg in result.plans[0].legs] == ["x1", "y1"]


def test_avoid_repeat_refuses_re_riding_a_stretch_before_the_ride_home() -> None:
    """The only loop rides A-B-C (X), back to B (V), then B-C-G (W) re-riding B-C, then home (U)."""
    tt = rp.Timetable(stops(), [
        run("x1", "X", "ABC", 0, step_min=10),
        run("v1", "V", "CB", 25, step_min=15),
        run("w2", "W", "BCG", 45, step_min=10),
        run("u1", "U", "GDEFA", 70, step_min=5),
    ])
    assert not rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(90)).plans
    plan = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(90, avoid_repeat=False)).plans[0]
    assert [leg.trip_id for leg in plan.legs] == ["x1", "v1", "w2", "u1"]
    assert plan.terms["repeat_road"] > 0  # B-C again, and C-B along the same street


def test_stay_on_a_bus_that_continues_as_the_next_trip() -> None:
    """X ends at C and the same bus (block b1) leaves again 1 min later as Y: that's not a
    transfer, so the 2 min minimum doesn't apply."""
    tt = rp.Timetable(stops(), [
        run("x1", "X", "ABC", 0, step_min=10, block="b1"),
        run("y1", "Y", "CDEFA", 21, step_min=5, block="b1"),
    ])
    result = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(41))
    plan = result.plans[0]
    assert plan.transfers[0].stay_on and plan.n_transfers == 0
    assert "stay on" in rp.format_plan(plan)


def test_walking_transfer_and_walk_back_to_the_start() -> None:
    """Y leaves from C2, 300 ft from C, and ends at A2, 300 ft from A."""
    s = stops()
    c, a = s["C"], s["A"]
    s["C2"] = rp.Stop("C2", "99", "C2", c.lat + 300 / 364_000, c.lon)
    s["A2"] = rp.Stop("A2", "98", "A2", a.lat - 300 / 364_000, a.lon)
    trips = [run("x1", "X", "ABC", 0, step_min=10), run("y1", "Y", "DEF", 25, step_min=5)]
    times = tuple(T0 + (25 + 5 * i) * MIN for i in range(5))
    trips[1] = replace(trips[1], stop_ids=("C2", "D", "E", "F", "A2"), arrivals=times, departures=times,
                       dist_m=(None,) * 5, pickup=(True,) * 5, dropoff=(True,) * 5, stop_sequences=tuple(range(1, 6)))
    assert not rp.plan_rides(rp.Timetable(s, trips), rp.Origin("A", T0), s["A"], options(46)).plans
    tt = rp.Timetable(s, trips, max_walk_ft=500)
    plan = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(46)).plans[0]
    assert plan.transfers[0].walk_ft == pytest.approx(300, abs=5)
    assert plan.final_walk_ft == pytest.approx(300, abs=5)
    assert plan.end == pytest.approx(T0 + 45 * MIN + 300 / rp.WALK_FT_PER_S, abs=2)
    assert "back to the start stop" in rp.format_plan(plan)


def test_prefer_routes() -> None:
    """Two equal loops via X or via P: preferring P picks it."""
    tt = rp.Timetable(stops(), [
        run("x1", "X", "ABC", 0, step_min=10),
        run("p1", "P", "ABC", 0, step_min=10),
        run("y1", "Y", "CDEFA", 25, step_min=5),
    ])
    first = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(45, prefer_routes=frozenset({"P"})))
    assert first.plans[0].legs[0].route_name == "P"
    assert first.plans[0].terms["preferred"] == 20


# --- replanning ---------------------------------------------------------------------------


def replan_timetable() -> rp.Timetable:
    return rp.Timetable(stops(), [
        run("x1", "X", "ABCG", 0, step_min=10),
        run("y1", "Y", "CDEFA", 25, step_min=5),
        run("y2", "Y", "CDEFA", 55, step_min=5),
        run("q1", "Q", "CGDC", 32, step_min=7),  # a 21 min ride round from C back to C
    ])


def test_replan_from_a_stop_back_by_the_end_time() -> None:
    tt = replan_timetable()
    end_by = T0 + 75 * MIN
    result = rp.plan_rides(tt, rp.Origin("C", T0 + 50 * MIN), tt.stops["A"], options(0), end_by=end_by)
    plan = result.plans[0]
    assert [leg.trip_id for leg in plan.legs] == ["y2"]
    assert plan.end == end_by and plan.target_end == end_by
    assert "on time" in rp.format_plan(plan)


def test_replan_on_a_bus_continues_to_a_transfer() -> None:
    """On x1 approaching B: stay on to C, then Y home. The bus leg isn't held to min_ride."""
    tt = replan_timetable()
    k = tt.trips[0].stop_ids.index("B")
    origin = rp.Origin("B", T0 + 10 * MIN, trip_index=0, stop_index=k)
    result = rp.plan_rides(tt, origin, tt.stops["A"], options(0, min_ride_s=30 * MIN), end_by=T0 + 45 * MIN)
    plan = result.plans[0]
    assert plan.on_bus and [leg.trip_id for leg in plan.legs] == ["x1", "y1"]
    assert plan.legs[0].board_stop.stop_id == "B"
    assert "stay on" in rp.format_plan(plan)


def test_replan_prefers_riding_over_going_straight_home() -> None:
    """At C at 0:30 with the end at 1:15: riding Q round (0:32-0:53) and then y2 home
    beats waiting 25 min for y2."""
    tt = replan_timetable()
    origin = rp.Origin("C", T0 + 30 * MIN)
    result = rp.plan_rides(tt, origin, tt.stops["A"], options(0), end_by=T0 + 75 * MIN)
    plan = result.plans[0]
    assert [leg.trip_id for leg in plan.legs] == ["q1", "y2"]
    assert plan.end == T0 + 75 * MIN


def test_replan_infeasible_gives_the_earliest_return() -> None:
    tt = replan_timetable()
    end_by = T0 + 40 * MIN  # y1 is gone by 0:30; y2 gets home at 1:15
    result = rp.plan_rides(tt, rp.Origin("C", T0 + 30 * MIN), tt.stops["A"], options(0), end_by=end_by)
    assert result.earliest_return == T0 + 75 * MIN
    assert any("earliest" in p for p in result.problems)
    plan = result.plans[0]
    assert plan.end == T0 + 75 * MIN
    assert "LATE" in rp.format_plan(plan)


def test_delay_trip_shifts_the_rest_of_the_bus() -> None:
    tt = replan_timetable()
    late = rp.delay_trip(tt, 0, 1, T0 + 14 * MIN)  # at B 4 min late
    assert late.trips[0].arrivals[0] == T0
    assert late.trips[0].arrivals[2] == T0 + 24 * MIN
    assert rp.delay_trip(tt, 0, 1, T0 + 5 * MIN) is tt  # early: unchanged


def test_saved_plan_round_trip_and_ridden_legs() -> None:
    tt = replan_timetable()
    result = rp.plan_rides(tt, rp.Origin("A", T0), tt.stops["A"], options(45))
    data = json.loads(json.dumps(rp.saved_plan_json(date(2026, 11, 16), tt.stops["A"], T0, 45 * MIN,
                                                    result.plans)))
    saved = rp.load_saved_plan(data)
    assert saved.return_stop_id == "A" and saved.end == T0 + 45 * MIN and saved.date == date(2026, 11, 16)
    # At 0:15, half way along x1 (A at 0:00, B at 0:10, C at 0:20): only A-B is ridden.
    assert rp.ridden_legs(tt, saved.legs, T0 + 15 * MIN) == [(0, 0, 1)]
    assert rp.ridden_legs(tt, saved.legs, T0 + 60 * MIN) == [(0, 0, 2), (1, 0, 4)]
    with pytest.raises(ValueError):
        rp.load_saved_plan(data, choice=9)


def test_current_trip_finds_the_bus() -> None:
    tt = replan_timetable()
    assert rp.current_trip(tt, "Y", "D", T0 + 58 * MIN) == (2, 1)
    assert rp.current_trip(tt, "Y", "D", T0 + 45 * MIN, prefer=["y1"]) == (1, 1)
    with pytest.raises(rp.TripNotFound):
        rp.current_trip(tt, "Z", "D", T0)


def update(trip_id: str, *stops_: tuple[int, str, int | None, int | None]) -> TripUpdateRecord:
    return TripUpdateRecord(
        trip_id=trip_id, route_id=None, vehicle_id="1", update_ts=None, schedule_relationship=None,
        modifications_id=None, delay=None, start_date=None,
        stops=tuple(StopTimeRecord(seq, sid, arr, dep, None, None, None, None, None) for seq, sid, arr, dep in stops_),
    )


def test_apply_live_predictions() -> None:
    tt = replan_timetable()
    y1 = tt.trips[1]  # C 0:25, D 0:30, E 0:35, F 0:40, A 0:45
    late = int(T0 + 33 * MIN)
    live, changed = rp.apply_live(tt, [update("y1", (2, "D", late, late)), update("nope", (1, "C", 1, 1))],
                                  T0 + 30 * MIN)
    assert changed == 1
    trip = live.trips[1]
    assert trip.arrivals[0] == y1.arrivals[0]  # passed: unchanged
    assert trip.arrivals[1] == late
    assert trip.arrivals[4] == y1.arrivals[4] + 3 * MIN  # the delay carried on
    # A replan from D at 0:31 now still catches y1 home, 3 min late.
    origin = rp.Origin("D", T0 + 31 * MIN)
    plan = rp.plan_rides(live, origin, live.stops["A"], options(0, min_ride_s=0), end_by=T0 + 45 * MIN).plans[0]
    assert plan.legs[0].trip_id == "y1" and plan.end == T0 + 48 * MIN


def test_fetch_trip_updates_with_a_mocked_feed() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=fixture_bytes("trips.pb"))

    updates = rp.fetch_trip_updates(httpx.MockTransport(handler))
    assert updates and all(isinstance(u, TripUpdateRecord) for u in updates)
    assert str(seen[0].url) == TRIPS_URL and "aaata-gtfs" in seen[0].headers["user-agent"]

    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"ERROR: no connectivity to BusTime server!")

    with pytest.raises(Exception):
        rp.fetch_trip_updates(httpx.MockTransport(failing))


# --- stops and the static fixture --------------------------------------------------------


def test_resolve_stop() -> None:
    s = {
        "551": rp.Stop("551", "348", "NB Main + Liberty", 0, 0, ("4",)),
        "348": rp.Stop("348", "120", "SB Main + Liberty", 0, 0, ("22",)),
        "9": rp.Stop("9", "777", "Plymouth + Nixon", 0, 0, ("22", "65")),
    }
    assert rp.resolve_stop(s, "551").stop_id == "551"
    assert rp.resolve_stop(s, "777").stop_id == "9"  # by code
    assert rp.resolve_stop(s, "nixon").stop_id == "9"  # by name, any case
    assert rp.resolve_stop(s, "NB main liberty").stop_id == "551"
    with pytest.raises(rp.AmbiguousStop) as e:
        rp.resolve_stop(s, "348")  # one stop's id and another's code
    assert {c.stop_id for c in e.value.candidates} == {"551", "348"}
    assert rp.resolve_stop(s, "id:348").stop_id == "348"
    assert rp.resolve_stop(s, "code:348").stop_id == "551"
    assert rp.resolve_stop(s, "348", route="22").stop_id == "348"
    with pytest.raises(rp.AmbiguousStop):
        rp.resolve_stop(s, "main + liberty")
    with pytest.raises(rp.StopNotFound):
        rp.resolve_stop(s, "Packard")


def test_fixture_trips_past_midnight(static: StaticGtfs) -> None:
    runs, routes, version = rp.trip_runs(static, ["20261026"], -1e18, 1e18)
    assert version and {"4", "22"} <= set(routes)
    late = [r for r in runs if r.end > schedule_ts("20261026", 24 * 3600)]
    assert late
    for r in late:
        # Schedule times past 24:00 fall on the next calendar day, local time.
        assert datetime.fromtimestamp(r.end, LOCAL_TZ).date() == date(2026, 10, 27)
        assert r.service_date == "20261026"
    assert rp.local_start(date(2026, 10, 26), "24:30") == datetime(2026, 10, 27, 0, 30, tzinfo=LOCAL_TZ).timestamp()
    # A plan just before midnight runs on the previous day's trips.
    tt = rp.load_timetable(static, date(2026, 10, 27), rp.local_start(date(2026, 10, 26), "23:00"),
                           rp.local_start(date(2026, 10, 27), "01:00"))
    assert any(t.service_date == "20261026" and t.end > rp.local_start(date(2026, 10, 27), "00:00")
               for t in tt.trips)


def test_fixture_loop_on_route_22(static: StaticGtfs) -> None:
    """Route 22 from downtown (SB Fifth Av + Washington (3)) runs out to Bonisteel + Murfin and
    the same bus comes back to the Blake Transit Center end stop, 95 ft from the start."""
    day = date(2026, 10, 26)
    start = rp.local_start(day, "09:00")
    stop = rp.resolve_stop(rp.all_stops(static, day), "code:2271")
    assert stop.stop_id == "1596" and "22" in stop.routes
    tt = rp.load_timetable(static, day, start - 3600, start + 3 * 3600, max_walk_ft=500)
    result = rp.plan_rides(tt, rp.Origin(stop.stop_id, start), tt.stops[stop.stop_id], options(72))
    assert result.plans, result.problems
    plan = result.plans[0]
    assert plan.legs[0].board_stop.stop_id == "1596"
    assert {leg.route_name for leg in plan.legs} == {"22"}
    assert all(t.stay_on or t.wait_s >= 120 for t in plan.transfers)
    assert plan.final_walk_ft < 500
    assert abs(plan.elapsed_s - 72 * MIN) <= 0.15 * 72 * MIN
    # The scheduled times are the stop_times'.
    leg = plan.legs[0]
    st = static.stop_times(leg.version, leg.trip_id)
    assert leg.depart == schedule_ts(leg.service_date, st[leg.board_index].departure_s or 0)
    assert leg.arrive == schedule_ts(leg.service_date, st[leg.alight_index].arrival_s or 0)


def test_plan_ride_script_plan_then_replan(tmp_path: Path) -> None:
    """`scripts/plan_ride.py` end to end on the fixture: plan (saving the plan), then replan
    from a route 22 bus using the saved plan for the return stop and end time."""
    data = tmp_path / "data"
    data.mkdir()
    session = db.open_db(db_path(data))
    load_static_file(session, STATIC_ZIP, data)
    session.close()
    script = Path(__file__).parent.parent / "scripts" / "plan_ride.py"

    def run_script(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(script), *args, "--data-path", str(data)],
                              capture_output=True, text=True, timeout=120)

    res = run_script("-d", "2026-10-26", "-t", "09:00", "-s", "code:2271", "-l", "72m", "--map",
                     str(tmp_path / "map.html"))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Route 22" in res.stdout and "1 Hz" in res.stdout and "AAATA/TheRide" in res.stdout
    saved = json.loads((data / "ride_plan.json").read_text())
    assert saved["return_to"] == "1596" and saved["plans"]
    assert "AAATA/TheRide" in (tmp_path / "map.html").read_text()

    res = run_script("replan", "-r", "22", "-a", "code:1350", "-n", "09:22", "--json")
    assert res.returncode == 0, res.stdout + res.stderr
    out = json.loads(res.stdout)
    assert out["return_to"] == "1596" and out["plans"]
    assert out["plans"][0]["on_bus"] and out["plans"][0]["legs"][0]["route"] == "22"

    res = run_script("-d", "2026-10-26", "-t", "09:00", "-s", "Fifth")
    assert res.returncode == 2 and "id:" in res.stderr  # ambiguous: the candidates are listed
