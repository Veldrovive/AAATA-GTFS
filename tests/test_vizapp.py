"""The visualiser's API on a tiny synthetic model (FastAPI's TestClient)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jax")

from fastapi.testclient import TestClient  # noqa: E402

from aaata_gtfs.config import THERIDE_CREDIT  # noqa: E402
from aaata_gtfs.vizapp.app import create_app  # noqa: E402
from aaata_gtfs.vizapp.binpack import pack, unpack  # noqa: E402
from aaata_gtfs.vizapp.limits import LIMITS  # noqa: E402
from aaata_gtfs.vizapp.registry import parse_model_arg, scan, sources_for  # noqa: E402

LENGTH_MI = 0.5


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run directory as `particle_study.py recovery` writes it, for a 0.5 mi route."""
    from aaata_gtfs.model.particle.params import uninformed_params
    from aaata_gtfs.model.particle.study import study_setup

    study, _ = study_setup(0, LENGTH_MI)
    d = tmp_path_factory.mktemp("runs") / "tiny"
    d.mkdir()
    fitted = uninformed_params(study.layout)
    arrays: dict[str, Any] = {f"fitted_{k}": v for k, v in fitted.as_dict().items()}
    arrays.update({f"true_{k}": v for k, v in study.truth.as_dict().items()})
    np.savez(d / "params.npz", **arrays)
    args = {"command": "recovery", "seed": "0", "length_mi": str(LENGTH_MI), "sigma_ft": "20.0"}
    (d / "summary.json").write_text(json.dumps({"args": args}))
    return d


@pytest.fixture(scope="module")
def client(run_dir: Path) -> TestClient:
    return TestClient(create_app(Path("/nonexistent"), sources_for("tiny", run_dir), web_dist=None))


def get_pack(response) -> tuple[dict, dict[str, np.ndarray]]:  # noqa: ANN001
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/x-vizpack"
    return unpack(response.content)


def test_binpack_round_trip() -> None:
    arrays = {"a": np.arange(5, dtype=np.float32), "b": np.ones((2, 3), dtype=np.uint8),
               "c": np.array([7, 9], dtype=np.uint16)}
    meta, back = unpack(pack({"x": 1}, arrays))
    assert meta == {"x": 1}
    for k, v in arrays.items():
        assert back[k].dtype == v.dtype and np.array_equal(back[k], v)


def test_sources(run_dir: Path, tmp_path: Path) -> None:
    found = scan(run_dir.parent)
    assert [s.id for s in found] == [f"{run_dir.parent.name}-tiny", f"{run_dir.parent.name}-tiny@truth"]
    name, path, opts = parse_model_arg(f"x={run_dir / 'params.npz'},seed=0,length_mi=0.5")
    assert (name, path, opts) == ("x", run_dir / "params.npz", {"seed": "0", "length_mi": "0.5"})
    real = sources_for("r", run_dir, {"shape": "shp-4-55"})
    assert real[0].kind == "real" and real[0].shape_key == "shp-4-55"
    with pytest.raises(ValueError):
        sources_for("none", tmp_path)


def test_network_run_sources(tmp_path: Path) -> None:
    """A `particle_study.py network` run offers one model per shape, with its layout file and stop list."""
    root = tmp_path / "E0xx" / "net"
    shapes = []
    for sid, route in (("shp-4-55", "4"), ("shp-104-52", "104")):
        (root / "shapes" / sid).mkdir(parents=True)
        np.savez(root / "shapes" / sid / "params.npz", fitted_seg_mu=np.zeros(2))
        (root / "shapes" / sid / "layout.json").write_text("{}")
        shapes.append({"key": f"static:v:{sid}", "shape_id": sid, "route_id": route, "stop_ids": ["a", "b"],
                       "shared_fraction": 0.9, "params": f"shapes/{sid}/params.npz",
                       "layout": f"shapes/{sid}/layout.json"})
    np.savez(root / "params.npz", fitted_seg_mu=np.zeros(3))
    (root / "summary.json").write_text(json.dumps({"args": {"command": "network"}, "shapes": shapes}))
    found = scan(tmp_path / "E0xx")
    assert [s.name for s in found] == ["E0xx/net · route 4 · shp-4-55", "E0xx/net · route 104 · shp-104-52"]
    assert all(s.kind == "real" and s.layout_path is not None and s.layout_path.exists() for s in found)
    assert found[1].shape_key == "static:v:shp-104-52" and found[1].stop_ids == ("a", "b")
    assert found[0].params_path == root / "shapes" / "shp-4-55" / "params.npz"


def test_meta_and_models(client: TestClient) -> None:
    meta = client.get("/api/meta").json()
    assert THERIDE_CREDIT in meta["credits"]
    assert any("OpenStreetMap" in c for c in meta["credits"])
    assert meta["display_modes"][0] == "moving"
    models = client.get("/api/models").json()
    assert [m["id"] for m in models] == ["tiny", "tiny@truth"]
    d = client.get("/api/models/tiny").json()
    assert d["length_ft"] == pytest.approx(LENGTH_MI * 5280)
    assert d["geometry"] is None and d["data_range"] is None
    dists = [e["dist_ft"] for e in d["elements"]]
    assert dists == sorted(dists) and all(0 <= x <= d["length_ft"] for x in dists)
    n_stops = sum(e["kind"] == "stop" for e in d["elements"])
    assert len(d["params"]["stops"]["p_hold"]) == n_stops == len(d["nominal_departures_s"])
    assert client.get("/api/models/nope").status_code == 404


@pytest.mark.parametrize("mode", ["moving", "light", "dwell"])
def test_simulate(client: TestClient, mode: str) -> None:
    d = client.get("/api/models/tiny").json()
    length = d["length_ft"]
    n, horizon = 200, 120
    meta, a = get_pack(client.post("/api/simulate", json={
        "model_id": "tiny", "start_ft": 600, "start_mode": mode, "n": n, "horizon_s": horizon, "seed": 1,
    }))
    assert meta["engine"] == ("exact" if mode == "moving" else "vectorised")
    assert meta["seconds"] >= 0 and meta["n"] == n and meta["horizon_s"] == horizon
    frames = meta["n_frames"]
    assert a["x"].shape == (frames, n) and a["mode"].shape == (frames, n)
    x = a["x"].astype(float) * meta["ft_per_unit"]
    assert x.min() >= 0 and x.max() <= length + 1e-6  # within the route
    assert (np.diff(x, axis=0) >= -1e-6 * length).all()  # buses don't go backwards
    assert a["mode"].max() < len(client.get("/api/meta").json()["display_modes"])
    assert a["density"].shape == (horizon + 1, LIMITS.n_bins) and a["density_max"].shape == (horizon + 1,)
    q = a["quantiles"]
    assert q.shape == (horizon + 1, 5) and (np.diff(q, axis=1) >= 0).all()
    assert a["reached"].shape == a["departed"].shape == (n_stops(d), horizon + 1)
    assert (a["departed"] <= a["reached"]).all()
    if mode == "light":
        lights = [e["dist_ft"] for e in d["elements"] if e["kind"] == "light"]
        nearest = min(lights, key=lambda v: abs(v - 600))
        assert (x[0] <= nearest + 1e-6).all() and (a["mode"][0] == 2).all()  # waiting at (short of) the light


def n_stops(detail: dict) -> int:
    return sum(e["kind"] == "stop" for e in detail["elements"])


def test_simulate_caps_and_errors(client: TestClient) -> None:
    base = {"model_id": "tiny", "start_ft": 100}
    assert client.post("/api/simulate", json={**base, "n": LIMITS.max_particles + 1}).status_code == 422
    assert client.post("/api/simulate", json={**base, "horizon_s": LIMITS.max_horizon_s + 1}).status_code == 422
    assert client.post("/api/simulate", json={**base, "start_ft": 1e7}).status_code == 400
    r = client.post("/api/simulate", json={**base, "start_mode": "light", "engine": "exact", "n": 5, "horizon_s": 5})
    assert r.status_code == 400


def test_schedule_steps(client: TestClient) -> None:
    d = client.get("/api/models/tiny").json()
    meta, _ = get_pack(client.post("/api/simulate", json={
        "model_id": "tiny", "start_ft": 0, "n": 5, "horizon_s": 10, "schedule": {"kind": "nominal", "slack": 1.0},
    }))
    nominal = np.array(d["nominal_departures_s"])
    assert meta["start_clock"] == pytest.approx(0.0)
    assert meta["sched_steps"] == np.ceil(nominal).astype(int).tolist()
    meta, _ = get_pack(client.post("/api/simulate", json={
        "model_id": "tiny", "start_ft": 0, "n": 5, "horizon_s": 10, "schedule": {"kind": "none"},
    }))
    assert set(meta["sched_steps"]) == {-1}


def test_trips_filter_forecast_smooth(client: TestClient) -> None:
    trips = client.get("/api/models/tiny/trips/simulated?count=2").json()["trips"]
    assert [t["key"] for t in trips] == ["sim:0", "sim:1"]
    trip = client.get("/api/models/tiny/trip", params={"key": "sim:0"}).json()
    assert trip["steps"][0] == 0 and len(trip["steps"]) == len(trip["dist_ft"]) == trip["n_pings"]
    assert len(trip["true_dist_ft"]) > trip["steps"][-1]

    meta, a = get_pack(client.post("/api/filter", json={"model_id": "tiny", "trip_key": "sim:0", "n": 200}))
    steps = meta["n_steps"] + 1
    p = len(meta["pings"])
    assert p == trip["n_pings"] and meta["n_steps"] == trip["steps"][-1]
    assert a["density"].shape == (steps, LIMITS.n_bins) and a["quantiles"].shape == (steps, 5)
    assert a["mode_frac"].shape == (steps, 6) and np.allclose(a["mode_frac"].sum(1), 1, atol=1e-4)
    assert a["prior_x"].shape == a["post_x"].shape == (p, 200)
    ess = [pm["ess"] for pm in meta["pings"][1:]]
    assert meta["pings"][0]["ess"] is None and all(0 < e <= 1 for e in ess)
    assert np.isfinite(meta["log_lik"])
    assert meta["log_lik"] == pytest.approx(sum(pm["log_lik_inc"] for pm in meta["pings"][1:]))

    fmeta, f = get_pack(client.post(f"/api/filter/{meta['run_id']}/forecast", json={"ping_index": 1, "horizon_s": 60}))
    assert fmeta["origin_step"] == meta["pings"][1]["step"]
    assert f["quantiles"].shape == (61, 5) and f["density"].shape == (61, LIMITS.n_bins)
    assert client.post("/api/filter/expired/forecast", json={"ping_index": 0}).status_code == 404

    smeta, s = get_pack(client.post("/api/smooth", json={"model_id": "tiny", "trip_key": "sim:0", "n": 20, "m": 2}))
    assert s["paths"].shape == (smeta["m"], steps) and smeta["m"] == 2
    assert client.post("/api/filter", json={"model_id": "tiny", "trip_key": "real:x", "n": 50}).status_code == 404
    assert client.post("/api/filter", json={"model_id": "tiny", "trip_key": "sim:0",
                                            "n": LIMITS.max_filter_particles + 1}).status_code == 422
