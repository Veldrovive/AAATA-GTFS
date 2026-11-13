"""Which models the app offers, and building them (cached).

A model is a layout plus a `params.npz`. Sources:

- `--models-dir DIR`: every directory under `DIR` (up to two levels down)
  holding a `params.npz` with a `summary.json` from `scripts/particle_study.py`;
  its `args.command` says whether it's a simulation-study route (`recovery`:
  seed, route length and noise from `args`), a real shape (`real`: the
  shape from `layout`) or a network fit (`network`: one model per shape in
  its `shapes`, each with its own `shapes/<id>/params.npz` and the layout it
  was fitted on, `layout.json`, named `<run> · route <r> · <shape id>`).
- `--model NAME=PATH[,KEY=VALUE...]`: one run directory or `params.npz`;
  options override or replace the summary: `shape=` (a real shape id or
  `static:<version>:<shape_id>`), `seed=`, `length_mi=`, `sigma_ft=`.

A simulation-study run that saved its true parameters is offered twice: as
fitted and as the truth (`<name> · truth`).
"""

import json
import logging
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from aaata_gtfs.vizapp import adapter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSource:
    id: str
    name: str
    params_path: Path
    kind: Literal["synthetic", "real"]
    which: Literal["fitted", "true"] = "fitted"
    seed: int = 0
    length_mi: float = 2.0
    sigma_ft: float = 20.0
    shape_key: str | None = None
    description: str = ""
    #: A network fit's shape: the layout it was fitted on (`layout.json`), its route and whole stop list.
    layout_path: Path | None = None
    route_id: str | None = None
    stop_ids: tuple[str, ...] = ()


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "model"


def parse_model_arg(value: str) -> tuple[str, Path, dict[str, str]]:
    """`NAME=PATH[,KEY=VALUE...]`."""
    if "=" not in value:
        raise ValueError(f"--model {value!r}: expected NAME=PATH[,KEY=VALUE...]")
    name, rest = value.split("=", 1)
    path, *opts = rest.split(",")
    options = {}
    for o in opts:
        if "=" not in o:
            raise ValueError(f"--model {value!r}: option {o!r} isn't KEY=VALUE")
        k, v = o.split("=", 1)
        options[k.strip()] = v.strip()
    return name.strip(), Path(path).expanduser(), options


def sources_for(name: str, path: Path, options: dict[str, str] | None = None) -> list[ModelSource]:
    """The model(s) a run directory or params file provides."""
    options = options or {}
    params = path / "params.npz" if path.is_dir() else path
    if not params.exists():
        raise ValueError(f"{name}: no {params}")
    summary_path = params.parent / "summary.json"
    summary: dict[str, object] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
        except (OSError, ValueError) as e:
            log.warning("%s: unreadable summary.json: %s", name, e)
    args = summary.get("args")
    args = args if isinstance(args, dict) else {}
    command = args.get("command")
    sid = _slug(name)

    if command == "network" and "shape" not in options:
        return network_sources(name, params.parent, summary)
    if "shape" in options or command == "real":
        shape = options.get("shape") or summary.get("layout")
        if not isinstance(shape, str):
            raise ValueError(f"{name}: a real model needs shape= (no layout in summary.json)")
        desc = f"real shape {shape.split(':')[-1]}"
        return [ModelSource(sid, name, params, "real", shape_key=shape, description=desc)]
    if "seed" in options or command == "recovery":
        def num(key: str, default: str) -> str:
            v = options.get(key, args.get(key, default))
            return default if v in (None, "None") else str(v)

        seed, length, sigma = int(num("seed", "0")), float(num("length_mi", "2.0")), float(num("sigma_ft", "20.0"))
        desc = f"synthetic route, seed {seed}, {length:g} mi"
        out = [ModelSource(sid, name, params, "synthetic", "fitted", seed, length, sigma, description=desc + ", fitted")]
        if adapter.has_params(params, "true"):
            out.append(ModelSource(f"{sid}@truth", f"{name} · truth", params, "synthetic", "true", seed, length, sigma,
                                   description=desc + ", true parameters"))
        if not adapter.has_params(params, "fitted"):
            out = out[1:]
        return out
    raise ValueError(f"{name}: can't tell its layout; give shape= or seed= (no usable summary.json)")


def network_sources(name: str, root: Path, summary: dict[str, object]) -> list[ModelSource]:
    """One model per shape of a `particle_study.py network` run."""
    shapes = summary.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        raise ValueError(f"{name}: a network run without shapes in summary.json (did it finish?)")
    out = []
    for sh in shapes:
        if not isinstance(sh, dict):
            continue
        shape_id, route = str(sh.get("shape_id")), str(sh.get("route_id"))
        label = f"{name} · route {route} · {shape_id}"
        out.append(ModelSource(
            _slug(f"{name}-{shape_id}"), label, root / str(sh["params"]), "real", shape_key=str(sh["key"]),
            description=f"network fit, route {route}, shape {shape_id} (shared {float(sh.get('shared_fraction', 0)):.0%})",
            layout_path=root / str(sh["layout"]), route_id=route,
            stop_ids=tuple(str(x) for x in sh.get("stop_ids", ()))))
    return out


def scan(root: Path, max_depth: int = 2) -> list[ModelSource]:
    """Run directories under `root` with a params.npz and a summary.json."""
    out: list[ModelSource] = []
    if not root.is_dir():
        log.warning("models dir %s doesn't exist", root)
        return out
    candidates = [root] + [p for p in sorted(root.glob("*")) if p.is_dir()]
    if max_depth >= 2:
        candidates += [p for p in sorted(root.glob("*/*")) if p.is_dir()]
    for d in candidates:
        if not ((d / "params.npz").exists() and (d / "summary.json").exists()):
            continue
        rel = d.relative_to(root)
        name = f"{root.name}/{rel}" if str(rel) != "." else root.name
        try:
            out.extend(sources_for(name, d))
        except ValueError as e:
            log.info("skipping %s", e)
    return out


@dataclass
class ModelRegistry:
    """Model sources and their built `ModelData`, cached (errors too)."""

    data_path: Path
    sources: dict[str, ModelSource] = field(default_factory=dict)
    _built: dict[str, adapter.ModelData | str] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, sources: list[ModelSource]) -> None:
        for s in sources:
            sid, i = s.id, 2
            while sid in self.sources:
                sid, i = f"{s.id}-{i}", i + 1
            self.sources[sid] = replace(s, id=sid)

    def get(self, model_id: str) -> adapter.ModelData:
        """The built model; raises KeyError (unknown) or `adapter.ModelError`."""
        source = self.sources[model_id]
        with self._lock:
            built = self._built.get(model_id)
            if built is None:
                try:
                    built = self._build(source)
                except (adapter.ModelError, ValueError, OSError, KeyError) as e:
                    log.warning("model %s: %s", model_id, e)
                    built = f"{type(e).__name__}: {e}"
                self._built[model_id] = built
        if isinstance(built, str):
            raise adapter.ModelError(built)
        return built

    def status(self, model_id: str) -> str | None:
        """The build error, if it was built and failed."""
        built = self._built.get(model_id)
        return built if isinstance(built, str) else None

    def _build(self, s: ModelSource) -> adapter.ModelData:
        if s.kind == "synthetic":
            return adapter.synthetic_model(s.seed, s.length_mi, s.sigma_ft, s.params_path, s.which)
        if s.shape_key is None:
            raise adapter.ModelError("no shape")
        if s.layout_path is not None:
            return adapter.network_model(self.data_path, s.shape_key, s.params_path, s.layout_path, s.stop_ids)
        return adapter.real_model(self.data_path, s.shape_key, s.params_path)
