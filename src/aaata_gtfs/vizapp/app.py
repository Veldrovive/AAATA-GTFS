"""The app factory."""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from aaata_gtfs.vizapp.limits import LIMITS, Limits
from aaata_gtfs.vizapp.registry import ModelRegistry, ModelSource
from aaata_gtfs.vizapp.routers import ROUTERS
from aaata_gtfs.vizapp.state import AppState

log = logging.getLogger(__name__)

#: Where `npm run build` puts the frontend.
WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


def create_app(data_path: Path, sources: list[ModelSource], web_dist: Path | None = WEB_DIST,
               limits: Limits = LIMITS) -> FastAPI:
    """The API, plus the built frontend from `web_dist` if it exists."""
    registry = ModelRegistry(data_path)
    registry.add(sources)
    app = FastAPI(title="Bus position model visualiser", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.viz = AppState(data_path, registry, limits)
    app.add_middleware(GZipMiddleware, minimum_size=2048)
    for router in ROUTERS:
        app.include_router(router)

    if web_dist is not None and (web_dist / "index.html").exists():
        root = web_dist.resolve()
        index = root / "index.html"
        if (root / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False, response_model=None)
        def frontend(path: str) -> FileResponse | JSONResponse:
            if path.startswith("api/"):
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            target = (root / path).resolve()
            if path and target.is_file() and root in target.parents:
                return FileResponse(target)
            return FileResponse(index)
    else:
        log.warning("no built frontend at %s; run `npm ci && npm run build` in web/ (the API still works)", web_dist)
    return app
