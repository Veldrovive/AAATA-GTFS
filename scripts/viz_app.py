"""Serve the bus position model visualiser (API + built frontend).

    uv run scripts/viz_app.py --models-dir path/to/runs \
        --model e5=path/to/e5_real --model seed0=path/to/seed0/params.npz,seed=0

Binds to 127.0.0.1; from another machine, forward the port over SSH
(`ssh -L 8050:localhost:8050 host`) and open http://localhost:8050.
Needs the `model` and `viz` extras and the frontend built (`cd web && npm ci && npm run build`).
"""

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from aaata_gtfs.config import DATA_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-path", type=Path, default=DATA_PATH,
                        help=f"Data directory, for real shapes and trips (opened read-only; default: {DATA_PATH})")
    parser.add_argument("--models-dir", type=Path, action="append", default=[],
                        help="Scan this directory (two levels) for run directories with params.npz + summary.json")
    parser.add_argument("--model", action="append", default=[], metavar="NAME=PATH[,KEY=VALUE...]",
                        help="A run directory or params.npz; options shape=, seed=, length_mi=, sigma_ft=")
    parser.add_argument("--host", default="127.0.0.1", help="Address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Port (default: 8050)")
    parser.add_argument("--threads", type=int, default=2, help="torch threads per computation (default: 2)")
    parser.add_argument("--web-dist", type=Path, help="The built frontend (default: web/dist in the repository)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    try:
        import uvicorn

        from aaata_gtfs.vizapp.app import WEB_DIST, create_app
        from aaata_gtfs.vizapp.limits import LIMITS
        from aaata_gtfs.vizapp.registry import parse_model_arg, scan, sources_for
    except ImportError as e:
        sys.exit(f"{e}: install the extras with `uv sync --extra model --extra viz`")

    sources = []
    for d in args.models_dir:
        sources.extend(scan(d))
    for spec in args.model:
        try:
            name, path, options = parse_model_arg(spec)
            sources.extend(sources_for(name, path, options))
        except ValueError as e:
            sys.exit(str(e))
    if not sources:
        sys.exit("no models: give --models-dir or --model")
    for s in sources:
        logging.info("model %s: %s (%s)", s.id, s.description, s.params_path)
    app = create_app(args.data_path, sources, args.web_dist or WEB_DIST, replace(LIMITS, threads=args.threads))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
