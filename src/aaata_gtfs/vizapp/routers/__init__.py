"""The API's routers, one per feature. To add one, write a module with a
`router` (an `APIRouter` under `/api`) and list it in `ROUTERS`."""

from fastapi import APIRouter

from aaata_gtfs.vizapp.routers import filter, meta, models, simulate, trips

ROUTERS: list[APIRouter] = [meta.router, models.router, trips.router, simulate.router, filter.router]
