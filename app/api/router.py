"""Central API route registration."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.routes import example, health, models

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(models.router)
api_router.include_router(example.router)
