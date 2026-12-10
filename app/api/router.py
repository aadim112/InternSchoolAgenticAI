"""Central API route registration."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.routes import custom, evaluate, health, models, task_creating

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(models.router)
api_router.include_router(evaluate.router)
api_router.include_router(task_creating.router)
api_router.include_router(custom.router)
