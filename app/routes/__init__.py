from __future__ import annotations

from app.routes.cover import router as cover_router
from app.routes.jobs import router as jobs_router
from app.routes.text import router as text_router

__all__ = ["cover_router", "jobs_router", "text_router"]
