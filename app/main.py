from __future__ import annotations

import hmac

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import (
    STATIC_DIR,
    get_allow_remote_hosts,
    get_app_access_token,
    get_env_ai_config,
    get_env_api_key,
    get_public_model_presets,
    get_text_translation_max_words,
)
from app.parsers import SUPPORTED_EXTENSIONS
from app.routes import cover_router, jobs_router, text_router
from app.storage import JobStorage
from app.translator import GENRE_LABELS, SOURCE_LANG_LABELS
from app.worker import TranslationWorkerManager

app = FastAPI(title="Dịch Truyện convert")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_LOOPBACK_CLIENT_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _attach_security_headers(response: Response) -> Response:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; "
        "frame-src 'self' blob:; img-src 'self' data: blob:; connect-src 'self'; "
        "object-src 'none'; base-uri 'self'; form-action 'self'",
    )
    return response


@app.middleware("http")
async def security_and_access_middleware(request: Request, call_next):
    """Enforce loopback-only / token-authenticated remote access and attach security headers."""
    client_host = (request.client.host if request.client else "").strip().lower()
    if client_host not in _LOOPBACK_CLIENT_HOSTS:
        token = get_app_access_token()
        if token:
            auth_header = (request.headers.get("authorization") or "").strip()
            bearer_token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
            supplied = (request.headers.get("x-api-token") or bearer_token).strip()
            if not supplied or not hmac.compare_digest(supplied, token):
                return _attach_security_headers(
                    JSONResponse(
                        status_code=401,
                        content={
                            "detail": "Truy cập từ xa yêu cầu mã xác thực hợp lệ (Authorization: Bearer <APP_ACCESS_TOKEN> hoặc X-API-Token)."
                        },
                    )
                )
        elif not get_allow_remote_hosts():
            return _attach_security_headers(
                JSONResponse(
                    status_code=403,
                    content={
                        "detail": "Từ chối truy cập từ xa. Ứng dụng mặc định chỉ cho phép kết nối nội bộ (127.0.0.1). Hãy cấu hình APP_ACCESS_TOKEN hoặc ALLOW_REMOTE_HOSTS=true trong .env."
                    },
                )
            )
    response = await call_next(request)
    return _attach_security_headers(response)


storage = JobStorage()
storage.recover_stale_running_jobs()
worker_manager = TranslationWorkerManager(storage)


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/defaults")
def get_defaults():
    return {
        "models": get_public_model_presets(env_ai_config=get_env_ai_config()),
        "source_languages": [{"id": k, "label": v} for k, v in SOURCE_LANG_LABELS.items()],
        "genres": [{"id": k, "label": v} for k, v in GENRE_LABELS.items()],
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "text_max_words": get_text_translation_max_words(),
    }


app.include_router(text_router)
app.include_router(jobs_router)
app.include_router(cover_router)
