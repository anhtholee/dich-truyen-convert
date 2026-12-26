from __future__ import annotations

import hmac
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import (
    STATIC_DIR,
    UPLOAD_DIR,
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
_ALLOWED_LOOPBACK_HOST_NAMES = {"127.0.0.1", "localhost", "::1", "testserver", "testclient"}
_MUTATING_HTTP_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def _parse_host_and_port(raw_host: str, scheme: str = "http") -> tuple[str, int]:
    clean = (raw_host or "").strip()
    if not clean:
        return "", 0
    try:
        parsed = urlparse(f"{scheme}://{clean}")
        host = (parsed.hostname or "").strip().lower()
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
        return host, port
    except ValueError:
        return "", 0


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
    """Enforce loopback-only / token-authenticated access, DNS rebinding & CSRF guards, and security headers."""
    client_host = (request.client.host if request.client else "").strip().lower()
    token = get_app_access_token()
    auth_header = (request.headers.get("authorization") or "").strip()
    bearer_token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
    supplied = (request.headers.get("x-api-token") or bearer_token).strip()
    token_authenticated = bool(token and supplied and hmac.compare_digest(supplied, token))

    if client_host not in _LOOPBACK_CLIENT_HOSTS:
        if token:
            if not token_authenticated:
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
    elif not get_allow_remote_hosts() and not token_authenticated:
        raw_host = request.headers.get("host") or ""
        req_host, _ = _parse_host_and_port(raw_host, request.url.scheme or "http")
        if raw_host.strip() and req_host not in _ALLOWED_LOOPBACK_HOST_NAMES:
            return _attach_security_headers(
                JSONResponse(
                    status_code=403,
                    content={"detail": "Từ chối yêu cầu: Host header không hợp lệ (chặn DNS rebinding)."},
                )
            )

    if request.method.upper() in _MUTATING_HTTP_METHODS and not token_authenticated:
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            return _attach_security_headers(
                JSONResponse(
                    status_code=403,
                    content={"detail": "Từ chối yêu cầu cross-site (CSRF)."},
                )
            )
        origin = (request.headers.get("origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                return _attach_security_headers(
                    JSONResponse(
                        status_code=403,
                        content={"detail": "Từ chối yêu cầu cross-origin không khớp máy chủ (CSRF)."},
                    )
                )
            try:
                parsed_origin = urlparse(origin)
                o_scheme = (parsed_origin.scheme or "http").lower()
                o_host = (parsed_origin.hostname or "").strip().lower()
                o_port = parsed_origin.port if parsed_origin.port is not None else (443 if o_scheme == "https" else 80)
            except ValueError:
                o_host, o_port = "", 0
            r_scheme = (request.url.scheme or "http").lower()
            r_host, r_port = _parse_host_and_port(request.headers.get("host") or "", r_scheme)
            if not o_host or o_host != r_host or o_port != r_port:
                return _attach_security_headers(
                    JSONResponse(
                        status_code=403,
                        content={"detail": "Từ chối yêu cầu cross-origin không khớp máy chủ (CSRF)."},
                    )
                )

    response = await call_next(request)
    return _attach_security_headers(response)


def _sweep_stale_uploads() -> None:
    try:
        for entry in UPLOAD_DIR.iterdir():
            if entry.is_file():
                try:
                    entry.unlink(missing_ok=True)
                except OSError:
                    pass
    except OSError:
        pass


storage = JobStorage()
storage.recover_stale_running_jobs()
_sweep_stale_uploads()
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
