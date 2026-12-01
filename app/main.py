from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    STATIC_DIR,
    UPLOAD_DIR,
    get_env_ai_config,
    get_env_api_key,
)
from app.exporters import export_novel
from app.parsers import SUPPORTED_EXTENSIONS, parse_novel_file
from app.splitter import split_novel
from app.storage import JobStorage
from app.translator import GENRE_LABELS
from app.worker import TranslationWorkerManager

app = FastAPI(title="Dịch Truyện convert")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

storage = JobStorage()
storage.recover_stale_running_jobs()
worker_manager = TranslationWorkerManager(storage)


class StartJobRequest(BaseModel):
    provider: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: str = ""
    genre: str = "auto"
    include_footnotes: bool = True
    target_units: Optional[int] = None


def _resolve_api_key(provider: str, provided_key: str) -> str:
    if provided_key.strip():
        return provided_key.strip()
    return get_env_api_key(provider)


def _safe_filename(name: str, ext: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", (name or "truyen-da-dich").strip())
    cleaned = cleaned[:100].strip("._ ") or "truyen-da-dich"
    return f"{cleaned}.{ext}"


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/defaults")
def get_defaults():
    return {
        "genres": [{"id": k, "label": v} for k, v in GENRE_LABELS.items()],
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": storage.list_jobs(limit=15)}


@app.post("/api/jobs/clear-history")
def clear_recent_history():
    cleared = storage.hide_all_jobs_from_history()
    return {"ok": True, "cleared": cleared}


@app.post("/api/jobs/{job_id}/hide")
def hide_recent_job(job_id: str):
    if not storage.hide_job_from_history(job_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return {"ok": True, "job_id": job_id}


@app.post("/api/inspect")
async def inspect_file(file: UploadFile = File(...)):
    original_name = file.filename or "truyen.txt"
    ext = Path(original_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext}' chưa được hỗ trợ. Hỗ trợ: PDF, EPUB, PRC, DOC, DOCX, TXT.",
        )

    job_id = uuid.uuid4().hex[:12]
    saved_path = UPLOAD_DIR / f"{job_id}{ext}"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File tải lên bị rỗng.")
    saved_path.write_bytes(content)

    # --- Checksum-based deduplication: resume existing job for the same file ---
    file_checksum = hashlib.sha256(content).hexdigest()
    existing_job = storage.find_job_by_checksum(file_checksum)
    if existing_job:
        saved_path.unlink(missing_ok=True)
        existing_id = existing_job["id"]
        storage.show_job_in_history(existing_id)
        chapters = storage.get_chapter_summaries(existing_id)
        if not worker_manager.is_running(existing_id):
            audit = storage.requeue_problem_chapters(existing_id, include_translating=False)
        else:
            audit = storage.audit_chapters(existing_id)
        return {
            "job_id": existing_id,
            "filename": existing_job["filename"],
            "title": existing_job["title"],
            "author": existing_job["author"],
            "source_format": existing_job["source_format"],
            "split_mode": existing_job["split_mode"],
            "has_chapters": existing_job["has_chapters"],
            "total_units": existing_job["total_units"],
            "sample_titles": [c["title"] for c in chapters[:5]],
            "resumed": True,
            "completed_units": audit["valid_completed_units"],
            "next_unit": audit["next_unit"],
            "highest_completed": audit["highest_completed"],
            "missing_in_between": audit["missing_in_between"],
            "requeued_broken_units": audit.get("requeued_broken_units", []),
        }
    # -----------------------------------------------------------------------

    try:
        parsed = parse_novel_file(saved_path, original_filename=original_name)
        if not parsed.full_text.strip() and not parsed.toc_chapters:
            raise HTTPException(status_code=400, detail="Không trích xuất được nội dung văn bản từ file này.")
        split_res = split_novel(parsed)
    except HTTPException:
        saved_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Không thể đọc file: {exc}") from exc

    if not split_res.chapters:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="File không có nội dung để dịch.")

    storage.create_job(
        job_id=job_id,
        filename=original_name,
        parsed=parsed,
        split_result=split_res,
        target_units=len(split_res.chapters),
        provider=DEFAULT_PROVIDER,
        model=DEFAULT_MODEL,
        base_url=DEFAULT_BASE_URL,
        genre="auto",
        include_footnotes=True,
        file_checksum=file_checksum,
    )
    # Remove raw uploaded file once parsed & stored in SQLite
    saved_path.unlink(missing_ok=True)

    return {
        "job_id": job_id,
        "filename": original_name,
        "title": parsed.title,
        "author": parsed.author,
        "source_format": parsed.source_format,
        "split_mode": split_res.split_mode,
        "has_chapters": split_res.has_chapters,
        "total_units": len(split_res.chapters),
        "sample_titles": [ch.title for ch in split_res.chapters[:5]],
        "resumed": False,
        "completed_units": 0,
    }


@app.post("/api/jobs/{job_id}/start")
def start_or_resume_job(job_id: str, payload: StartJobRequest):
    job = storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")

    env_provider, env_model, env_base_url = get_env_ai_config()
    provider = (payload.provider or "").strip() or env_provider
    model = (payload.model or "").strip() or env_model
    base_url = env_base_url if payload.base_url is None else payload.base_url.strip()

    resolved_key = _resolve_api_key(provider, payload.api_key)
    if not resolved_key and not base_url:
        raise HTTPException(
            status_code=400,
            detail="Chưa cấu hình API Key ở máy chủ (.env). Vui lòng thiết lập GEMINI_API_KEY hoặc OPENAI_API_KEY trong file .env.",
        )

    # Also update genre / include_footnotes and make job visible in recent history again
    with storage._lock, storage._connect() as conn:
        conn.execute(
            "UPDATE jobs SET genre = ?, include_footnotes = ?, hidden_in_history = 0 WHERE id = ?",
            (payload.genre, 1 if payload.include_footnotes else 0, job_id),
        )

    # Re-queue failed, interrupted, and broken/empty completed chapters before starting
    if not worker_manager.is_running(job_id):
        storage.requeue_problem_chapters(job_id, include_translating=True)

    target = payload.target_units if payload.target_units is not None else int(job["total_units"])
    worker_manager.start_job(
        job_id,
        resolved_key,
        new_target_units=target,
        provider=provider,
        model=model,
        base_url=base_url,
    )
    return {"ok": True, "job_id": job_id}


@app.post("/api/jobs/{job_id}/pause")
def pause_job(job_id: str):
    job = storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    paused = worker_manager.pause_job(job_id)
    if not paused and job["status"] == "running":
        storage.update_job_status(job_id, status="paused", status_message="Đã tạm dừng.")
    return {"ok": True, "paused": paused}


@app.post("/api/jobs/{job_id}/reset")
def reset_job(job_id: str):
    job = storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    if worker_manager.is_running(job_id):
        raise HTTPException(status_code=400, detail="Vui lòng tạm dừng trước khi đặt lại tiến độ.")
    storage.reset_job(job_id)
    return {"ok": True}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    job.pop("glossary_json", None)
    return {
        "job": job,
        "chapters": storage.get_chapter_summaries(job_id),
        "is_running": worker_manager.is_running(job_id),
        "audit": storage.audit_chapters(job_id),
    }


@app.get("/api/jobs/{job_id}/export/{fmt}")
def export_job(job_id: str, fmt: str, inline: int = Query(0)):
    job = storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")

    completed_chapters = storage.get_chapters(job_id, only_completed=True)
    if not completed_chapters:
        raise HTTPException(status_code=400, detail="Chưa có chương/phần nào được dịch xong để xuất.")

    try:
        data, mime_type = export_novel(fmt, job, completed_chapters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ext = fmt.lower().strip()
    filename = _safe_filename(job.get("title") or "truyen-da-dich", ext)
    disposition = "inline" if (inline and ext == "pdf") else "attachment"
    encoded_name = quote(filename)

    return Response(
        content=data,
        media_type=mime_type,
        headers={
            "Content-Disposition": f"{disposition}; filename*=UTF-8''{encoded_name}",
            "Cache-Control": "no-store",
        },
    )
