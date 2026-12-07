from __future__ import annotations

import asyncio
import hashlib
import json
import os
import queue
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    STATIC_DIR,
    UPLOAD_DIR,
    VALID_POLISH_MODES,
    get_env_ai_config,
    get_env_api_key,
    get_max_chunk_chars,
    get_public_model_presets,
    get_text_translation_max_words,
    resolve_model_preset,
)
from app.exporters import export_novel
from app.parsers import SUPPORTED_EXTENSIONS, parse_novel_file
from app.splitter import split_novel
from app.storage import JobStorage, count_words_and_tokens, parse_chapter_selection
from app.translator import GENRE_LABELS, SOURCE_LANG_LABELS, detect_source_language, translate_text
from app.worker import TranslationWorkerManager

app = FastAPI(title="Dịch Truyện convert")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

storage = JobStorage()
storage.recover_stale_running_jobs()
worker_manager = TranslationWorkerManager(storage)


class StartJobRequest(BaseModel):
    model_preset: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: str = ""
    source_lang: str = "auto"
    genre: str = "auto"
    include_footnotes: bool = True
    target_units: Optional[int] = None
    chapter_selection: Optional[str] = None
    skip_chapters: Optional[str] = None
    polish_mode: str = ""
    custom_notes: Optional[str] = None


class TranslateTextRequest(BaseModel):
    text: str
    model_preset: Optional[str] = None
    polish_mode: str = ""
    source_lang: str = "auto"
    genre: str = "auto"
    include_footnotes: bool = True
    custom_notes: str = ""


def _validate_model_source_lang(model_spec: dict, source_lang: str) -> None:
    if source_lang not in model_spec.get("supported_source_langs", ["auto", "vi_convert", "zh", "en"]):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Mô hình {model_spec['label']} chỉ hỗ trợ Tiếng Trung gốc và Tiếng Anh, "
                "không hỗ trợ dịch truyện Convert Hán Việt. Vui lòng chọn Gemini hoặc Gemma 3 4B."
            ),
        )


def _resolve_api_key(provider: str, provided_key: str) -> str:
    if provided_key.strip():
        return provided_key.strip()
    return get_env_api_key(provider)


def _resolve_polish_spec(
    polish_mode: Optional[str],
    model_spec: dict,
    provided_key: str = "",
) -> tuple[str, Optional[dict], str]:
    clean_mode = (polish_mode or "").strip()
    if model_spec.get("prompt_profile") != "hunyuan_mt" or clean_mode not in VALID_POLISH_MODES:
        return "", None, ""
    polish_spec = resolve_model_preset(clean_mode, env_ai_config=get_env_ai_config())
    p_provider = polish_spec["provider"]
    p_base_url = polish_spec["base_url"]
    p_key = _resolve_api_key(p_provider, provided_key) if p_provider == model_spec.get("provider") else get_env_api_key(p_provider)
    if p_provider == "openai_compatible" and p_base_url and not p_key:
        p_key = "ollama"
    if not p_key and not p_base_url:
        raise HTTPException(
            status_code=400,
            detail="Chưa cấu hình API Key ở máy chủ (.env) cho mô hình nhuận sắc Pass 2. Vui lòng thiết lập GEMINI_API_KEY trong .env hoặc chọn Gemma 3 4B / Gemma 4 local.",
        )
    return clean_mode, polish_spec, p_key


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
        "models": get_public_model_presets(env_ai_config=get_env_ai_config()),
        "source_languages": [{"id": k, "label": v} for k, v in SOURCE_LANG_LABELS.items()],
        "genres": [{"id": k, "label": v} for k, v in GENRE_LABELS.items()],
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "text_max_words": get_text_translation_max_words(),
    }


def _prepare_translate_text(payload: TranslateTextRequest) -> dict:
    clean = (payload.text or "").strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Vui lòng nhập đoạn văn bản cần dịch.")

    word_count, approx_token_count = count_words_and_tokens([clean])
    if word_count == 0:
        raise HTTPException(status_code=400, detail="Vui lòng nhập đoạn văn bản cần dịch.")

    max_words = get_text_translation_max_words()
    if word_count > max_words:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Văn bản dài {word_count:,} từ/ký tự Hán, vượt giới hạn {max_words:,} của tab Dịch Văn Bản. "
                "Vui lòng chuyển sang tab 'Dịch File Truyện' để dịch văn bản dài."
            ),
        )

    source_lang = payload.source_lang if payload.source_lang in SOURCE_LANG_LABELS else "auto"
    effective_lang = detect_source_language([clean]) if source_lang == "auto" else source_lang

    model_spec = resolve_model_preset(payload.model_preset, env_ai_config=get_env_ai_config())
    _validate_model_source_lang(model_spec, effective_lang)

    genre = payload.genre if payload.genre in GENRE_LABELS else "auto"
    provider = model_spec["provider"]
    model = model_spec["model"]
    base_url = model_spec["base_url"]
    resolved_key = get_env_api_key(provider)
    if provider == "openai_compatible" and base_url and not resolved_key:
        resolved_key = "ollama"
    if not resolved_key and not base_url:
        raise HTTPException(
            status_code=400,
            detail="Chưa cấu hình API Key ở máy chủ (.env). Vui lòng thiết lập GEMINI_API_KEY hoặc OPENAI_API_KEY trong file .env.",
        )
    _, polish_spec, polish_api_key = _resolve_polish_spec(payload.polish_mode, model_spec)

    return {
        "clean": clean,
        "word_count": word_count,
        "approx_token_count": approx_token_count,
        "effective_lang": effective_lang,
        "genre": genre,
        "model_spec": model_spec,
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "resolved_key": resolved_key,
        "polish_spec": polish_spec,
        "polish_api_key": polish_api_key,
    }


@app.post("/api/translate-text")
def translate_text_endpoint(payload: TranslateTextRequest):
    prep = _prepare_translate_text(payload)
    model_spec = prep["model_spec"]

    t0 = time.perf_counter()
    try:
        result = translate_text(
            text=prep["clean"],
            provider=prep["provider"],
            model=prep["model"],
            base_url=prep["base_url"],
            api_key=prep["resolved_key"],
            source_lang=prep["effective_lang"],
            genre=prep["genre"],
            include_footnotes=payload.include_footnotes,
            custom_notes=payload.custom_notes,
            prompt_profile=model_spec["prompt_profile"],
            sampling_options=model_spec.get("sampling_options"),
            model_spec=model_spec,
            polish_spec=prep["polish_spec"],
            polish_api_key=prep["polish_api_key"],
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    elapsed_seconds = round(time.perf_counter() - t0, 2)

    return {
        "translated_text": result["translated_text"],
        "footnotes_text": result["footnotes_text"],
        "detected_source_lang": result["detected_source_lang"],
        "word_count": prep["word_count"],
        "approx_token_count": prep["approx_token_count"],
        "chunks_used": result["chunks_used"],
        "elapsed_seconds": elapsed_seconds,
    }


@app.post("/api/translate-text/stream")
async def translate_text_stream_endpoint(payload: TranslateTextRequest, request: Request):
    prep = _prepare_translate_text(payload)
    model_spec = prep["model_spec"]

    stop_event = threading.Event()
    event_q: queue.Queue[Optional[dict]] = queue.Queue()
    t0 = time.perf_counter()

    def _run_stream() -> None:
        try:
            result = translate_text(
                text=prep["clean"],
                provider=prep["provider"],
                model=prep["model"],
                base_url=prep["base_url"],
                api_key=prep["resolved_key"],
                source_lang=prep["effective_lang"],
                genre=prep["genre"],
                include_footnotes=payload.include_footnotes,
                custom_notes=payload.custom_notes,
                prompt_profile=model_spec["prompt_profile"],
                sampling_options=model_spec.get("sampling_options"),
                model_spec=model_spec,
                polish_spec=prep["polish_spec"],
                polish_api_key=prep["polish_api_key"],
                stop_event=stop_event,
                on_event=lambda ev: event_q.put(ev),
            )
            elapsed_seconds = round(time.perf_counter() - t0, 2)
            event_q.put(
                {
                    "type": "done",
                    "translated_text": result["translated_text"],
                    "footnotes_text": result["footnotes_text"],
                    "detected_source_lang": result["detected_source_lang"],
                    "word_count": prep["word_count"],
                    "approx_token_count": prep["approx_token_count"],
                    "chunks_used": result["chunks_used"],
                    "elapsed_seconds": elapsed_seconds,
                }
            )
        except InterruptedError:
            pass
        except Exception as exc:
            elapsed_seconds = round(time.perf_counter() - t0, 2)
            event_q.put(
                {
                    "type": "error",
                    "detail": str(exc),
                    "elapsed_seconds": elapsed_seconds,
                }
            )
        finally:
            event_q.put(None)

    worker_thread = threading.Thread(
        target=_run_stream,
        name="text-stream-translator",
        daemon=True,
    )
    worker_thread.start()

    async def _ndjson_generator():
        try:
            while True:
                emitted = False
                while True:
                    try:
                        ev = event_q.get_nowait()
                    except queue.Empty:
                        break
                    if ev is None:
                        return
                    yield json.dumps(ev, ensure_ascii=False) + "\n"
                    emitted = True
                if await request.is_disconnected():
                    stop_event.set()
                    return
                if not emitted:
                    await asyncio.sleep(0.05)
        finally:
            stop_event.set()

    return StreamingResponse(
        _ndjson_generator(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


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
            "source_lang": existing_job.get("source_lang") or "vi_convert",
            "split_mode": existing_job["split_mode"],
            "has_chapters": existing_job["has_chapters"],
            "total_units": existing_job["total_units"],
            "word_count": existing_job.get("word_count", 0),
            "approx_token_count": existing_job.get("approx_token_count", 0),
            "custom_notes": existing_job.get("custom_notes", ""),
            "model_preset": existing_job.get("model_preset") or "default",
            "polish_mode": existing_job.get("polish_mode") or "",
            "sample_titles": [c["title"] for c in chapters[:5]],
            "resumed": True,
            "completed_units": audit["valid_completed_units"],
            "completed_unit_indices": audit.get("completed_unit_indices", []),
            "selected_units": existing_job.get("selected_units", []),
            "skipped_units": existing_job.get("skipped_units", []),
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
        lang_samples = (
            (ch.content for ch in parsed.toc_chapters)
            if parsed.toc_chapters
            else [parsed.full_text]
        )
        detected_lang = detect_source_language(lang_samples)
        split_res = split_novel(parsed, max_chunk_chars=get_max_chunk_chars(detected_lang))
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
        source_lang=detected_lang,
    )
    # Remove raw uploaded file once parsed & stored in SQLite
    saved_path.unlink(missing_ok=True)
    created_job = storage.get_job(job_id) or {}

    return {
        "job_id": job_id,
        "filename": original_name,
        "title": parsed.title,
        "author": parsed.author,
        "source_format": parsed.source_format,
        "source_lang": detected_lang,
        "split_mode": split_res.split_mode,
        "has_chapters": split_res.has_chapters,
        "total_units": len(split_res.chapters),
        "word_count": created_job.get("word_count", 0),
        "approx_token_count": created_job.get("approx_token_count", 0),
        "sample_titles": [ch.title for ch in split_res.chapters[:5]],
        "resumed": False,
        "completed_units": 0,
    }


@app.post("/api/jobs/{job_id}/start")
def start_or_resume_job(job_id: str, payload: StartJobRequest):
    job = storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")

    # Also update source_lang / genre / include_footnotes / custom_notes / model_preset and restore recent history visibility
    effective_lang = (
        payload.source_lang
        if payload.source_lang in {"vi_convert", "zh", "en"}
        else (job.get("source_lang") or "vi_convert")
    )
    model_spec = resolve_model_preset(
        payload.model_preset,
        provider=payload.provider,
        model=payload.model,
        base_url=payload.base_url,
        env_ai_config=get_env_ai_config(),
    )
    _validate_model_source_lang(model_spec, effective_lang)

    provider = model_spec["provider"]
    model = model_spec["model"]
    base_url = model_spec["base_url"]

    resolved_key = _resolve_api_key(provider, payload.api_key)
    if provider == "openai_compatible" and base_url and not resolved_key:
        resolved_key = "ollama"
    if not resolved_key and not base_url:
        raise HTTPException(
            status_code=400,
            detail="Chưa cấu hình API Key ở máy chủ (.env). Vui lòng thiết lập GEMINI_API_KEY hoặc OPENAI_API_KEY trong file .env.",
        )
    effective_polish_mode, _, polish_api_key = _resolve_polish_spec(
        payload.polish_mode,
        model_spec,
        provided_key=payload.api_key,
    )

    # Parse & validate custom chapter selection & skipped chapters before mutating DB/starting worker
    total_units_int = int(job["total_units"])
    selected_units: list[int] = []
    if payload.chapter_selection is not None and payload.chapter_selection.strip():
        try:
            selected_units = parse_chapter_selection(payload.chapter_selection, total_units_int)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = len(selected_units)
    else:
        target = payload.target_units if payload.target_units is not None else total_units_int

    skipped_units: Optional[list[int]] = None
    if payload.skip_chapters is not None:
        if payload.skip_chapters.strip():
            try:
                skipped_units = parse_chapter_selection(payload.skip_chapters, total_units_int)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Mục bỏ qua không hợp lệ: {exc}") from exc
        else:
            skipped_units = []

    effective_notes = (
        payload.custom_notes.strip()
        if payload.custom_notes is not None
        else str(job.get("custom_notes") or "")
    )
    with storage._lock, storage._connect() as conn:
        conn.execute(
            "UPDATE jobs SET source_lang = ?, genre = ?, include_footnotes = ?, custom_notes = ?, model_preset = ?, polish_mode = ?, hidden_in_history = 0 WHERE id = ?",
            (
                effective_lang,
                payload.genre,
                1 if payload.include_footnotes else 0,
                effective_notes,
                model_spec["id"],
                effective_polish_mode,
                job_id,
            ),
        )
    if skipped_units is not None:
        storage.update_job_status(job_id, skipped_units=skipped_units)

    # Re-queue failed, interrupted, and broken/empty completed chapters before starting (skipping skipped_units)
    if not worker_manager.is_running(job_id):
        storage.requeue_problem_chapters(job_id, include_translating=True)

    worker_manager.start_job(
        job_id,
        resolved_key,
        new_target_units=target,
        selected_units=selected_units,
        skipped_units=skipped_units,
        provider=provider,
        model=model,
        base_url=base_url,
        model_preset=model_spec["id"],
        polish_mode=effective_polish_mode,
        polish_api_key=polish_api_key,
    )
    effective_skipped = skipped_units if skipped_units is not None else list(job.get("skipped_units") or [])
    return {"ok": True, "job_id": job_id, "selected_units": selected_units, "skipped_units": effective_skipped}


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
