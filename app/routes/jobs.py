from __future__ import annotations

import asyncio
import hashlib
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from app.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    UPLOAD_DIR,
    get_max_chunk_chars,
    get_max_upload_bytes,
    resolve_model_preset,
)
from app.exporters import export_novel
from app.parsers import SUPPORTED_EXTENSIONS, parse_novel_file
from app.schemas import (
    VALID_EXPORT_FORMATS,
    StartJobRequest,
    resolve_polish_spec,
    resolve_provider_api_key,
    safe_filename,
    sanitize_public_job,
    validate_custom_notes_value,
    validate_lang_and_genre,
    validate_model_source_lang,
    validate_polish_mode_value,
    validate_preset_id,
)
from app.security import (
    read_upload_with_limit,
    redact_sensitive_error,
    sanitize_filename,
    validate_file_signature_and_safety,
    validate_job_id,
)
from app.splitter import split_novel
from app.storage import parse_chapter_selection
from app.text_utils import compute_content_checksum, count_words_and_tokens
from app.translator import detect_source_language

router = APIRouter()


@router.get("/api/jobs")
def list_jobs():
    import app.main as main_mod

    return {"jobs": main_mod.storage.list_jobs(limit=15)}


@router.post("/api/jobs/clear-history")
def clear_recent_history():
    import app.main as main_mod

    cleared = main_mod.storage.hide_all_jobs_from_history()
    return {"ok": True, "cleared": cleared}


@router.post("/api/jobs/{job_id}/hide")
def hide_recent_job(job_id: str):
    import app.main as main_mod

    validate_job_id(job_id)
    if not main_mod.storage.hide_job_from_history(job_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return {"ok": True, "job_id": job_id}


@router.delete("/api/jobs/{job_id}")
def delete_job_permanently(job_id: str):
    import app.main as main_mod

    validate_job_id(job_id)
    if main_mod.worker_manager.is_running(job_id):
        raise HTTPException(status_code=400, detail="Vui lòng tạm dừng trước khi xóa vĩnh viễn.")
    if not main_mod.storage.delete_job_permanently(job_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return {"ok": True, "job_id": job_id}


def _build_resume_response(
    main_mod,
    existing_job: dict,
    *,
    file_checksum: str = "",
    content_checksum: str = "",
) -> dict:
    existing_id = existing_job["id"]
    checksum_updates: dict[str, str] = {}
    if file_checksum and existing_job.get("file_checksum") != file_checksum:
        checksum_updates["file_checksum"] = file_checksum
    if content_checksum and existing_job.get("content_checksum") != content_checksum:
        checksum_updates["content_checksum"] = content_checksum
    if checksum_updates:
        main_mod.storage.update_job_status(existing_id, **checksum_updates)
    main_mod.storage.show_job_in_history(existing_id)
    chapters = main_mod.storage.get_chapter_summaries(existing_id)
    if not main_mod.worker_manager.is_running(existing_id):
        audit = main_mod.storage.requeue_problem_chapters(existing_id, include_translating=False)
    else:
        audit = main_mod.storage.audit_chapters(existing_id)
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


@router.post("/api/inspect")
async def inspect_file(file: UploadFile = File(...)):
    import app.main as main_mod

    original_name = sanitize_filename(file.filename or "truyen.txt")
    ext = Path(original_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext}' chưa được hỗ trợ. Hỗ trợ: PDF, EPUB, PRC, DOC, DOCX, TXT.",
        )

    content = await read_upload_with_limit(file, get_max_upload_bytes())
    await asyncio.to_thread(validate_file_signature_and_safety, content, ext)

    job_id = uuid.uuid4().hex[:12]
    saved_path = UPLOAD_DIR / f"{job_id}{ext}"

    def _process_inspect() -> dict:
        saved_path.write_bytes(content)

        # 1. Exact raw-byte checksum match
        file_checksum = hashlib.sha256(content).hexdigest()
        existing_job = main_mod.storage.find_job_by_checksum(file_checksum)
        if existing_job:
            saved_path.unlink(missing_ok=True)
            return _build_resume_response(main_mod, existing_job)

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
            raise HTTPException(status_code=400, detail=f"Không thể đọc file: {redact_sensitive_error(str(exc))}") from exc

        if not split_res.chapters:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="File không có nội dung để dịch.")

        # 2. Content-fingerprint fallback (matches re-packed EPUBs/DOCX or legacy jobs without content_checksum)
        content_checksum = compute_content_checksum((ch.title, ch.content) for ch in split_res.chapters)
        parsed_word_count, _ = count_words_and_tokens(
            s for ch in split_res.chapters for s in (ch.title, ch.content)
        )
        content_match = main_mod.storage.find_job_by_content(
            content_checksum,
            original_title=parsed.title,
            total_units=len(split_res.chapters),
            word_count=parsed_word_count,
        )
        if content_match:
            saved_path.unlink(missing_ok=True)
            return _build_resume_response(
                main_mod,
                content_match,
                file_checksum=file_checksum,
                content_checksum=content_checksum,
            )

        main_mod.storage.create_job(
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
            content_checksum=content_checksum,
            source_lang=detected_lang,
        )
        saved_path.unlink(missing_ok=True)
        created_job = main_mod.storage.get_job(job_id) or {}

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

    return await asyncio.to_thread(_process_inspect)


@router.post("/api/jobs/{job_id}/start")
def start_or_resume_job(job_id: str, payload: StartJobRequest):
    import app.main as main_mod

    validate_job_id(job_id)
    job = main_mod.storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")

    # Reject client-supplied provider/model/base_url/api_key overrides to prevent SSRF & key spoofing
    if (
        (payload.base_url is not None and payload.base_url.strip())
        or (payload.provider and payload.provider.strip())
        or (payload.model and payload.model.strip())
        or (payload.api_key and payload.api_key.strip())
    ):
        raise HTTPException(
            status_code=400,
            detail="Không hỗ trợ truyền provider, model, base_url hoặc api_key từ client. Vui lòng chọn model_preset cấu hình trên máy chủ (.env).",
        )

    source_lang_in, genre_in = validate_lang_and_genre(payload.source_lang, payload.genre)
    effective_lang = (
        source_lang_in
        if source_lang_in in {"vi_convert", "zh", "en"}
        else (job.get("source_lang") or "vi_convert")
    )
    env_ai_cfg = main_mod.get_env_ai_config()
    preset_id = validate_preset_id(payload.model_preset, env_ai_cfg)
    model_spec = resolve_model_preset(preset_id, env_ai_config=env_ai_cfg)
    validate_model_source_lang(model_spec, effective_lang)

    resolved_key = resolve_provider_api_key(model_spec, get_env_api_key_fn=main_mod.get_env_api_key)
    clean_polish_mode = validate_polish_mode_value(payload.polish_mode)
    effective_polish_mode, _, polish_api_key = resolve_polish_spec(
        clean_polish_mode,
        model_spec,
        get_env_ai_config_fn=main_mod.get_env_ai_config,
        get_env_api_key_fn=main_mod.get_env_api_key,
    )

    total_units_int = int(job["total_units"])
    selected_units: list[int] = []
    if payload.chapter_selection is not None and payload.chapter_selection.strip():
        try:
            selected_units = parse_chapter_selection(payload.chapter_selection, total_units_int)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = len(selected_units)
    elif payload.target_units is not None:
        if payload.target_units < 1 or payload.target_units > total_units_int:
            raise HTTPException(
                status_code=400,
                detail=f"Số mục cần dịch (target_units={payload.target_units}) phải nằm trong khoảng 1–{total_units_int}.",
            )
        target = payload.target_units
    else:
        target = total_units_int

    skipped_units: Optional[list[int]] = None
    if payload.skip_chapters is not None:
        if payload.skip_chapters.strip():
            try:
                skipped_units = parse_chapter_selection(payload.skip_chapters, total_units_int)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Mục bỏ qua không hợp lệ: {exc}") from exc
        else:
            skipped_units = []

    validated_notes = validate_custom_notes_value(payload.custom_notes)
    effective_notes = (
        validated_notes
        if validated_notes is not None
        else str(job.get("custom_notes") or "")
    )
    main_mod.storage.update_job_settings(
        job_id,
        source_lang=effective_lang,
        genre=genre_in,
        include_footnotes=payload.include_footnotes,
        custom_notes=effective_notes,
        model_preset=model_spec["id"],
        polish_mode=effective_polish_mode,
    )
    if skipped_units is not None:
        main_mod.storage.update_job_status(job_id, skipped_units=skipped_units)

    if not main_mod.worker_manager.is_running(job_id):
        main_mod.storage.requeue_problem_chapters(job_id, include_translating=True)

    main_mod.worker_manager.start_job(
        job_id,
        resolved_key,
        new_target_units=target,
        selected_units=selected_units,
        skipped_units=skipped_units,
        provider=model_spec["provider"],
        model=model_spec["model"],
        base_url=model_spec["base_url"],
        model_preset=model_spec["id"],
        polish_mode=effective_polish_mode,
        polish_api_key=polish_api_key,
    )
    effective_skipped = skipped_units if skipped_units is not None else list(job.get("skipped_units") or [])
    return {"ok": True, "job_id": job_id, "selected_units": selected_units, "skipped_units": effective_skipped}


@router.post("/api/jobs/{job_id}/pause")
def pause_job(job_id: str):
    import app.main as main_mod

    validate_job_id(job_id)
    job = main_mod.storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    paused = main_mod.worker_manager.pause_job(job_id)
    if not paused and job["status"] == "running":
        main_mod.storage.update_job_status(job_id, status="paused", status_message="Đã tạm dừng.")
    return {"ok": True, "paused": paused}


@router.post("/api/jobs/{job_id}/reset")
def reset_job(job_id: str):
    import app.main as main_mod

    validate_job_id(job_id)
    job = main_mod.storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    if main_mod.worker_manager.is_running(job_id):
        raise HTTPException(status_code=400, detail="Vui lòng tạm dừng trước khi đặt lại tiến độ.")
    main_mod.storage.reset_job(job_id)
    return {"ok": True}


@router.get("/api/jobs/{job_id}")
def get_job_status(job_id: str, compact: int = Query(0)):
    import app.main as main_mod

    validate_job_id(job_id)
    job = main_mod.storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    is_running = main_mod.worker_manager.is_running(job_id)
    live_speed = main_mod.worker_manager.get_live_speed(job_id) if is_running else None
    tokens_per_sec = live_speed if live_speed is not None else job.get("last_tokens_per_sec")
    if compact and is_running:
        return {
            "job": sanitize_public_job(job),
            "chapters": [],
            "is_running": True,
            "tokens_per_sec": tokens_per_sec,
            "audit": None,
            "compact": True,
        }
    return {
        "job": sanitize_public_job(job),
        "chapters": main_mod.storage.get_chapter_summaries(job_id),
        "is_running": is_running,
        "tokens_per_sec": tokens_per_sec,
        "audit": main_mod.storage.audit_chapters(job_id),
        "compact": False,
    }


@router.get("/api/jobs/{job_id}/export/{fmt}")
def export_job(job_id: str, fmt: str, inline: int = Query(0)):
    import app.main as main_mod

    validate_job_id(job_id)
    ext = (fmt or "").lower().strip()
    if ext not in VALID_EXPORT_FORMATS:
        raise HTTPException(status_code=400, detail=f"Định dạng xuất '{fmt}' không được hỗ trợ.")
    job = main_mod.storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")

    completed_chapters = main_mod.storage.get_chapters(job_id, only_completed=True)
    if not completed_chapters:
        raise HTTPException(status_code=400, detail="Chưa có chương/phần nào được dịch xong để xuất.")

    try:
        data, mime_type = export_novel(ext, job, completed_chapters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    filename = safe_filename(job.get("title") or "truyen-da-dich", ext)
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
