from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from app.config import (
    DATA_DIR,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    VALID_POLISH_MODES,
    get_env_ai_config,
    get_env_api_key,
    get_max_chunk_chars,
    get_max_upload_bytes,
    get_model_presets,
    get_text_translation_max_words,
    resolve_model_preset,
)
from app.exporters import export_novel
from app.parsers import SUPPORTED_EXTENSIONS, parse_novel_file
from app.schemas import (
    VALID_EXPORT_FORMATS,
    resolve_polish_spec,
    resolve_provider_api_key,
    safe_filename,
    validate_custom_notes_value,
    validate_lang_and_genre,
    validate_model_source_lang,
    validate_polish_mode_value,
    validate_preset_id,
)
from app.security import (
    MAX_TEXT_RAW_CHARS,
    redact_sensitive_error,
    sanitize_filename,
    sanitize_text_for_llm,
    validate_file_signature_and_safety,
    validate_job_id,
)
from app.splitter import split_novel
from app.storage import JobStorage, parse_chapter_selection
from app.text_utils import compute_content_checksum, count_words_and_tokens
from app.translator import GENRE_LABELS, SOURCE_LANG_LABELS, detect_source_language

CLI_PREFS_PATH = DATA_DIR / "cli_prefs.json"


class CliError(Exception):
    """User-facing CLI error with exit code."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.exit_code = exit_code


class AmbiguousPresetError(CliError):
    """Raised when a model name matches multiple configured presets (e.g. Ollama vs llama.cpp)."""

    def __init__(self, query: str, matches: list[dict[str, Any]]) -> None:
        self.query = query
        self.matches = [dict(m) for m in matches]
        options = ", ".join(f"{m['id']} ({m['label']})" for m in self.matches)
        super().__init__(
            f"Tên mô hình '{query}' trùng giữa nhiều backend: {options}. "
            "Vui lòng chỉ định chính xác theo preset ID.",
            exit_code=2,
        )


def _http_to_cli_error(exc: HTTPException) -> CliError:
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return CliError(detail, exit_code=2 if exc.status_code in {400, 404, 413} else 1)


def _format_available_presets(presets: list[dict[str, Any]]) -> str:
    return ", ".join(f"{p['id']} ({p['model']})" for p in presets)


def resolve_preset_by_name_or_id(
    query: str,
    env_ai_config: Optional[tuple[str, str, str]] = None,
) -> dict[str, Any]:
    """Match a configured model preset by preset ID or model name (case-insensitive)."""
    clean = (query or "").strip()
    presets = get_model_presets(env_ai_config=env_ai_config)
    if not clean:
        raise CliError(f"Vui lòng nhập tên mô hình. Hỗ trợ: {_format_available_presets(presets)}", exit_code=2)

    q_lc = clean.lower()
    for p in presets:
        if p["id"].strip().lower() == q_lc:
            return dict(p)

    exact_model_matches = [p for p in presets if p["model"].strip().lower() == q_lc]
    if len(exact_model_matches) == 1:
        return dict(exact_model_matches[0])
    if len(exact_model_matches) > 1:
        raise AmbiguousPresetError(clean, exact_model_matches)

    tail_matches = [p for p in presets if p["model"].strip().lower().split("/")[-1] == q_lc]
    if len(tail_matches) == 1:
        return dict(tail_matches[0])
    if len(tail_matches) > 1:
        raise AmbiguousPresetError(clean, tail_matches)

    raise CliError(
        f"Không tìm thấy mô hình '{clean}'. Các mô hình hợp lệ: {_format_available_presets(presets)}",
        exit_code=2,
    )


def resolve_notes_arg(notes: Optional[str], notes_file: Optional[str]) -> Optional[str]:
    """Load custom notes from --notes or --notes-file (mutually exclusive)."""
    if notes is not None and notes_file is not None:
        raise CliError("Chỉ dùng một trong hai tùy chọn: --notes hoặc --notes-file.", exit_code=2)
    if notes_file is not None:
        nf = Path(notes_file).expanduser()
        if not nf.exists() or not nf.is_file():
            raise CliError(f"Không tìm thấy file ghi chú: {nf}", exit_code=2)
        try:
            raw = nf.read_text(encoding="utf-8-sig")
        except Exception as exc:
            raise CliError(f"Không thể đọc file ghi chú '{nf}': {redact_sensitive_error(str(exc))}", exit_code=2) from exc
        try:
            return validate_custom_notes_value(raw) or ""
        except HTTPException as exc:
            raise _http_to_cli_error(exc) from exc
    if notes is not None:
        try:
            return validate_custom_notes_value(notes) or ""
        except HTTPException as exc:
            raise _http_to_cli_error(exc) from exc
    return None


def _validate_and_read_local_file(file_path: Path) -> tuple[str, str, bytes]:
    resolved = file_path.expanduser()
    if not resolved.exists() or not resolved.is_file():
        raise CliError(f"Không tìm thấy file: {resolved}", exit_code=2)

    original_name = sanitize_filename(resolved.name)
    ext = Path(original_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise CliError(
            f"Định dạng '{ext}' chưa được hỗ trợ. Hỗ trợ: PDF, EPUB, PRC, MOBI, DOC, DOCX, TXT.",
            exit_code=2,
        )

    max_bytes = get_max_upload_bytes()
    size = resolved.stat().st_size
    if size > max_bytes:
        max_mb = max(1, int(round(max_bytes / (1024 * 1024))))
        raise CliError(f"File vượt quá giới hạn dung lượng tối đa ({max_mb} MB).", exit_code=2)

    try:
        content = resolved.read_bytes()
    except OSError as exc:
        raise CliError(f"Không thể đọc file '{resolved}': {redact_sensitive_error(str(exc))}", exit_code=2) from exc

    try:
        validate_file_signature_and_safety(content, ext)
    except HTTPException as exc:
        raise _http_to_cli_error(exc) from exc

    return original_name, ext, content


def _build_resume_info(
    storage: JobStorage,
    existing_job: dict[str, Any],
    *,
    file_checksum: str = "",
    content_checksum: str = "",
    mutate_db: bool = True,
) -> dict[str, Any]:
    existing_id = existing_job["id"]
    if mutate_db:
        checksum_updates: dict[str, str] = {}
        if file_checksum and existing_job.get("file_checksum") != file_checksum:
            checksum_updates["file_checksum"] = file_checksum
        if content_checksum and existing_job.get("content_checksum") != content_checksum:
            checksum_updates["content_checksum"] = content_checksum
        if checksum_updates:
            storage.update_job_status(existing_id, **checksum_updates)
        storage.show_job_in_history(existing_id)

    chapters = storage.get_chapter_summaries(existing_id)
    if mutate_db and existing_job.get("status") != "running":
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
        "status": existing_job.get("status") or "",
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


def _parse_and_split_local_file(file_path: Path, original_name: str):
    try:
        parsed = parse_novel_file(file_path, original_filename=original_name)
        if not parsed.full_text.strip() and not parsed.toc_chapters:
            raise CliError("Không trích xuất được nội dung văn bản từ file này.", exit_code=2)
        lang_samples = (
            (ch.content for ch in parsed.toc_chapters)
            if parsed.toc_chapters
            else [parsed.full_text]
        )
        detected_lang = detect_source_language(lang_samples)
        split_res = split_novel(parsed, max_chunk_chars=get_max_chunk_chars(detected_lang))
    except CliError:
        raise
    except Exception as exc:
        raise CliError(f"Không thể đọc file: {redact_sensitive_error(str(exc))}", exit_code=2) from exc

    if not split_res.chapters:
        raise CliError("File không có nội dung để dịch.", exit_code=2)

    content_checksum = compute_content_checksum((ch.title, ch.content) for ch in split_res.chapters)
    word_count, approx_token_count = count_words_and_tokens(
        s for ch in split_res.chapters for s in (ch.title, ch.content)
    )
    return parsed, detected_lang, split_res, content_checksum, word_count, approx_token_count


def inspect_or_load_file(
    storage: JobStorage,
    file_path: Path,
    *,
    create_if_missing: bool = True,
    mutate_db: bool = True,
) -> dict[str, Any]:
    """Validate, inspect, and optionally register or resume a book file in SQLite."""
    resolved = file_path.expanduser()
    original_name, _ext, content = _validate_and_read_local_file(resolved)
    file_checksum = hashlib.sha256(content).hexdigest()

    existing = storage.find_job_by_checksum(file_checksum)
    if existing:
        return _build_resume_info(storage, existing, mutate_db=mutate_db)

    parsed, detected_lang, split_res, content_checksum, word_count, approx_token_count = (
        _parse_and_split_local_file(resolved, original_name)
    )

    content_match = storage.find_job_by_content(
        content_checksum,
        original_title=parsed.title,
        total_units=len(split_res.chapters),
        word_count=word_count,
    )
    if content_match:
        return _build_resume_info(
            storage,
            content_match,
            file_checksum=file_checksum,
            content_checksum=content_checksum,
            mutate_db=mutate_db,
        )

    if not create_if_missing:
        return {
            "job_id": None,
            "filename": original_name,
            "title": parsed.title,
            "author": parsed.author,
            "source_format": parsed.source_format,
            "source_lang": detected_lang,
            "split_mode": split_res.split_mode,
            "has_chapters": split_res.has_chapters,
            "total_units": len(split_res.chapters),
            "word_count": word_count,
            "approx_token_count": approx_token_count,
            "sample_titles": [ch.title for ch in split_res.chapters[:5]],
            "resumed": False,
            "completed_units": 0,
        }

    job_id = uuid.uuid4().hex[:12]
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
        content_checksum=content_checksum,
        source_lang=detected_lang,
    )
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
        "word_count": created_job.get("word_count", word_count),
        "approx_token_count": created_job.get("approx_token_count", approx_token_count),
        "sample_titles": [ch.title for ch in split_res.chapters[:5]],
        "resumed": False,
        "completed_units": 0,
    }


def resolve_job_target(storage: JobStorage, target: str) -> tuple[dict[str, Any], Optional[Path]]:
    """Resolve a CLI target that may be either a job_id or a local book file path."""
    candidate_path = Path(target).expanduser()
    if candidate_path.exists() and candidate_path.is_file():
        info = inspect_or_load_file(storage, candidate_path, create_if_missing=False, mutate_db=False)
        job_id = info.get("job_id")
        if not job_id:
            raise CliError(
                f"Không tìm thấy phiên dịch nào trong CSDL khớp với file '{candidate_path}'.",
                exit_code=2,
            )
        job = storage.get_job(job_id)
        if not job:
            raise CliError(f"Không tìm thấy tác vụ '{job_id}'.", exit_code=2)
        return job, candidate_path

    try:
        clean_id = validate_job_id(target)
    except HTTPException as exc:
        raise CliError(f"Không tìm thấy file hoặc job_id hợp lệ: '{target}'.", exit_code=2) from exc

    job = storage.get_job(clean_id)
    if not job:
        raise CliError(f"Không tìm thấy tác vụ '{clean_id}'.", exit_code=2)
    return job, None


def build_chapter_selection(
    total_units: int,
    *,
    from_chapter: Optional[int] = None,
    to_chapter: Optional[int] = None,
    chapters_expr: Optional[str] = None,
    skip_expr: Optional[str] = None,
) -> tuple[list[int], Optional[list[int]]]:
    """Validate and resolve selected_units and skipped_units from CLI flags."""
    if chapters_expr is not None and (from_chapter is not None or to_chapter is not None):
        raise CliError(
            "Không dùng đồng thời --chapters với --from-chapter / --to-chapter.",
            exit_code=2,
        )

    selected_units: list[int] = []
    if chapters_expr is not None and chapters_expr.strip():
        try:
            selected_units = parse_chapter_selection(chapters_expr, total_units)
        except ValueError as exc:
            raise CliError(str(exc), exit_code=2) from exc
    elif from_chapter is not None or to_chapter is not None:
        start = 1 if from_chapter is None else int(from_chapter)
        end = total_units if to_chapter is None else int(to_chapter)
        if start < 1 or start > total_units:
            raise CliError(f"--from-chapter ({start}) phải nằm trong khoảng 1–{total_units}.", exit_code=2)
        if end < 1 or end > total_units:
            raise CliError(f"--to-chapter ({end}) phải nằm trong khoảng 1–{total_units}.", exit_code=2)
        if start > end:
            raise CliError(f"--from-chapter ({start}) không được lớn hơn --to-chapter ({end}).", exit_code=2)
        selected_units = list(range(start, end + 1))

    skipped_units: Optional[list[int]] = None
    if skip_expr is not None:
        if skip_expr.strip():
            try:
                skipped_units = parse_chapter_selection(skip_expr, total_units)
            except ValueError as exc:
                raise CliError(f"Mục bỏ qua không hợp lệ: {exc}", exit_code=2) from exc
        else:
            skipped_units = []

    return selected_units, skipped_units


def resolve_export_target(
    job: dict[str, Any],
    *,
    input_path: Optional[Path] = None,
    output_path: Optional[str] = None,
    fmt: Optional[str] = None,
) -> tuple[Path, str]:
    """Determine export format and destination file path."""
    out_path = Path(output_path).expanduser() if output_path else None
    resolved_fmt = (fmt or "").strip().lower().lstrip(".")

    if not resolved_fmt and out_path and out_path.suffix:
        ext_candidate = out_path.suffix.lower().lstrip(".")
        if ext_candidate in VALID_EXPORT_FORMATS:
            resolved_fmt = ext_candidate

    if not resolved_fmt:
        src_fmt = (job.get("source_format") or "").strip().lower().lstrip(".")
        resolved_fmt = src_fmt if src_fmt in VALID_EXPORT_FORMATS else "epub"

    if resolved_fmt not in VALID_EXPORT_FORMATS:
        valid_list = ", ".join(sorted(VALID_EXPORT_FORMATS))
        raise CliError(
            f"Định dạng xuất '{resolved_fmt}' không được hỗ trợ. Hỗ trợ: {valid_list}.",
            exit_code=2,
        )

    if out_path is None:
        if input_path is not None:
            resolved_in = input_path.expanduser().resolve()
            out_path = resolved_in.with_name(f"{resolved_in.stem}_vi.{resolved_fmt}")
        else:
            out_path = Path.cwd() / safe_filename(job.get("title") or "truyen-da-dich", resolved_fmt)

    return out_path, resolved_fmt


def export_job_to_file(
    storage: JobStorage,
    job: dict[str, Any],
    *,
    output_path: Path,
    fmt: str,
) -> dict[str, Any]:
    """Export all completed chapters of a job to output_path."""
    completed_chapters = storage.get_chapters(job["id"], only_completed=True)
    if not completed_chapters:
        raise CliError("Chưa có chương/phần nào được dịch xong để xuất.", exit_code=2)

    try:
        data, mime_type = export_novel(fmt, job, completed_chapters)
    except ValueError as exc:
        raise CliError(str(exc), exit_code=2) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(output_path)

    return {
        "job_id": job["id"],
        "output_path": str(output_path),
        "format": fmt,
        "mime_type": mime_type,
        "exported_chapters": len(completed_chapters),
        "bytes_written": len(data),
    }


def prepare_file_job_start(
    job: dict[str, Any],
    *,
    model_preset: Optional[str] = None,
    source_lang: str = "auto",
    genre: str = "auto",
    polish_mode: Optional[str] = None,
    include_footnotes: Optional[bool] = None,
    custom_notes: Optional[str] = None,
) -> dict[str, Any]:
    """Validate and resolve all model/language/polish settings for starting a file job."""
    try:
        source_lang_in, genre_in = validate_lang_and_genre(source_lang, genre)
        effective_lang = (
            source_lang_in
            if source_lang_in in {"vi_convert", "zh", "en"}
            else (job.get("source_lang") or "vi_convert")
        )
        env_ai_cfg = get_env_ai_config()
        if model_preset and model_preset.strip():
            model_spec = resolve_preset_by_name_or_id(model_preset, env_ai_config=env_ai_cfg)
        else:
            existing_preset = job.get("model_preset") or "default"
            try:
                preset_id = validate_preset_id(existing_preset, env_ai_cfg)
            except HTTPException:
                preset_id = None
            model_spec = resolve_model_preset(preset_id, env_ai_config=env_ai_cfg)

        validate_model_source_lang(model_spec, effective_lang)
        resolved_key = resolve_provider_api_key(model_spec, get_env_api_key_fn=get_env_api_key)

        raw_polish = polish_mode if polish_mode is not None else (job.get("polish_mode") or "")
        if raw_polish.strip().lower() in {"none", "off"}:
            raw_polish = ""
        clean_polish = validate_polish_mode_value(raw_polish)
        effective_polish_mode, _, polish_api_key = resolve_polish_spec(
            clean_polish,
            model_spec,
            get_env_ai_config_fn=get_env_ai_config,
            get_env_api_key_fn=get_env_api_key,
        )

        eff_footnotes = (
            bool(include_footnotes)
            if include_footnotes is not None
            else bool(job.get("include_footnotes", True))
        )
        if custom_notes is not None:
            effective_notes = validate_custom_notes_value(custom_notes) or ""
        else:
            effective_notes = str(job.get("custom_notes") or "")
    except HTTPException as exc:
        raise _http_to_cli_error(exc) from exc

    return {
        "effective_lang": effective_lang,
        "genre": genre_in,
        "model_spec": model_spec,
        "resolved_key": resolved_key,
        "effective_polish_mode": effective_polish_mode,
        "polish_api_key": polish_api_key,
        "include_footnotes": eff_footnotes,
        "custom_notes": effective_notes,
    }


def prepare_text_translation(
    text: str,
    *,
    model_preset: str,
    source_lang: str = "auto",
    genre: str = "auto",
    polish_mode: str = "",
    include_footnotes: bool = True,
    custom_notes: str = "",
    max_words: Optional[int] = None,
) -> dict[str, Any]:
    """Validate and prepare a text translation turn for the interactive chat CLI."""
    raw_text = text or ""
    if len(raw_text) > MAX_TEXT_RAW_CHARS:
        raise CliError(
            f"Văn bản gốc vượt quá giới hạn {MAX_TEXT_RAW_CHARS:,} ký tự thô.",
            exit_code=2,
        )

    clean = sanitize_text_for_llm(raw_text, escape_xml_delimiters=False).strip()
    if not clean:
        raise CliError("Vui lòng nhập đoạn văn bản cần dịch.", exit_code=2)

    word_count, approx_token_count = count_words_and_tokens([clean])
    if word_count == 0:
        raise CliError("Vui lòng nhập đoạn văn bản cần dịch.", exit_code=2)

    limit = get_text_translation_max_words() if max_words is None else int(max_words)
    if limit > 0 and word_count > limit:
        raise CliError(
            f"Văn bản dài {word_count:,} từ/ký tự Hán, vượt giới hạn {limit:,}. "
            "Dùng `/setlimit <số>` hoặc `/setlimit unlimited` để tăng giới hạn, "
            "hoặc dùng `dichtruyen translate <file>` cho truyện dài.",
            exit_code=2,
        )

    try:
        clean_lang, clean_genre = validate_lang_and_genre(source_lang, genre)
        effective_lang = detect_source_language([clean]) if clean_lang == "auto" else clean_lang
        env_ai_cfg = get_env_ai_config()
        model_spec = resolve_preset_by_name_or_id(model_preset, env_ai_config=env_ai_cfg)
        validate_model_source_lang(model_spec, effective_lang)

        raw_polish = "" if (polish_mode or "").strip().lower() in {"none", "off"} else (polish_mode or "")
        clean_polish = validate_polish_mode_value(raw_polish)
        clean_notes = validate_custom_notes_value(custom_notes) or ""

        resolved_key = resolve_provider_api_key(model_spec, get_env_api_key_fn=get_env_api_key)
        effective_polish, polish_spec, polish_api_key = resolve_polish_spec(
            clean_polish,
            model_spec,
            get_env_ai_config_fn=get_env_ai_config,
            get_env_api_key_fn=get_env_api_key,
        )
    except HTTPException as exc:
        raise _http_to_cli_error(exc) from exc

    return {
        "clean": clean,
        "clean_notes": clean_notes,
        "word_count": word_count,
        "approx_token_count": approx_token_count,
        "effective_lang": effective_lang,
        "genre": clean_genre,
        "model_spec": model_spec,
        "provider": model_spec["provider"],
        "model": model_spec["model"],
        "base_url": model_spec["base_url"],
        "resolved_key": resolved_key,
        "effective_polish_mode": effective_polish,
        "polish_spec": polish_spec,
        "polish_api_key": polish_api_key,
        "include_footnotes": bool(include_footnotes),
    }


def load_cli_prefs(path: Path = CLI_PREFS_PATH) -> dict[str, Any]:
    """Load saved CLI chat preferences safely, validating against current presets and labels."""
    defaults: dict[str, Any] = {
        "model_preset": "default",
        "source_lang": "auto",
        "genre": "auto",
        "polish_mode": "",
        "include_footnotes": True,
        "max_words": get_text_translation_max_words(),
        "custom_notes": "",
    }
    if not path.exists():
        return defaults
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return defaults
    if not isinstance(raw, dict):
        return defaults

    valid_presets = {p["id"] for p in get_model_presets()}
    preset = str(raw.get("model_preset") or "default").strip()
    if preset in valid_presets:
        defaults["model_preset"] = preset

    src_lang = str(raw.get("source_lang") or "auto").strip()
    if src_lang in SOURCE_LANG_LABELS:
        defaults["source_lang"] = src_lang

    genre = str(raw.get("genre") or "auto").strip()
    if genre in GENRE_LABELS:
        defaults["genre"] = genre

    polish = str(raw.get("polish_mode") or "").strip()
    if polish == "" or polish in VALID_POLISH_MODES:
        defaults["polish_mode"] = polish

    if isinstance(raw.get("include_footnotes"), bool):
        defaults["include_footnotes"] = raw["include_footnotes"]

    raw_limit = raw.get("max_words")
    if isinstance(raw_limit, int) and raw_limit >= 0:
        defaults["max_words"] = raw_limit

    raw_notes = raw.get("custom_notes")
    if isinstance(raw_notes, str):
        defaults["custom_notes"] = raw_notes

    return defaults


def save_cli_prefs(prefs: dict[str, Any], path: Path = CLI_PREFS_PATH) -> None:
    """Persist CLI chat preferences atomically as UTF-8 JSON with owner-only permissions on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    tmp.replace(path)
