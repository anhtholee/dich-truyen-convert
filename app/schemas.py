from __future__ import annotations

import re
from typing import Callable, Optional

from fastapi import HTTPException
from pydantic import BaseModel

from app.config import (
    VALID_POLISH_MODES,
    get_env_ai_config,
    get_env_api_key,
    get_model_presets,
    resolve_model_preset,
)
from app.security import MAX_CUSTOM_NOTES_CHARS, sanitize_text_for_llm
from app.translator import GENRE_LABELS, SOURCE_LANG_LABELS

VALID_EXPORT_FORMATS = {"pdf", "epub", "html", "docx", "prc", "txt"}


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


def validate_model_source_lang(model_spec: dict, source_lang: str) -> None:
    if source_lang not in model_spec.get("supported_source_langs", ["auto", "vi_convert", "zh", "en"]):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Mô hình {model_spec['label']} chỉ hỗ trợ Tiếng Trung gốc và Tiếng Anh, "
                "không hỗ trợ dịch truyện Convert Hán Việt. Vui lòng chọn Gemini hoặc Gemma 4."
            ),
        )


def validate_preset_id(model_preset: Optional[str], env_ai_config: tuple[str, str, str]) -> Optional[str]:
    if model_preset is None or not model_preset.strip():
        return None
    clean_id = model_preset.strip()
    valid_ids = {p["id"] for p in get_model_presets(env_ai_config=env_ai_config)}
    if clean_id not in valid_ids:
        raise HTTPException(status_code=400, detail=f"Mô hình dịch '{clean_id}' không hợp lệ.")
    return clean_id


def validate_lang_and_genre(source_lang: str, genre: str) -> tuple[str, str]:
    clean_lang = (source_lang or "").strip()
    clean_genre = (genre or "").strip()
    if clean_lang not in SOURCE_LANG_LABELS:
        raise HTTPException(status_code=400, detail=f"Ngôn ngữ gốc '{clean_lang}' không hợp lệ.")
    if clean_genre not in GENRE_LABELS:
        raise HTTPException(status_code=400, detail=f"Thể loại '{clean_genre}' không hợp lệ.")
    return clean_lang, clean_genre


def validate_polish_mode_value(polish_mode: Optional[str]) -> str:
    clean = (polish_mode or "").strip()
    if clean and clean not in VALID_POLISH_MODES:
        raise HTTPException(status_code=400, detail=f"Chế độ Pass 2 '{clean}' không hợp lệ.")
    return clean


def validate_custom_notes_value(custom_notes: Optional[str]) -> Optional[str]:
    if custom_notes is None:
        return None
    cleaned = sanitize_text_for_llm(custom_notes, escape_xml_delimiters=False).strip()
    if len(cleaned) > MAX_CUSTOM_NOTES_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Ghi chú nhân vật & quy tắc vượt quá giới hạn {MAX_CUSTOM_NOTES_CHARS:,} ký tự.",
        )
    return cleaned


def resolve_provider_api_key(
    model_spec: dict,
    *,
    get_env_api_key_fn: Callable[[str], str] = get_env_api_key,
) -> str:
    """Resolve runtime API key for the selected preset, defaulting local endpoints to 'ollama'."""
    provider = model_spec["provider"]
    base_url = model_spec["base_url"]
    resolved_key = get_env_api_key_fn(provider)
    if provider == "openai_compatible" and base_url and not resolved_key:
        resolved_key = "ollama"
    if not resolved_key and not base_url:
        raise HTTPException(
            status_code=400,
            detail="Chưa cấu hình API Key ở máy chủ (.env). Vui lòng thiết lập GEMINI_API_KEY hoặc OPENAI_API_KEY trong file .env.",
        )
    return resolved_key


def resolve_polish_spec(
    polish_mode: Optional[str],
    model_spec: dict,
    provided_key: str = "",
    *,
    get_env_ai_config_fn: Callable[[], tuple[str, str, str]] = get_env_ai_config,
    get_env_api_key_fn: Callable[[str], str] = get_env_api_key,
) -> tuple[str, Optional[dict], str]:
    clean_mode = (polish_mode or "").strip()
    if model_spec.get("prompt_profile") != "hunyuan_mt" or clean_mode not in VALID_POLISH_MODES:
        return "", None, ""
    polish_spec = resolve_model_preset(clean_mode, env_ai_config=get_env_ai_config_fn())
    p_provider = polish_spec["provider"]
    p_base_url = polish_spec["base_url"]
    if p_provider == model_spec.get("provider") and provided_key.strip():
        p_key = provided_key.strip()
    else:
        p_key = get_env_api_key_fn(p_provider)
    if p_provider == "openai_compatible" and p_base_url and not p_key:
        p_key = "ollama"
    if not p_key and not p_base_url:
        raise HTTPException(
            status_code=400,
            detail="Chưa cấu hình API Key ở máy chủ (.env) cho mô hình nhuận sắc Pass 2. Vui lòng thiết lập GEMINI_API_KEY trong .env hoặc chọn Gemma 3 4B / Gemma 4 local.",
        )
    return clean_mode, polish_spec, p_key


def safe_filename(name: str, ext: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", (name or "truyen-da-dich").strip())
    cleaned = cleaned[:100].strip("._ ") or "truyen-da-dich"
    return f"{cleaned}.{ext}"


_INTERNAL_JOB_FIELDS = (
    "base_url",
    "file_checksum",
    "glossary_json",
    "selected_units_json",
    "skipped_units_json",
)


def sanitize_public_job(job: dict) -> dict:
    """Strip internal backend/DB fields (e.g. base_url, checksums) before returning job JSON to clients."""
    clean = dict(job)
    for key in _INTERNAL_JOB_FIELDS:
        clean.pop(key, None)
    return clean
