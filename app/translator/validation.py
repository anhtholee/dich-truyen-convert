from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from app.prompt_profiles import LiteraryLLMProfile
from app.text_utils import CJK_LANG_RE


@dataclass
class TranslationChunkResult:
    translated_title: str
    translated_text: str
    footnotes_text: str
    glossary_updates: dict[str, dict[str, str]]
    retries_used: int = 0


_LITERARY_PROFILE = LiteraryLLMProfile()


def _build_system_prompt(
    genre: str,
    include_footnotes: bool,
    source_lang: str = "vi_convert",
    include_title: bool = True,
    include_glossary: bool = True,
) -> str:
    return _LITERARY_PROFILE.build_system_prompt(
        genre,
        include_footnotes,
        source_lang=source_lang,
        include_title=include_title,
        include_glossary=include_glossary,
    )


def validate_chunk_translation(
    source_chunk: str,
    translated_text: str,
    source_lang: str = "vi_convert",
) -> Optional[str]:
    """Validate translated text is non-empty, untagged, and not suspiciously truncated or untranslated."""
    src_clean = (source_chunk or "").strip()
    tr_clean = (translated_text or "").strip()
    if not tr_clean:
        return "Bản dịch trả về bị rỗng"
    upper = tr_clean.upper()
    if "<TRANSLATION>" in upper or "<GLOSSARY_JSON>" in upper:
        return "Bản dịch còn lẫn thẻ kỹ thuật từ AI"
    if source_lang == "zh":
        src_cjk = len(CJK_LANG_RE.findall(src_clean))
        tr_non_ws = len(re.sub(r"\s+", "", tr_clean))
        if src_cjk >= 150 and tr_non_ws < max(100, int(src_cjk * 0.65)):
            return (
                f"Bản dịch quá ngắn hoặc bị cắt cụt so với bản gốc "
                f"(gốc: {src_cjk} chữ Hán, dịch: {tr_non_ws} ký tự)"
            )
        src_paras = [p for p in re.split(r"\n+", src_clean) if p.strip()]
        tr_paras = [p for p in re.split(r"\n+", tr_clean) if p.strip()]
        allowed_para_drop = max(1, int(len(src_paras) * 0.12))
        if src_cjk >= 250 and len(src_paras) >= 5 and len(tr_paras) < len(src_paras) - allowed_para_drop:
            return (
                f"Bản dịch quá ngắn hoặc bị cắt cụt so với bản gốc "
                f"(gốc: {len(src_paras)} đoạn, dịch: {len(tr_paras)} đoạn)"
            )
        if src_cjk < 150 and len(src_clean) >= 500 and len(tr_clean) < max(120, int(len(src_clean) * 0.35)):
            return (
                f"Bản dịch quá ngắn hoặc bị cắt cụt so với bản gốc "
                f"(gốc: {len(src_clean)} ký tự, dịch: {len(tr_clean)} ký tự)"
            )
        cjk_left = len(CJK_LANG_RE.findall(tr_clean))
        if cjk_left > max(15, int(len(tr_clean) * 0.15)):
            return f"Bản dịch còn sót nhiều chữ Hán chưa được dịch (còn {cjk_left} chữ Hán)"
    elif len(src_clean) >= 500 and len(tr_clean) < max(120, int(len(src_clean) * 0.35)):
        return (
            f"Bản dịch quá ngắn hoặc bị cắt cụt so với bản gốc "
            f"(gốc: {len(src_clean)} ký tự, dịch: {len(tr_clean)} ký tự)"
        )
    return None


def _parse_llm_response(raw: str, fallback_title: str, include_footnotes: bool) -> TranslationChunkResult:
    parsed = _LITERARY_PROFILE.parse_chunk_response(
        raw,
        fallback_title=fallback_title,
        include_footnotes=include_footnotes,
    )
    return TranslationChunkResult(
        translated_title=parsed.translated_title,
        translated_text=parsed.translated_text,
        footnotes_text=parsed.footnotes_text,
        glossary_updates=parsed.glossary_updates,
    )


class OllamaTimeoutError(RuntimeError):
    """Raised when a local Ollama generation exceeds wall-clock or stall limits."""


def _is_non_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, OllamaTimeoutError):
        return True
    msg = str(exc).lower()
    non_retry_markers = (
        "ollama mất quá nhiều thời gian",
        "api_key_invalid",
        "api key not valid",
        "invalid api key",
        "incorrect api key",
        "authentication",
        "unauthorized",
        "permission_denied",
        "invalid_api_key",
        "prepayment credits are depleted",
        "credits are depleted",
        "payment required",
        "insufficient_quota",
        "402 resource_exhausted",
        "status code: 401",
        "error code: 401",
        "status code: 402",
        "error code: 402",
        " 401 ",
        " 402 ",
        " 403 ",
        "model_not_found",
        "does not exist",
        "không kết nối được tới ollama",
        "chưa tìm thấy mô hình",
        "connection refused",
        "connecterror",
        "failed to establish a new connection",
        "winerror 10061",
    )
    if any(m in msg for m in non_retry_markers):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in {400, 401, 402, 403, 404}:
        # Client/auth/billing/model errors won't resolve in short backoff retries
        return True
    return False
