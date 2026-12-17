from __future__ import annotations

import time

import httpx
from google import genai

from app.config import get_gemini_thinking_level, get_max_chunk_chars
from app.prompt_profiles import (
    GENRE_LABELS,
    SOURCE_LANG_LABELS,
    LiteraryLLMProfile,
    build_polish_prompt,
    extract_tag as _extract_tag,
    get_prompt_profile,
    strip_think_tags,
)
from app.text_utils import CJK_LANG_RE as _CJK_LANG_RE
from app.translator.chunk_runner import (
    _build_retry_sampling,
    _execute_with_retry,
    translate_book_metadata,
    translate_chunk_with_retry,
)
from app.translator.glossary import (
    _format_glossary,
    _merge_glossary_bucket,
    _select_relevant_glossary_items,
    merge_glossary,
)
from app.translator.language import (
    _approx_token_count,
    _normalize_blank_lines,
    detect_source_language,
)
from app.translator.metrics import (
    SpeedTracker,
    get_active_speed_tracker,
    track_translation_speed,
)
from app.translator.polish import (
    _align_source_slice,
    _split_polish_batches,
    polish_vietnamese_translation,
)
from app.translator.providers import (
    GEMINI_TIMEOUT_MS,
    _build_gemini_thinking_config,
    _call_gemini,
    _call_ollama_native,
    _call_openai_compatible,
    _compute_ollama_limits,
    _invoke_llm,
    _reset_ollama_sticky_ctx,
)
from app.translator.text_pipeline import translate_text
from app.translator.validation import (
    OllamaTimeoutError,
    TranslationChunkResult,
    _build_system_prompt,
    _is_non_retryable_error,
    _parse_llm_response,
    validate_chunk_translation,
)

__all__ = [
    "GEMINI_TIMEOUT_MS",
    "GENRE_LABELS",
    "SOURCE_LANG_LABELS",
    "LiteraryLLMProfile",
    "OllamaTimeoutError",
    "SpeedTracker",
    "TranslationChunkResult",
    "_CJK_LANG_RE",
    "_align_source_slice",
    "_approx_token_count",
    "_build_gemini_thinking_config",
    "_build_retry_sampling",
    "_build_system_prompt",
    "_call_gemini",
    "_call_ollama_native",
    "_call_openai_compatible",
    "_compute_ollama_limits",
    "_execute_with_retry",
    "_extract_tag",
    "_format_glossary",
    "_invoke_llm",
    "_is_non_retryable_error",
    "_merge_glossary_bucket",
    "_normalize_blank_lines",
    "_parse_llm_response",
    "_reset_ollama_sticky_ctx",
    "_select_relevant_glossary_items",
    "_split_polish_batches",
    "build_polish_prompt",
    "detect_source_language",
    "genai",
    "get_gemini_thinking_level",
    "get_max_chunk_chars",
    "get_active_speed_tracker",
    "get_prompt_profile",
    "httpx",
    "merge_glossary",
    "polish_vietnamese_translation",
    "strip_think_tags",
    "time",
    "track_translation_speed",
    "translate_book_metadata",
    "translate_chunk_with_retry",
    "translate_text",
    "validate_chunk_translation",
]
