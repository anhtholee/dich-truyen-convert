from __future__ import annotations

import math
import re
import threading
from typing import Any, Callable, Optional

from app.config import is_local_ollama_url
from app.prompt_profiles import build_polish_prompt, strip_think_tags
from app.translator.chunk_runner import _build_retry_sampling, _execute_with_retry
from app.translator.language import _normalize_blank_lines


def _align_source_slice(src_paras: list[str], start: int, end: int, total_draft: int) -> str:
    """Align paragraph slice [start, end) of the Vietnamese draft back to the Chinese source paragraphs."""
    if not src_paras:
        return ""
    if len(src_paras) == total_draft:
        return "\n\n".join(src_paras[start:end])
    s_idx = max(0, int(start * len(src_paras) / max(1, total_draft)) - 1)
    e_idx = min(len(src_paras), int(math.ceil(end * len(src_paras) / max(1, total_draft))) + 1)
    return "\n\n".join(src_paras[s_idx:e_idx])


def _split_polish_batches(
    draft_paras: list[str],
    src_paras: list[str],
    max_chars: int,
) -> list[tuple[str, str]]:
    """Group draft paragraphs into size-capped batches paired with aligned source paragraphs."""
    ranges: list[tuple[int, int]] = []
    start = 0
    cur_len = 0
    for idx, para in enumerate(draft_paras):
        add_len = len(para) + (2 if idx > start else 0)
        if idx > start and cur_len + add_len > max_chars:
            ranges.append((start, idx))
            start = idx
            cur_len = len(para)
        else:
            cur_len += add_len
    if start < len(draft_paras):
        ranges.append((start, len(draft_paras)))
    total_draft = len(draft_paras)
    return [
        ("\n\n".join(draft_paras[s:e]), _align_source_slice(src_paras, s, e, total_draft))
        for s, e in ranges
    ]


def polish_vietnamese_translation(
    *,
    draft_text: str,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    source_text: str = "",
    source_lang: str = "zh",
    genre: str = "auto",
    custom_notes: str = "",
    previous_tail: str = "",
    sampling_options: Optional[dict[str, Any]] = None,
    stop_event: Optional[threading.Event] = None,
    on_token: Optional[Callable[[str], None]] = None,
    _split_depth: int = 1,
    _allow_batching: bool = True,
) -> str:
    """Pass 2 editor: cross-check source to convert Pinyin/mistranslated names to Hán Việt, unify pronouns, and polish flow."""
    import app.translator as _pkg

    clean_draft = _normalize_blank_lines(draft_text)
    if not clean_draft:
        return clean_draft
    if not api_key.strip() and not base_url.strip():
        raise ValueError("Chưa cung cấp API Key cho mô hình nhuận sắc Pass 2.")

    clean_source = _normalize_blank_lines(source_text)
    is_local_ollama = provider != "gemini" and is_local_ollama_url(base_url)
    draft_paras = [p for p in re.split(r"\n+", clean_draft) if p.strip()]
    src_paras = [p for p in re.split(r"\n+", clean_source) if p.strip()]

    def _run_batches(
        batches: list[tuple[str, str]],
        *,
        child_split_depth: int,
    ) -> str:
        polished_parts: list[str] = []
        running_tail = previous_tail
        for idx, (b_draft, b_source) in enumerate(batches):
            if idx > 0 and on_token and is_local_ollama:
                on_token("\n\n")
            part = _pkg.polish_vietnamese_translation(
                draft_text=b_draft,
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                source_text=b_source,
                source_lang=source_lang,
                genre=genre,
                custom_notes=custom_notes,
                previous_tail=running_tail,
                sampling_options=sampling_options,
                stop_event=stop_event,
                on_token=on_token,
                _split_depth=child_split_depth,
                _allow_batching=False,
            )
            polished_parts.append(part)
            running_tail = part[-300:]
        return "\n\n".join(p for p in polished_parts if p)

    # Local small models tend to drop late paragraphs when polishing long multi-paragraph bilingual inputs at once.
    if _allow_batching and is_local_ollama and len(clean_draft) > 850 and len(draft_paras) >= 4:
        batches = _split_polish_batches(draft_paras, src_paras, max_chars=750)
        if len(batches) >= 2:
            return _run_batches(batches, child_split_depth=_split_depth)

    prompt_payload = build_polish_prompt(
        draft_text=clean_draft,
        source_text=clean_source,
        source_lang=source_lang,
        genre=genre,
        custom_notes=custom_notes,
        previous_tail=previous_tail,
    )

    def _run_polish(attempt: int) -> str:
        attempt_sampling = sampling_options
        if attempt > 0 and is_local_ollama:
            attempt_sampling = _build_retry_sampling(sampling_options, attempt)
        raw = _pkg._invoke_llm(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            system_prompt=prompt_payload.system_prompt,
            user_prompt=prompt_payload.user_prompt,
            sampling_options=attempt_sampling,
            source_chunk=clean_draft,
            source_lang="vi_convert",
            is_title=False,
            stop_event=stop_event,
            on_token=on_token if is_local_ollama else None,
        )
        cleaned = strip_think_tags(raw)
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
        cleaned = re.sub(
            r"^(?:Bản\s+(?:dịch|sửa|nhuận\s+sắc)(?:\s+tiếng\s+Việt)?[:：]\s*|Kết\s+quả[:：]\s*)",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if not cleaned:
            raise RuntimeError("Mô hình Pass 2 trả về nội dung rỗng.")
        if len(clean_draft) >= 120 and len(cleaned) < max(60, int(len(clean_draft) * 0.78)):
            raise RuntimeError("Bản nhuận sắc Pass 2 bị cắt cụt so với bản nháp.")
        cleaned_paras = [p for p in re.split(r"\n+", cleaned) if p.strip()]
        allowed_polish_drop = max(1, int(len(draft_paras) * 0.12))
        if len(draft_paras) >= 4 and (
            len(cleaned_paras) < len(draft_paras) - allowed_polish_drop
            or (len(cleaned_paras) < len(draft_paras) and len(cleaned) < int(len(clean_draft) * 0.88))
        ):
            raise RuntimeError(
                f"Bản nhuận sắc Pass 2 bị cắt cụt so với bản nháp "
                f"(nháp: {len(draft_paras)} đoạn, sửa: {len(cleaned_paras)} đoạn)."
            )
        return cleaned

    max_retries = 1 if is_local_ollama else 2
    try:
        return _execute_with_retry(_run_polish, max_retries=max_retries, stop_event=stop_event)
    except RuntimeError as exc:
        if "bị cắt cụt" in str(exc) and _split_depth > 0 and len(draft_paras) >= 2:
            mid = len(draft_paras) // 2
            total_draft = len(draft_paras)
            halves = [
                ("\n\n".join(draft_paras[:mid]), _align_source_slice(src_paras, 0, mid, total_draft)),
                ("\n\n".join(draft_paras[mid:]), _align_source_slice(src_paras, mid, total_draft, total_draft)),
            ]
            return _run_batches(halves, child_split_depth=_split_depth - 1)
        raise
