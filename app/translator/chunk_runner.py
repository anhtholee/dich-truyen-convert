from __future__ import annotations

import random
import threading
from typing import Any, Callable, Optional

from app.config import MAX_RETRIES, get_ollama_runtime_config, is_local_ollama_url
from app.prompt_profiles import get_prompt_profile
from app.splitter import split_long_chapter_for_llm
from app.text_utils import CJK_LANG_RE
from app.translator.glossary import _format_glossary, merge_glossary
from app.translator.language import _normalize_blank_lines
from app.translator.validation import (
    TranslationChunkResult,
    _is_non_retryable_error,
    validate_chunk_translation,
)


def _build_retry_sampling(
    sampling_options: Optional[dict[str, Any]],
    attempt: int,
) -> dict[str, Any]:
    """Bump local Ollama seed and temperature slightly on retries so truncation is not repeated verbatim."""
    attempt_sampling = dict(sampling_options or {})
    runtime_cfg = get_ollama_runtime_config()
    base_seed = attempt_sampling.get("seed")
    if base_seed is None:
        base_seed = runtime_cfg.get("seed")
    if base_seed is not None and int(base_seed) >= 0:
        attempt_sampling["seed"] = int(base_seed) + attempt
    base_temp = float(attempt_sampling.get("temperature", runtime_cfg["temperature"]))
    attempt_sampling["temperature"] = max(base_temp, 0.35)
    return attempt_sampling


def _execute_with_retry(
    fn: Callable[[int], Any],
    *,
    max_retries: int = MAX_RETRIES,
    stop_event: Optional[threading.Event] = None,
    on_retry: Optional[Callable[[int, int, float, str], None]] = None,
) -> Any:
    import app.translator as _pkg

    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã tạm dừng theo yêu cầu.")
        try:
            return fn(attempt)
        except InterruptedError:
            raise
        except Exception as exc:
            last_error = exc
            if _is_non_retryable_error(exc) or attempt >= max_retries:
                raise RuntimeError(f"Lỗi gọi API ({type(exc).__name__}): {exc}") from exc

            delay = min(45.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.2))
            if on_retry:
                on_retry(attempt + 1, max_retries, delay, str(exc))

            # Interruptible sleep so pause responds immediately
            slept = 0.0
            while slept < delay:
                if stop_event and stop_event.is_set():
                    raise InterruptedError("Đã tạm dừng trong khi chờ retry.")
                step = min(0.4, delay - slept)
                _pkg.time.sleep(step)
                slept += step

    raise RuntimeError(f"Thất bại sau {max_retries} lần thử lại: {last_error}")


def translate_chunk_with_retry(
    *,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    genre: str,
    include_footnotes: bool,
    title: str,
    source_chunk: str,
    glossary: dict[str, Any],
    source_lang: str = "vi_convert",
    custom_notes: str = "",
    previous_tail: str = "",
    prompt_profile: str = "literary_llm",
    sampling_options: Optional[dict[str, Any]] = None,
    stop_event: Optional[threading.Event] = None,
    on_retry: Optional[Callable[[int, int, float, str], None]] = None,
    on_token: Optional[Callable[[str], None]] = None,
    on_attempt_start: Optional[Callable[[int], None]] = None,
    include_title: bool = True,
    include_glossary: Optional[bool] = None,
    _split_depth: int = 2,
) -> TranslationChunkResult:
    import app.translator as _pkg

    if not api_key.strip() and not base_url.strip():
        raise ValueError("Chưa cung cấp API Key cho mô hình AI.")

    normalized_chunk = _normalize_blank_lines(source_chunk)
    profile = get_prompt_profile(prompt_profile)
    eff_glossary = profile.supports_glossary if include_glossary is None else (bool(include_glossary) and profile.supports_glossary)
    eff_footnotes = bool(include_footnotes) and profile.supports_footnotes
    glossary_text = _format_glossary(glossary, source_chunk=normalized_chunk) if eff_glossary else ""
    prompt_payload = profile.build_chunk_prompt(
        genre=genre,
        include_footnotes=eff_footnotes,
        title=title,
        source_chunk=normalized_chunk,
        glossary_text=glossary_text,
        source_lang=source_lang,
        custom_notes=custom_notes,
        previous_tail=previous_tail,
        include_title=include_title,
        include_glossary=eff_glossary,
    )
    is_local_ollama = provider != "gemini" and is_local_ollama_url(base_url)
    is_plain_text_stream = (profile.name in {"hunyuan_mt", "compact_local_llm"}) or (
        not include_title and not eff_footnotes and not eff_glossary
    )
    stream_token_cb = on_token if (on_token and is_plain_text_stream) else None

    def _run_once(attempt: int) -> TranslationChunkResult:
        if on_attempt_start:
            on_attempt_start(attempt)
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
            source_chunk=normalized_chunk,
            source_lang=source_lang,
            is_title=False,
            stop_event=stop_event,
            on_token=stream_token_cb,
        )
        parsed = profile.parse_chunk_response(
            raw,
            fallback_title=title,
            include_footnotes=include_footnotes,
        )
        invalid_reason = validate_chunk_translation(
            normalized_chunk,
            parsed.translated_text,
            source_lang=source_lang,
        )
        if invalid_reason:
            raise RuntimeError(f"Bản dịch không hợp lệ: {invalid_reason}")
        return TranslationChunkResult(
            translated_title=parsed.translated_title,
            translated_text=parsed.translated_text,
            footnotes_text=parsed.footnotes_text,
            glossary_updates=parsed.glossary_updates,
            retries_used=attempt,
        )

    effective_max_retries = 1 if is_local_ollama else MAX_RETRIES
    try:
        return _execute_with_retry(
            _run_once,
            max_retries=effective_max_retries,
            stop_event=stop_event,
            on_retry=on_retry,
        )
    except RuntimeError as exc:
        src_stripped = (source_chunk or "").strip()
        err_str = str(exc)
        is_splittable_invalid = ("Bản dịch quá ngắn" in err_str) or ("sót nhiều chữ Hán" in err_str)
        if _split_depth > 0 and is_splittable_invalid and len(src_stripped) >= 200:
            half_max = max(140, len(src_stripped) // 2)
            sub_parts = split_long_chapter_for_llm(src_stripped, max_chars=half_max)
            if len(sub_parts) >= 2:
                if on_attempt_start:
                    on_attempt_start(1)
                sub_texts: list[str] = []
                sub_footnotes: list[str] = []
                sub_glossary = glossary
                acc_updates: dict[str, dict[str, str]] = {"characters": {}, "terms": {}}
                sub_prev_tail = previous_tail
                sub_title = title
                total_retries = 1
                for sub_idx, sub_part in enumerate(sub_parts):
                    if sub_idx > 0 and stream_token_cb:
                        stream_token_cb("\n\n")
                    sub_res = _pkg.translate_chunk_with_retry(
                        provider=provider,
                        model=model,
                        base_url=base_url,
                        api_key=api_key,
                        genre=genre,
                        include_footnotes=eff_footnotes,
                        title=title,
                        source_chunk=sub_part,
                        glossary=sub_glossary,
                        source_lang=source_lang,
                        custom_notes=custom_notes,
                        previous_tail=sub_prev_tail,
                        prompt_profile=prompt_profile,
                        sampling_options=sampling_options,
                        stop_event=stop_event,
                        on_retry=on_retry,
                        on_token=on_token,
                        on_attempt_start=None,
                        include_title=(include_title and sub_idx == 0),
                        include_glossary=(eff_glossary and sub_idx < len(sub_parts) - 1),
                        _split_depth=_split_depth - 1,
                    )
                    if sub_idx == 0 and sub_res.translated_title:
                        sub_title = sub_res.translated_title
                    sub_texts.append(sub_res.translated_text.strip())
                    if eff_footnotes and sub_res.footnotes_text.strip():
                        sub_footnotes.append(sub_res.footnotes_text.strip())
                    if profile.supports_glossary:
                        sub_glossary = merge_glossary(sub_glossary, sub_res.glossary_updates)
                        acc_updates = merge_glossary(acc_updates, sub_res.glossary_updates)
                    sub_prev_tail = sub_res.translated_text[-300:]
                    total_retries += sub_res.retries_used
                return TranslationChunkResult(
                    translated_title=sub_title,
                    translated_text="\n\n".join(p for p in sub_texts if p),
                    footnotes_text="\n".join(f for f in sub_footnotes if f),
                    glossary_updates=acc_updates,
                    retries_used=total_retries,
                )
        raise


def translate_book_metadata(
    *,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    title: str,
    author: str = "",
    source_lang: str = "vi_convert",
    genre: str = "auto",
    custom_notes: str = "",
    prompt_profile: str = "literary_llm",
    sampling_options: Optional[dict[str, Any]] = None,
    stop_event: Optional[threading.Event] = None,
) -> tuple[str, str]:
    """Translate/normalize the novel's title and author into smooth Vietnamese."""
    import app.translator as _pkg

    clean_title = (title or "").strip()
    clean_author = (author or "").strip()
    if (not clean_title or clean_title in {"(anonymous)", "Truyện đã dịch"}) and not clean_author:
        return clean_title, clean_author
    if not api_key.strip() and not base_url.strip():
        raise ValueError("Chưa cung cấp API Key cho mô hình AI.")

    profile = get_prompt_profile(prompt_profile)
    prompt_payload = profile.build_title_prompt(
        title=clean_title,
        author=clean_author,
        source_lang=source_lang,
        genre=genre,
        custom_notes=custom_notes,
    )

    def _run_meta(_attempt: int) -> tuple[str, str]:
        raw = _pkg._invoke_llm(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            system_prompt=prompt_payload.system_prompt,
            user_prompt=prompt_payload.user_prompt,
            sampling_options=sampling_options,
            source_chunk=clean_title,
            source_lang=source_lang,
            is_title=True,
            stop_event=stop_event,
        )
        tr_title, tr_author = profile.parse_title_response(
            raw,
            fallback_title=clean_title,
            fallback_author=clean_author,
        )
        if profile.needs_separate_chapter_title_call and clean_author and CJK_LANG_RE.search(clean_author):
            author_payload = profile.build_title_prompt(
                title=clean_author,
                author="",
                source_lang=source_lang,
                genre=genre,
                custom_notes=custom_notes,
            )
            raw_author = _pkg._invoke_llm(
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                system_prompt=author_payload.system_prompt,
                user_prompt=author_payload.user_prompt,
                sampling_options=sampling_options,
                source_chunk=clean_author,
                source_lang=source_lang,
                is_title=True,
                stop_event=stop_event,
            )
            tr_author, _ = profile.parse_title_response(
                raw_author,
                fallback_title=clean_author,
                fallback_author="",
            )
        if source_lang == "zh" and CJK_LANG_RE.search(tr_title):
            raise RuntimeError("Tên truyện tiếng Trung chưa được dịch hết sang tiếng Việt.")
        return tr_title.strip() or clean_title, (tr_author.strip() or clean_author)

    meta_retries = 1 if (provider != "gemini" and is_local_ollama_url(base_url)) else 2
    return _execute_with_retry(_run_meta, max_retries=meta_retries, stop_event=stop_event)
