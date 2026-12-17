from __future__ import annotations

import threading
from typing import Any, Callable, Optional

from app.prompt_profiles import get_prompt_profile
from app.splitter import split_long_chapter_for_llm
from app.translator.glossary import merge_glossary
from app.translator.language import detect_source_language
from app.translator.metrics import SpeedTracker, track_translation_speed


def translate_text(
    *,
    text: str,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    source_lang: str = "auto",
    genre: str = "auto",
    include_footnotes: bool = True,
    custom_notes: str = "",
    prompt_profile: str = "literary_llm",
    sampling_options: Optional[dict[str, Any]] = None,
    model_spec: Optional[dict[str, Any]] = None,
    polish_spec: Optional[dict[str, Any]] = None,
    polish_api_key: str = "",
    stop_event: Optional[threading.Event] = None,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Translate an arbitrary text snippet or chapter directly, chunking internally if needed."""
    import app.translator as _pkg

    clean = (text or "").strip()
    if not clean:
        raise ValueError("Vui lòng nhập đoạn văn bản cần dịch.")

    effective_lang = detect_source_language([clean]) if source_lang == "auto" else source_lang
    max_chars = _pkg.get_max_chunk_chars(effective_lang, model_spec)
    chunks = split_long_chapter_for_llm(clean, max_chars=max_chars)
    if not chunks:
        raise ValueError("Vui lòng nhập đoạn văn bản cần dịch.")

    profile = get_prompt_profile(prompt_profile)
    eff_footnotes = include_footnotes and profile.supports_footnotes
    glossary: dict[str, Any] = {"characters": {}, "terms": {}}
    translated_parts: list[str] = []
    footnote_parts: list[str] = []
    previous_tail = ""
    total_chunks = len(chunks)
    tracker = SpeedTracker()

    with track_translation_speed(tracker):
        if on_event:
            on_event({
                "type": "start",
                "detected_source_lang": effective_lang,
                "total_chunks": total_chunks,
            })

        for idx, sub in enumerate(chunks, start=1):
            if stop_event and stop_event.is_set():
                raise InterruptedError("Đã hủy yêu cầu dịch.")
            if on_event:
                on_event({
                    "type": "chunk_start",
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                })

            def _on_attempt_start(attempt: int) -> None:
                if attempt > 0 and on_event:
                    on_event({
                        "type": "chunk_reset",
                        "chunk_index": idx,
                        "total_chunks": total_chunks,
                        "attempt": attempt,
                    })

            def _on_token(tok: str) -> None:
                if on_event:
                    ev: dict[str, Any] = {
                        "type": "delta",
                        "chunk_index": idx,
                        "text": tok,
                    }
                    tps = tracker.current_tokens_per_sec()
                    if tps is not None:
                        ev["tokens_per_sec"] = tps
                    on_event(ev)

            chunk_title = "Văn bản" if total_chunks == 1 else f"Văn bản (đoạn {idx}/{total_chunks})"
            need_glossary_for_chunk = profile.supports_glossary and total_chunks > 1 and idx < total_chunks
            res = _pkg.translate_chunk_with_retry(
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                genre=genre,
                include_footnotes=eff_footnotes,
                title=chunk_title,
                source_chunk=sub,
                glossary=glossary,
                source_lang=effective_lang,
                custom_notes=custom_notes,
                previous_tail=previous_tail,
                prompt_profile=prompt_profile,
                sampling_options=sampling_options,
                stop_event=stop_event,
                on_token=_on_token if on_event else None,
                on_attempt_start=_on_attempt_start if on_event else None,
                include_title=False,
                include_glossary=need_glossary_for_chunk,
            )
            if profile.supports_glossary:
                glossary = merge_glossary(glossary, res.glossary_updates)

            final_chunk_text = res.translated_text
            if polish_spec and prompt_profile == "hunyuan_mt":
                if on_event:
                    polish_ev: dict[str, Any] = {
                        "type": "polish_start",
                        "chunk_index": idx,
                        "total_chunks": total_chunks,
                        "polisher_label": polish_spec.get("label", ""),
                    }
                    tps = tracker.current_tokens_per_sec()
                    if tps is not None:
                        polish_ev["tokens_per_sec"] = tps
                    on_event(polish_ev)
                final_chunk_text = _pkg.polish_vietnamese_translation(
                    draft_text=res.translated_text,
                    provider=polish_spec["provider"],
                    model=polish_spec["model"],
                    base_url=polish_spec["base_url"],
                    api_key=polish_api_key,
                    source_text=sub,
                    source_lang=effective_lang,
                    genre=genre,
                    custom_notes=custom_notes,
                    previous_tail=previous_tail,
                    sampling_options=polish_spec.get("sampling_options"),
                    stop_event=stop_event,
                    on_token=_on_token if on_event else None,
                )

            translated_parts.append(final_chunk_text)
            if eff_footnotes and res.footnotes_text.strip():
                footnote_parts.append(res.footnotes_text.strip())
            previous_tail = final_chunk_text[-300:]

            if on_event:
                done_ev: dict[str, Any] = {
                    "type": "chunk_done",
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "chunk_text": final_chunk_text,
                    "translated_text": "\n\n".join(translated_parts),
                    "footnotes_text": "\n".join(footnote_parts),
                }
                tps = tracker.current_tokens_per_sec()
                if tps is not None:
                    done_ev["tokens_per_sec"] = tps
                on_event(done_ev)

    return {
        "translated_text": "\n\n".join(translated_parts),
        "footnotes_text": "\n".join(footnote_parts),
        "detected_source_lang": effective_lang,
        "chunks_used": total_chunks,
        "tokens_per_sec": tracker.final_tokens_per_sec(),
        "output_tokens": tracker.completed_tokens,
    }
