from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.config import resolve_model_preset
from app.schemas import (
    TranslateTextRequest,
    resolve_polish_spec,
    resolve_provider_api_key,
    validate_custom_notes_value,
    validate_lang_and_genre,
    validate_model_source_lang,
    validate_polish_mode_value,
    validate_preset_id,
)
from app.security import MAX_TEXT_RAW_CHARS, redact_sensitive_error, sanitize_text_for_llm
from app.storage import count_words_and_tokens
from app.translator import detect_source_language, translate_text

router = APIRouter()
_TEXT_STREAM_SEMAPHORE = threading.Semaphore(3)


def _prepare_translate_text(payload: TranslateTextRequest) -> dict:
    import app.main as main_mod

    raw_text = payload.text or ""
    if len(raw_text) > MAX_TEXT_RAW_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Văn bản gốc vượt quá giới hạn {MAX_TEXT_RAW_CHARS:,} ký tự thô.",
        )

    clean = sanitize_text_for_llm(raw_text, escape_xml_delimiters=False).strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Vui lòng nhập đoạn văn bản cần dịch.")

    word_count, approx_token_count = count_words_and_tokens([clean])
    if word_count == 0:
        raise HTTPException(status_code=400, detail="Vui lòng nhập đoạn văn bản cần dịch.")

    max_words = main_mod.get_text_translation_max_words()
    if word_count > max_words:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Văn bản dài {word_count:,} từ/ký tự Hán, vượt giới hạn {max_words:,} của tab Dịch Văn Bản. "
                "Vui lòng chuyển sang tab 'Dịch File Truyện' để dịch văn bản dài."
            ),
        )

    source_lang, genre = validate_lang_and_genre(payload.source_lang, payload.genre)
    effective_lang = detect_source_language([clean]) if source_lang == "auto" else source_lang

    env_ai_cfg = main_mod.get_env_ai_config()
    preset_id = validate_preset_id(payload.model_preset, env_ai_cfg)
    model_spec = resolve_model_preset(preset_id, env_ai_config=env_ai_cfg)
    validate_model_source_lang(model_spec, effective_lang)

    clean_polish_mode = validate_polish_mode_value(payload.polish_mode)
    clean_notes = validate_custom_notes_value(payload.custom_notes) or ""

    resolved_key = resolve_provider_api_key(model_spec, get_env_api_key_fn=main_mod.get_env_api_key)
    _, polish_spec, polish_api_key = resolve_polish_spec(
        clean_polish_mode,
        model_spec,
        get_env_ai_config_fn=main_mod.get_env_ai_config,
        get_env_api_key_fn=main_mod.get_env_api_key,
    )

    return {
        "clean": clean,
        "clean_notes": clean_notes,
        "word_count": word_count,
        "approx_token_count": approx_token_count,
        "effective_lang": effective_lang,
        "genre": genre,
        "model_spec": model_spec,
        "provider": model_spec["provider"],
        "model": model_spec["model"],
        "base_url": model_spec["base_url"],
        "resolved_key": resolved_key,
        "polish_spec": polish_spec,
        "polish_api_key": polish_api_key,
    }


@router.post("/api/translate-text")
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
            custom_notes=prep["clean_notes"],
            prompt_profile=model_spec["prompt_profile"],
            sampling_options=model_spec.get("sampling_options"),
            model_spec=model_spec,
            polish_spec=prep["polish_spec"],
            polish_api_key=prep["polish_api_key"],
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=redact_sensitive_error(str(exc))) from exc
    elapsed_seconds = round(time.perf_counter() - t0, 2)

    return {
        "translated_text": result["translated_text"],
        "footnotes_text": result["footnotes_text"],
        "detected_source_lang": result["detected_source_lang"],
        "word_count": prep["word_count"],
        "approx_token_count": prep["approx_token_count"],
        "chunks_used": result["chunks_used"],
        "elapsed_seconds": elapsed_seconds,
        "tokens_per_sec": result.get("tokens_per_sec"),
        "output_tokens": result.get("output_tokens", 0),
    }


@router.post("/api/translate-text/stream")
async def translate_text_stream_endpoint(payload: TranslateTextRequest, request: Request):
    prep = _prepare_translate_text(payload)
    if not _TEXT_STREAM_SEMAPHORE.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="Đang có quá nhiều lượt dịch văn bản đồng thời. Vui lòng chờ một lượt hoàn tất.",
        )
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
                custom_notes=prep["clean_notes"],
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
                    "tokens_per_sec": result.get("tokens_per_sec"),
                    "output_tokens": result.get("output_tokens", 0),
                }
            )
        except InterruptedError:
            pass
        except Exception as exc:
            elapsed_seconds = round(time.perf_counter() - t0, 2)
            event_q.put(
                {
                    "type": "error",
                    "detail": redact_sensitive_error(str(exc)),
                    "elapsed_seconds": elapsed_seconds,
                }
            )
        finally:
            event_q.put(None)
            _TEXT_STREAM_SEMAPHORE.release()

    worker_thread = threading.Thread(
        target=_run_stream,
        name="text-stream-translator",
        daemon=True,
    )
    try:
        worker_thread.start()
    except Exception:
        _TEXT_STREAM_SEMAPHORE.release()
        raise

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
