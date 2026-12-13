from __future__ import annotations

import json
import math
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import httpx
from google import genai
from google.genai import types as genai_types
from openai import OpenAI

from app.config import (
    MAX_RETRIES,
    get_gemini_thinking_level,
    get_max_chunk_chars,
    get_ollama_native_chat_url,
    get_ollama_runtime_config,
    is_local_ollama_url,
)
from app.prompt_profiles import (
    GENRE_LABELS,
    SOURCE_LANG_LABELS,
    LiteraryLLMProfile,
    build_polish_prompt,
    extract_tag as _extract_tag,
    get_prompt_profile,
    strip_think_tags,
)
from app.splitter import split_long_chapter_for_llm

_CJK_LANG_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ"
    r"àáạảãầấậẩẫằắặẳẵ"
    r"èéẹẻẽềếệểễ"
    r"ìíịỉĩ"
    r"òóọỏõồốộổỗờớợởỡ"
    r"ùúụủũừứựửữ"
    r"ỳýỵỷỹ"
    r"ÀÁẠẢÃẦẤẬẨẪẰẮẶẲẴ"
    r"ÈÉẸẺẼỀẾỆỂỄ"
    r"ÌÍỊỈĨ"
    r"ÒÓỌỎÕỒỐỘỔỖỜỚỢỞỠ"
    r"ÙÚỤỦŨỪỨỰỬỮ"
    r"ỲÝỴỶỸ]"
)
_LATIN_ASCII_RE = re.compile(r"[A-Za-z]")
_OLLAMA_STICKY_LOCK = threading.Lock()
_OLLAMA_STICKY_NUM_CTX: dict[tuple[str, str], int] = {}


def _reset_ollama_sticky_ctx() -> None:
    """Clear per-model sticky num_ctx cache (primarily for deterministic unit testing)."""
    with _OLLAMA_STICKY_LOCK:
        _OLLAMA_STICKY_NUM_CTX.clear()


def detect_source_language(texts: Iterable[str]) -> str:
    """Detect whether source novel text is raw Chinese ('zh'), English ('en'), or Vietnamese convert ('vi_convert')."""
    sampled_chars = 0
    cjk_count = 0
    vi_count = 0
    latin_count = 0

    for text in texts:
        if not text:
            continue
        remaining = 25000 - sampled_chars
        if remaining <= 0:
            break
        snippet = text[:remaining]
        non_ws = len(re.sub(r"\s+", "", snippet))
        if non_ws == 0:
            continue
        sampled_chars += non_ws
        cjk_count += len(_CJK_LANG_RE.findall(snippet))
        vi_count += len(_VI_DIACRITIC_RE.findall(snippet))
        latin_count += len(_LATIN_ASCII_RE.findall(snippet))

    total_letters = cjk_count + vi_count + latin_count
    if total_letters == 0:
        return "vi_convert"
    cjk_ratio = cjk_count / total_letters
    if (cjk_count >= 2 and cjk_ratio >= 0.30) or (cjk_count >= 20 and cjk_ratio >= 0.15):
        return "zh"
    if vi_count >= 1 and (vi_count / max(1, latin_count + vi_count)) >= 0.04:
        return "vi_convert"
    if latin_count >= 3:
        return "en"
    if cjk_count > 0:
        return "zh"
    return "vi_convert"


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


def _select_relevant_glossary_items(
    entries: dict[str, str],
    source_chunk: str,
    recent_limit: int,
) -> list[tuple[str, str]]:
    """Return every entry appearing in source_chunk plus up to recent_limit recent entries."""
    if not entries:
        return []
    src_lower = (source_chunk or "").lower()
    matched: list[tuple[str, str]] = []
    matched_keys: set[str] = set()
    if src_lower:
        for k, v in entries.items():
            if k.lower() in src_lower:
                matched.append((k, v))
                matched_keys.add(k)

    recent: list[tuple[str, str]] = []
    if recent_limit > 0:
        for k, v in reversed(list(entries.items())):
            if k not in matched_keys:
                recent.append((k, v))
                if len(recent) >= recent_limit:
                    break
        recent.reverse()

    return matched + recent


def _format_glossary(glossary: dict[str, Any], source_chunk: str = "") -> str:
    chars = glossary.get("characters") or {}
    terms = glossary.get("terms") or {}
    if not chars and not terms:
        return ""
    lines: list[str] = []
    selected_chars = _select_relevant_glossary_items(chars, source_chunk, recent_limit=6)
    selected_terms = _select_relevant_glossary_items(terms, source_chunk, recent_limit=4)
    if selected_chars:
        lines.append("Nhân vật & Xưng hô:")
        for k, v in selected_chars:
            lines.append(f"- {k}: {v}")
    if selected_terms:
        lines.append("Thuật ngữ:")
        for k, v in selected_terms:
            lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def _merge_glossary_bucket(
    existing: dict[str, Any],
    incoming: dict[str, Any],
) -> dict[str, str]:
    """Merge new entries without ever evicting or overwriting first-seen canonical keys."""
    merged: dict[str, str] = {}
    seen_lower: set[str] = set()
    for k, v in (existing or {}).items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs:
            merged[ks] = vs
            seen_lower.add(ks.lower())

    for k, v in (incoming or {}).items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs and ks.lower() not in seen_lower:
            merged[ks] = vs
            seen_lower.add(ks.lower())
    return merged


def merge_glossary(base: dict[str, Any], updates: dict[str, dict[str, str]]) -> dict[str, Any]:
    merged_chars = _merge_glossary_bucket(base.get("characters") or {}, updates.get("characters") or {})
    merged_terms = _merge_glossary_bucket(base.get("terms") or {}, updates.get("terms") or {})
    return {"characters": merged_chars, "terms": merged_terms}


def _normalize_blank_lines(text: str) -> str:
    """Normalize line endings and collapse 3+ consecutive newlines so local models do not stop early."""
    normalized = re.sub(r"\r\n?", "\n", text or "")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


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
        src_cjk = len(_CJK_LANG_RE.findall(src_clean))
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
        cjk_left = len(_CJK_LANG_RE.findall(tr_clean))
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


GEMINI_TIMEOUT_MS = 90_000
_LEGACY_25_THINKING_BUDGETS = {
    "minimal": 0,
    "low": 1024,
    "medium": 4096,
    "high": 8192,
    "xhigh": 16384,
}


def _build_gemini_thinking_config(model: str, level: str) -> genai_types.ThinkingConfig:
    normalized = (level or "minimal").strip().lower()
    if model.strip().lower().startswith("gemini-2.5"):
        budget = _LEGACY_25_THINKING_BUDGETS.get(normalized, 0)
        return genai_types.ThinkingConfig(thinking_budget=budget)
    thinking_enum = getattr(
        genai_types.ThinkingLevel,
        normalized.upper(),
        genai_types.ThinkingLevel.MINIMAL,
    )
    return genai_types.ThinkingConfig(thinking_level=thinking_enum)


def _call_gemini(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    thinking_level: Optional[str] = None,
) -> str:
    resolved_level = (thinking_level or get_gemini_thinking_level()).strip().lower()
    thinking_config = _build_gemini_thinking_config(model, resolved_level)
    with genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
    ) as client:
        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.35,
                thinking_config=thinking_config,
            ),
        )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Mô hình Gemini trả về nội dung rỗng.")
    return text


def _call_openai_compatible(
    *,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: Optional[str],
    user_prompt: str,
    sampling_options: Optional[dict[str, Any]] = None,
) -> str:
    clean_base = base_url.strip()
    kwargs: dict[str, Any] = {"api_key": api_key or "ollama", "timeout": 180.0}
    if clean_base:
        kwargs["base_url"] = clean_base
    client = OpenAI(**kwargs)

    messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt})

    opts = sampling_options or {}
    req_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(opts.get("temperature", 0.35)),
    }
    if opts.get("top_p") is not None:
        req_kwargs["top_p"] = float(opts["top_p"])
    if opts.get("extra_body"):
        req_kwargs["extra_body"] = dict(opts["extra_body"])

    try:
        response = client.chat.completions.create(**req_kwargs)
    except Exception as exc:
        msg = str(exc).lower()
        is_local = any(tok in clean_base.lower() for tok in ("localhost", "127.0.0.1", "11434"))
        if is_local:
            if any(tok in msg for tok in ("connect", "refused", "10061", "newconnectionerror")):
                raise RuntimeError(
                    f"Không kết nối được tới Ollama tại {clean_base}. Vui lòng khởi động Ollama trước khi dịch."
                ) from exc
            if getattr(exc, "status_code", None) == 404 or "not found" in msg or " 404" in msg:
                raise RuntimeError(
                    f"Chưa tìm thấy mô hình '{model}' trong Ollama. Hãy chạy lệnh: ollama pull {model}"
                ) from exc
        raise

    choices = getattr(response, "choices", None) or []
    if not choices or not choices[0].message or not choices[0].message.content:
        raise RuntimeError("Mô hình OpenAI-compatible trả về nội dung rỗng.")
    return choices[0].message.content


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_LANG_RE.findall(text))
    non_cjk = max(0, len(text) - cjk)
    return max(1, int(math.ceil(cjk * 1.1 + non_cjk / 3.2)))


def _compute_ollama_limits(
    system_prompt: Optional[str],
    user_prompt: str,
    source_chunk: str,
    source_lang: str,
    base_num_ctx: int,
    is_title: bool = False,
) -> tuple[int, int]:
    """Compute balanced (num_ctx, num_predict) for local Ollama CPU and GPU setups."""
    if is_title:
        num_predict = 128
    elif source_lang == "zh":
        num_predict = max(256, int(len(source_chunk) * 2.8) + 128)
    else:
        num_predict = max(256, int(len(source_chunk) * 0.80) + 220)

    prompt_est = _approx_token_count(system_prompt or "") + _approx_token_count(user_prompt) + 64
    needed_ctx = prompt_est + num_predict + 128
    if needed_ctx <= base_num_ctx:
        effective_num_ctx = base_num_ctx
    else:
        max_cap = max(base_num_ctx, 8192)
        rounded = int(math.ceil(needed_ctx / 512.0) * 512)
        effective_num_ctx = min(max_cap, rounded)
        num_predict = min(num_predict, max(256, effective_num_ctx - prompt_est))
    return effective_num_ctx, num_predict


def _call_ollama_native(
    *,
    base_url: str,
    model: str,
    system_prompt: Optional[str],
    user_prompt: str,
    sampling_options: Optional[dict[str, Any]] = None,
    source_chunk: str = "",
    source_lang: str = "vi_convert",
    is_title: bool = False,
    stop_event: Optional[threading.Event] = None,
    on_token: Optional[Callable[[str], None]] = None,
) -> str:
    if stop_event and stop_event.is_set():
        raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.")

    chat_url = get_ollama_native_chat_url(base_url)
    runtime_cfg = get_ollama_runtime_config()
    total_timeout = float(runtime_cfg["timeout_seconds"])
    stall_timeout = float(runtime_cfg["stall_timeout_seconds"])
    base_num_ctx = int(runtime_cfg["num_ctx"])
    keep_alive = runtime_cfg["keep_alive"]
    num_threads = runtime_cfg["num_threads"]

    effective_num_ctx, num_predict = _compute_ollama_limits(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        source_chunk=source_chunk,
        source_lang=source_lang,
        base_num_ctx=base_num_ctx,
        is_title=is_title,
    )
    # Keep num_ctx stable per (endpoint, model) up to 4096 so alternating title/short/long calls do not thrash Ollama's KV cache.
    sticky_cap = max(base_num_ctx, 4096)
    ctx_key = (chat_url, model)
    with _OLLAMA_STICKY_LOCK:
        prev_ctx = _OLLAMA_STICKY_NUM_CTX.get(ctx_key, 0)
        if prev_ctx > effective_num_ctx and prev_ctx <= sticky_cap:
            effective_num_ctx = prev_ctx
        elif effective_num_ctx <= sticky_cap and effective_num_ctx > prev_ctx:
            _OLLAMA_STICKY_NUM_CTX[ctx_key] = effective_num_ctx

    messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt})

    opts = sampling_options or {}
    ollama_options: dict[str, Any] = {
        "temperature": float(opts.get("temperature", runtime_cfg["temperature"])),
        "top_p": float(opts.get("top_p", runtime_cfg["top_p"])),
        "top_k": int(opts.get("top_k", runtime_cfg["top_k"])),
        "num_ctx": effective_num_ctx,
        "num_predict": num_predict,
    }
    extra_body = opts.get("extra_body") or {}
    repeat_penalty = opts.get("repeat_penalty", extra_body.get("repeat_penalty", runtime_cfg["repeat_penalty"]))
    if repeat_penalty is not None:
        ollama_options["repeat_penalty"] = float(repeat_penalty)
    seed = opts.get("seed", runtime_cfg["seed"])
    if seed is not None and int(seed) >= 0:
        ollama_options["seed"] = int(seed)
    if num_threads is not None:
        ollama_options["num_thread"] = int(num_threads)

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": keep_alive,
        "options": ollama_options,
    }
    if "think" in opts and opts["think"] is not None:
        payload["think"] = bool(opts["think"])
    elif any(tok in (model or "").lower() for tok in ("gemma4", "gemma-4", "qwen3", "deepseek-r1")):
        payload["think"] = False

    client = httpx.Client(
        timeout=httpx.Timeout(connect=10.0, read=stall_timeout, write=30.0, pool=10.0)
    )
    done_event = threading.Event()
    watcher_thread: Optional[threading.Thread] = None

    if stop_event is not None:
        def _watch_stop() -> None:
            while not done_event.is_set():
                if stop_event.wait(0.15):
                    try:
                        client.close()
                    except Exception:
                        pass
                    return

        watcher_thread = threading.Thread(
            target=_watch_stop,
            name="ollama-stop-watcher",
            daemon=True,
        )
        watcher_thread.start()

    parts: list[str] = []
    thinking_chars = 0
    try:
        for _think_try in range(2):
            parts.clear()
            thinking_chars = 0
            retry_without_think = False
            with client.stream("POST", chat_url, json=payload) as resp:
                if resp.status_code == 404:
                    resp.read()
                    raise RuntimeError(
                        f"Chưa tìm thấy mô hình '{model}' trong Ollama. Hãy chạy lệnh: ollama pull {model}"
                    )
                if resp.status_code >= 400:
                    err_body = resp.read().decode("utf-8", errors="replace").strip()
                    if (
                        "think" in payload
                        and _think_try == 0
                        and ("does not support thinking" in err_body.lower() or "unknown field" in err_body.lower())
                    ):
                        payload.pop("think", None)
                        retry_without_think = True
                    else:
                        raise RuntimeError(f"Lỗi Ollama ({resp.status_code}): {err_body}")

                if not retry_without_think:
                    deadline = time.monotonic() + total_timeout
                    for raw_line in resp.iter_lines():
                        if stop_event and stop_event.is_set():
                            raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.")
                        if time.monotonic() > deadline:
                            raise OllamaTimeoutError(
                                f"Ollama mất quá nhiều thời gian cho '{model}' (vượt giới hạn {int(total_timeout)}s mỗi đoạn; "
                                f"chờ token tối đa {int(stall_timeout)}s). Hãy thử giảm độ dài đoạn, dùng mô hình nhẹ hơn, "
                                f"hoặc tăng OLLAMA_TIMEOUT_SECONDS trong .env."
                            )
                        if not raw_line:
                            continue
                        try:
                            obj = json.loads(raw_line)
                        except json.JSONDecodeError:
                            continue

                        if obj.get("error"):
                            err_msg = str(obj["error"])
                            if "not found" in err_msg.lower():
                                raise RuntimeError(
                                    f"Chưa tìm thấy mô hình '{model}' trong Ollama. Hãy chạy lệnh: ollama pull {model}"
                                )
                            raise RuntimeError(f"Lỗi Ollama: {err_msg}")

                        msg_obj = obj.get("message") or {}
                        thinking_delta = msg_obj.get("thinking") or ""
                        if thinking_delta:
                            thinking_chars += len(thinking_delta)
                        delta = msg_obj.get("content") or ""
                        if delta:
                            parts.append(delta)
                            if on_token:
                                on_token(delta)

                        if obj.get("done"):
                            break
            if not retry_without_think:
                break
    except InterruptedError:
        raise
    except OllamaTimeoutError:
        raise
    except httpx.ConnectError as exc:
        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.") from exc
        raise RuntimeError(
            f"Không kết nối được tới Ollama tại {base_url}. Vui lòng khởi động Ollama trước khi dịch."
        ) from exc
    except httpx.TimeoutException as exc:
        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.") from exc
        raise OllamaTimeoutError(
            f"Ollama mất quá nhiều thời gian cho '{model}' (vượt giới hạn {int(total_timeout)}s mỗi đoạn / "
            f"{int(stall_timeout)}s không có token mới). Nếu dùng CPU hãy chọn mô hình nhẹ hơn hoặc tăng OLLAMA_TIMEOUT_SECONDS trong .env."
        ) from exc
    except Exception as exc:
        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.") from exc
        raise
    finally:
        done_event.set()
        try:
            client.close()
        except Exception:
            pass
        if watcher_thread is not None:
            watcher_thread.join(timeout=0.5)

    if stop_event and stop_event.is_set():
        raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.")

    content = "".join(parts)
    if not content:
        if thinking_chars > 0:
            raise RuntimeError(
                f"Mô hình '{model}' đã dùng hết giới hạn token cho phần suy nghĩ (thinking) nên chưa xuất nội dung trả lời."
            )
        raise RuntimeError("Mô hình Ollama trả về nội dung rỗng.")
    return content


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

        raw = _invoke_llm(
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
                    sub_res = translate_chunk_with_retry(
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


def _invoke_llm(
    *,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    system_prompt: Optional[str],
    user_prompt: str,
    sampling_options: Optional[dict[str, Any]] = None,
    source_chunk: str = "",
    source_lang: str = "vi_convert",
    is_title: bool = False,
    stop_event: Optional[threading.Event] = None,
    on_token: Optional[Callable[[str], None]] = None,
) -> str:
    clean_base = base_url.strip()
    if provider == "gemini":
        return _call_gemini(
            api_key=api_key.strip(),
            model=model.strip(),
            system_prompt=system_prompt or "",
            user_prompt=user_prompt,
        )
    if is_local_ollama_url(clean_base):
        return _call_ollama_native(
            base_url=clean_base,
            model=model.strip(),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            sampling_options=sampling_options,
            source_chunk=source_chunk,
            source_lang=source_lang,
            is_title=is_title,
            stop_event=stop_event,
            on_token=on_token,
        )
    return _call_openai_compatible(
        api_key=api_key.strip(),
        base_url=clean_base,
        model=model.strip(),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        sampling_options=sampling_options,
    )


def _execute_with_retry(
    fn: Callable[[int], Any],
    *,
    max_retries: int = MAX_RETRIES,
    stop_event: Optional[threading.Event] = None,
    on_retry: Optional[Callable[[int, int, float, str], None]] = None,
) -> Any:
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
                time.sleep(step)
                slept += step

    raise RuntimeError(f"Thất bại sau {max_retries} lần thử lại: {last_error}")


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
        raw = _invoke_llm(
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
        if profile.needs_separate_chapter_title_call and clean_author and _CJK_LANG_RE.search(clean_author):
            author_payload = profile.build_title_prompt(
                title=clean_author,
                author="",
                source_lang=source_lang,
                genre=genre,
                custom_notes=custom_notes,
            )
            raw_author = _invoke_llm(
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
        if source_lang == "zh" and _CJK_LANG_RE.search(tr_title):
            raise RuntimeError("Tên truyện tiếng Trung chưa được dịch hết sang tiếng Việt.")
        return tr_title.strip() or clean_title, (tr_author.strip() or clean_author)

    meta_retries = 1 if (provider != "gemini" and is_local_ollama_url(base_url)) else 2
    return _execute_with_retry(_run_meta, max_retries=meta_retries, stop_event=stop_event)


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
            part = polish_vietnamese_translation(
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

    # Local small models (e.g. gemma3:4b) tend to drop late paragraphs when polishing long multi-paragraph bilingual inputs at once.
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
        raw = _invoke_llm(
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
    clean = (text or "").strip()
    if not clean:
        raise ValueError("Vui lòng nhập đoạn văn bản cần dịch.")

    effective_lang = detect_source_language([clean]) if source_lang == "auto" else source_lang
    max_chars = get_max_chunk_chars(effective_lang, model_spec)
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
                on_event({
                    "type": "delta",
                    "chunk_index": idx,
                    "text": tok,
                })

        chunk_title = "Văn bản" if total_chunks == 1 else f"Văn bản (đoạn {idx}/{total_chunks})"
        need_glossary_for_chunk = profile.supports_glossary and total_chunks > 1 and idx < total_chunks
        res = translate_chunk_with_retry(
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
                on_event({
                    "type": "polish_start",
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "polisher_label": polish_spec.get("label", ""),
                })
            final_chunk_text = polish_vietnamese_translation(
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
            on_event({
                "type": "chunk_done",
                "chunk_index": idx,
                "total_chunks": total_chunks,
                "chunk_text": final_chunk_text,
                "translated_text": "\n\n".join(translated_parts),
                "footnotes_text": "\n".join(footnote_parts),
            })

    return {
        "translated_text": "\n\n".join(translated_parts),
        "footnotes_text": "\n".join(footnote_parts),
        "detected_source_lang": effective_lang,
        "chunks_used": total_chunks,
    }
