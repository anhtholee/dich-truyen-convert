from __future__ import annotations

import json
import math
import threading
import time
from typing import Any, Callable, Optional

import httpx
from google.genai import types as genai_types
from openai import OpenAI

from app.config import (
    get_ollama_native_chat_url,
    get_ollama_runtime_config,
    is_local_ollama_url,
)
from app.security import redact_sensitive_error
from app.translator.language import _approx_token_count
from app.translator.metrics import get_active_speed_tracker
from app.translator.validation import OllamaTimeoutError

GEMINI_TIMEOUT_MS = 90_000
_LEGACY_25_THINKING_BUDGETS = {
    "minimal": 0,
    "low": 1024,
    "medium": 4096,
    "high": 8192,
    "xhigh": 16384,
}

_OLLAMA_STICKY_LOCK = threading.Lock()
_OLLAMA_STICKY_NUM_CTX: dict[tuple[str, str], int] = {}


def _reset_ollama_sticky_ctx() -> None:
    """Clear per-model sticky num_ctx cache (primarily for deterministic unit testing)."""
    with _OLLAMA_STICKY_LOCK:
        _OLLAMA_STICKY_NUM_CTX.clear()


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
    import app.translator as _pkg

    resolved_level = (thinking_level or _pkg.get_gemini_thinking_level()).strip().lower()
    thinking_config = _build_gemini_thinking_config(model, resolved_level)
    t0 = time.perf_counter()
    with _pkg.genai.Client(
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
    elapsed = max(0.001, time.perf_counter() - t0)
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Mô hình Gemini trả về nội dung rỗng.")
    tracker = get_active_speed_tracker()
    if tracker is not None:
        usage = getattr(response, "usage_metadata", None)
        out_tokens = getattr(usage, "candidates_token_count", None) if usage is not None else None
        if not isinstance(out_tokens, int) or isinstance(out_tokens, bool) or out_tokens <= 0:
            out_tokens = _approx_token_count(text)
        tracker.record_completion(out_tokens, elapsed)
    return text


def _call_openai_compatible(
    *,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: Optional[str],
    user_prompt: str,
    sampling_options: Optional[dict[str, Any]] = None,
    stop_event: Optional[threading.Event] = None,
    on_token: Optional[Callable[[str], None]] = None,
) -> str:
    if stop_event and stop_event.is_set():
        raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.")

    clean_base = base_url.strip()
    kwargs: dict[str, Any] = {"api_key": api_key or "ollama", "timeout": 180.0}
    if clean_base:
        kwargs["base_url"] = clean_base
    client = OpenAI(**kwargs)
    try:
        return _execute_openai_chat(
            client=client,
            clean_base=clean_base,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            sampling_options=sampling_options,
            stop_event=stop_event,
            on_token=on_token,
        )
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def _execute_openai_chat(
    *,
    client: Any,
    clean_base: str,
    model: str,
    system_prompt: Optional[str],
    user_prompt: str,
    sampling_options: Optional[dict[str, Any]] = None,
    stop_event: Optional[threading.Event] = None,
    on_token: Optional[Callable[[str], None]] = None,
) -> str:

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
    if opts.get("seed") is not None and int(opts["seed"]) >= 0:
        req_kwargs["seed"] = int(opts["seed"])
    if opts.get("extra_body"):
        req_kwargs["extra_body"] = dict(opts["extra_body"])

    def _raise_friendly_local_error(exc: Exception) -> None:
        msg = str(exc).lower()
        is_ollama = is_local_ollama_url(clean_base)
        is_local = is_ollama or any(tok in clean_base.lower() for tok in ("localhost", "127.0.0.1", "::1", "host.docker.internal"))
        if is_local:
            if any(tok in msg for tok in ("connect", "refused", "10061", "newconnectionerror")):
                if is_ollama:
                    raise RuntimeError(
                        "Không kết nối được tới Ollama. Vui lòng khởi động Ollama trước khi dịch."
                    ) from exc
                raise RuntimeError(
                    "Không kết nối được tới máy chủ AI cục bộ (llama-server / OpenAI-compatible). "
                    "Vui lòng khởi động llama-server trước khi dịch."
                ) from exc
            if getattr(exc, "status_code", None) == 404 or "not found" in msg or " 404" in msg:
                if is_ollama:
                    raise RuntimeError(
                        f"Chưa tìm thấy mô hình '{model}' trong Ollama. Hãy chạy lệnh: ollama pull {model}"
                    ) from exc
                raise RuntimeError(
                    f"Máy chủ AI cục bộ không tìm thấy mô hình '{model}' hoặc endpoint /v1/chat/completions."
                ) from exc
        raise exc

    use_stream = on_token is not None or stop_event is not None
    tracker = get_active_speed_tracker()
    t0 = time.perf_counter()

    if use_stream:
        stream_kwargs = {**req_kwargs, "stream": True, "stream_options": {"include_usage": True}}
        try:
            stream = client.chat.completions.create(**stream_kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if "stream_options" in msg or getattr(exc, "status_code", None) in {400, 422}:
                stream_kwargs.pop("stream_options", None)
                try:
                    stream = client.chat.completions.create(**stream_kwargs)
                except Exception as exc2:
                    _raise_friendly_local_error(exc2)
            else:
                _raise_friendly_local_error(exc)

        parts: list[str] = []
        usage_tokens: Optional[int] = None
        if tracker is not None:
            tracker.reset_stream()
        try:
            for chunk in stream:
                if stop_event and stop_event.is_set():
                    close_fn = getattr(stream, "close", None)
                    if callable(close_fn):
                        close_fn()
                    raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.")
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    ct = getattr(chunk_usage, "completion_tokens", None)
                    if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                        usage_tokens = ct
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                tok = getattr(delta, "content", None) if delta is not None else None
                if tok:
                    parts.append(tok)
                    if tracker is not None:
                        tracker.record_stream_token()
                    if on_token is not None:
                        on_token(tok)
        except InterruptedError:
            if tracker is not None:
                tracker.reset_stream()
            raise
        except Exception as exc:
            if tracker is not None:
                tracker.reset_stream()
            _raise_friendly_local_error(exc)
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        elapsed = max(0.001, time.perf_counter() - t0)
        content = "".join(parts)
        if not content:
            if tracker is not None:
                tracker.reset_stream()
            raise RuntimeError("Mô hình OpenAI-compatible trả về nội dung rỗng.")
        if tracker is not None:
            out_tokens = usage_tokens if usage_tokens is not None else _approx_token_count(content)
            tracker.record_completion(out_tokens, elapsed)
        return content

    try:
        response = client.chat.completions.create(**req_kwargs)
    except Exception as exc:
        _raise_friendly_local_error(exc)
    elapsed = max(0.001, time.perf_counter() - t0)

    choices = getattr(response, "choices", None) or []
    if not choices or not choices[0].message or not choices[0].message.content:
        raise RuntimeError("Mô hình OpenAI-compatible trả về nội dung rỗng.")
    content = choices[0].message.content
    if tracker is not None:
        usage = getattr(response, "usage", None)
        out_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
        if not isinstance(out_tokens, int) or isinstance(out_tokens, bool) or out_tokens <= 0:
            out_tokens = _approx_token_count(content)
        tracker.record_completion(out_tokens, elapsed)
    return content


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


def _resolve_sticky_num_ctx(chat_url: str, model: str, effective_num_ctx: int, base_num_ctx: int) -> int:
    """Keep num_ctx stable per (endpoint, model) up to 4096 so alternating calls do not thrash KV cache."""
    sticky_cap = max(base_num_ctx, 4096)
    ctx_key = (chat_url, model)
    with _OLLAMA_STICKY_LOCK:
        prev_ctx = _OLLAMA_STICKY_NUM_CTX.get(ctx_key, 0)
        if prev_ctx > effective_num_ctx and prev_ctx <= sticky_cap:
            return prev_ctx
        if effective_num_ctx <= sticky_cap and effective_num_ctx > prev_ctx:
            _OLLAMA_STICKY_NUM_CTX[ctx_key] = effective_num_ctx
    return effective_num_ctx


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
    import app.translator as _pkg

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
    effective_num_ctx = _resolve_sticky_num_ctx(chat_url, model, effective_num_ctx, base_num_ctx)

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

    client = _pkg.httpx.Client(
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

    tracker = get_active_speed_tracker()
    parts: list[str] = []
    thinking_chars = 0
    eval_count: Optional[int] = None
    eval_duration_ns: Optional[int] = None
    attempt_start = time.perf_counter()
    try:
        for _think_try in range(2):
            parts.clear()
            thinking_chars = 0
            eval_count = None
            eval_duration_ns = None
            attempt_start = time.perf_counter()
            if tracker is not None:
                tracker.reset_stream()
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
                        raise RuntimeError(f"Lỗi Ollama ({resp.status_code}): {redact_sensitive_error(err_body)}")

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
                            if tracker is not None:
                                tracker.record_stream_token()
                            if on_token:
                                on_token(delta)

                        if obj.get("done"):
                            raw_ec = obj.get("eval_count")
                            raw_ed = obj.get("eval_duration")
                            if isinstance(raw_ec, int) and not isinstance(raw_ec, bool) and raw_ec > 0:
                                eval_count = raw_ec
                            if isinstance(raw_ed, int) and not isinstance(raw_ed, bool) and raw_ed > 0:
                                eval_duration_ns = raw_ed
                            break
            if not retry_without_think:
                break
    except InterruptedError:
        if tracker is not None:
            tracker.reset_stream()
        raise
    except OllamaTimeoutError:
        if tracker is not None:
            tracker.reset_stream()
        raise
    except httpx.ConnectError as exc:
        if tracker is not None:
            tracker.reset_stream()
        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.") from exc
        raise RuntimeError(
            "Không kết nối được tới Ollama. Vui lòng khởi động Ollama trước khi dịch."
        ) from exc
    except httpx.TimeoutException as exc:
        if tracker is not None:
            tracker.reset_stream()
        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.") from exc
        raise OllamaTimeoutError(
            f"Ollama mất quá nhiều thời gian cho '{model}' (vượt giới hạn {int(total_timeout)}s mỗi đoạn / "
            f"{int(stall_timeout)}s không có token mới). Nếu dùng CPU hãy chọn mô hình nhẹ hơn hoặc tăng OLLAMA_TIMEOUT_SECONDS trong .env."
        ) from exc
    except Exception as exc:
        if tracker is not None:
            tracker.reset_stream()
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
        if tracker is not None:
            tracker.reset_stream()
        raise InterruptedError("Đã tạm dừng/hủy theo yêu cầu.")

    content = "".join(parts)
    if not content:
        if tracker is not None:
            tracker.reset_stream()
        if thinking_chars > 0:
            raise RuntimeError(
                f"Mô hình '{model}' đã dùng hết giới hạn token cho phần suy nghĩ (thinking) nên chưa xuất nội dung trả lời."
            )
        raise RuntimeError("Mô hình Ollama trả về nội dung rỗng.")
    if tracker is not None:
        if eval_count is not None and eval_duration_ns is not None:
            tracker.record_completion(eval_count, float(eval_duration_ns) / 1_000_000_000.0)
        else:
            out_tokens = eval_count if eval_count is not None else _approx_token_count(content)
            tracker.record_completion(out_tokens, max(0.001, time.perf_counter() - attempt_start))
    return content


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
    import app.translator as _pkg

    clean_base = base_url.strip()
    if provider == "gemini":
        return _pkg._call_gemini(
            api_key=api_key.strip(),
            model=model.strip(),
            system_prompt=system_prompt or "",
            user_prompt=user_prompt,
        )
    if is_local_ollama_url(clean_base):
        return _pkg._call_ollama_native(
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
    return _pkg._call_openai_compatible(
        api_key=api_key.strip(),
        base_url=clean_base,
        model=model.strip(),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        sampling_options=sampling_options,
        stop_event=stop_event,
        on_token=on_token,
    )
