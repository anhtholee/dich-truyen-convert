from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from google import genai
from google.genai import types as genai_types
from openai import OpenAI

from app.config import MAX_GLOSSARY_ENTRIES, MAX_RETRIES, load_skill_rules


GENRE_LABELS = {
    "auto": "Tự động nhận diện thể loại từ nội dung",
    "tien_hiep": "Tiên hiệp / Huyền huyễn (văn phong cổ kính, tráng lệ, Hán Việt chuẩn xác)",
    "kiem_hiep": "Kiếm hiệp / Cổ trang (hào sảng, giang hồ, cổ phong tự nhiên)",
    "quyen_muu": "Quyền mưu / Lịch sử (uy nghiêm, súc tích, chuẩn mực triều chính)",
    "do_thi": "Đô thị / Đời thường / Hài hước (tự nhiên, gãy gọn, khẩu ngữ đời thường)",
    "ngon_tinh": "Ngôn tình / Tâm lý (tinh tế, giàu cảm xúc, mượt mà)",
    "khoa_huyen": "Khoa huyễn / Mạt thế (mạch lạc, dứt khoát, thuật ngữ hiện đại)",
}


@dataclass
class TranslationChunkResult:
    translated_title: str
    translated_text: str
    footnotes_text: str
    glossary_updates: dict[str, dict[str, str]]
    retries_used: int = 0


def _build_system_prompt(genre: str, include_footnotes: bool) -> str:
    skill_rules = load_skill_rules()
    genre_desc = GENRE_LABELS.get(genre, GENRE_LABELS["auto"])
    footnote_instruction = (
        "4. Trong thẻ <FOOTNOTES>...</FOOTNOTES>, liệt kê và giải thích ngắn gọn bằng gạch đầu dòng các thành ngữ, điển cố, tên kinh sách, chức quan hoặc thuật ngữ đặc thù thực sự cần thiết để người đọc hiểu sâu hơn (nếu không có thuật ngữ nào cần chú giải thì để trống bên trong thẻ)."
        if include_footnotes
        else "4. Không xuất chú giải: để trống hoàn toàn thẻ <FOOTNOTES></FOOTNOTES>."
    )

    return f"""Bạn là chuyên gia dịch thuật và biên tập tiểu thuyết Trung Quốc (chuyển từ bản Hán Việt convert thô sang tiếng Việt văn học mượt mà, chuẩn mực).

Dưới đây là tài liệu hướng dẫn chuyên môn bắt buộc phải tuân thủ:
---
{skill_rules}
---

QUY TẮC BỔ SUNG CHO LẦN DỊCH NÀY:
1. Thể loại ưu tiên: {genre_desc}.
2. Xử lý triệt để văn phong convert: loại bỏ "đích, địa, liễu, tại, bả, một cái..." thừa thãi; đảo trật tự ngữ pháp cho thuần Việt; chia đoạn hợp lý, xuống dòng mỗi khi đổi người nói, dùng dấu câu tiếng Việt chuẩn.
3. Không tự ý cắt xén tình tiết, không bỏ sót câu văn, không bình luận ngoài lề.
{footnote_instruction}
5. BẮT BUỘC trả về đúng cấu trúc thẻ sau (không thêm markdown code fence bọc ngoài):
<TITLE>Tiêu đề chương đã dịch mượt (nếu đầu vào không có tiêu đề riêng thì giữ nguyên hoặc ghi ngắn gọn)</TITLE>
<TRANSLATION>
Toàn bộ nội dung đã dịch mượt...
</TRANSLATION>
<FOOTNOTES>
Các chú giải (nếu bật và có thuật ngữ cần giải thích, ngược lại để trống)
</FOOTNOTES>
<GLOSSARY_JSON>
{{"characters": {{"Tên nhân vật": "Vai vế / xưng hô (vd: Ta - Ngươi, Huynh - Đệ)"}}, "terms": {{"Từ Hán Việt / thuật ngữ": "Cách dịch thống nhất"}}}}
</GLOSSARY_JSON>
Chỉ đưa vào <GLOSSARY_JSON> những nhân vật hoặc thuật ngữ quan trọng MỚI xuất hiện hoặc cần giữ cố định cho các chương sau (tối đa 10 mục mới mỗi lần)."""


def _format_glossary(glossary: dict[str, Any]) -> str:
    chars = glossary.get("characters") or {}
    terms = glossary.get("terms") or {}
    if not chars and not terms:
        return "(Chưa có thuật ngữ/nhân vật nào được ghi nhận)"
    lines: list[str] = []
    if chars:
        lines.append("Nhân vật & Xưng hô:")
        for k, v in list(chars.items())[-35:]:
            lines.append(f"- {k}: {v}")
    if terms:
        lines.append("Thuật ngữ cố định:")
        for k, v in list(terms.items())[-25:]:
            lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def merge_glossary(base: dict[str, Any], updates: dict[str, dict[str, str]]) -> dict[str, Any]:
    merged_chars = dict(base.get("characters") or {})
    merged_terms = dict(base.get("terms") or {})

    for k, v in (updates.get("characters") or {}).items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs:
            merged_chars[ks] = vs

    for k, v in (updates.get("terms") or {}).items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs:
            merged_terms[ks] = vs

    # Cap size to keep prompt lightweight across hundreds of chapters
    if len(merged_chars) > MAX_GLOSSARY_ENTRIES:
        keys = list(merged_chars.keys())[-MAX_GLOSSARY_ENTRIES:]
        merged_chars = {k: merged_chars[k] for k in keys}
    if len(merged_terms) > MAX_GLOSSARY_ENTRIES:
        keys = list(merged_terms.keys())[-MAX_GLOSSARY_ENTRIES:]
        merged_terms = {k: merged_terms[k] for k in keys}

    return {"characters": merged_chars, "terms": merged_terms}


def validate_chunk_translation(source_chunk: str, translated_text: str) -> Optional[str]:
    """Validate translated text is non-empty, untagged, and not suspiciously truncated."""
    src_clean = (source_chunk or "").strip()
    tr_clean = (translated_text or "").strip()
    if not tr_clean:
        return "Bản dịch trả về bị rỗng"
    upper = tr_clean.upper()
    if "<TRANSLATION>" in upper or "<GLOSSARY_JSON>" in upper:
        return "Bản dịch còn lẫn thẻ kỹ thuật từ AI"
    if len(src_clean) >= 500 and len(tr_clean) < max(120, int(len(src_clean) * 0.35)):
        return "Bản dịch quá ngắn hoặc bị cắt cụt so với bản gốc"
    return None


def _extract_tag(text: str, tag: str) -> str:
    pattern = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL | re.IGNORECASE)
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def _parse_llm_response(raw: str, fallback_title: str, include_footnotes: bool) -> TranslationChunkResult:
    cleaned = raw.strip()
    title = _extract_tag(cleaned, "TITLE") or fallback_title
    translation = _extract_tag(cleaned, "TRANSLATION")
    footnotes = _extract_tag(cleaned, "FOOTNOTES") if include_footnotes else ""
    glossary_raw = _extract_tag(cleaned, "GLOSSARY_JSON")

    if not translation:
        # Fallback if model didn't emit tags: remove structured blocks before stray tags
        stripped = re.sub(
            r"<(?:GLOSSARY_JSON|FOOTNOTES|TITLE)>\s*.*?\s*</(?:GLOSSARY_JSON|FOOTNOTES|TITLE)>",
            "",
            cleaned,
            flags=re.DOTALL | re.IGNORECASE,
        )
        stripped = re.sub(r"</?(?:TITLE|TRANSLATION|FOOTNOTES|GLOSSARY_JSON)>", "", stripped, flags=re.IGNORECASE).strip()
        translation = stripped

    glossary_updates: dict[str, dict[str, str]] = {"characters": {}, "terms": {}}
    if glossary_raw:
        try:
            # Strip accidental code fences inside tag
            json_candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", glossary_raw.strip(), flags=re.IGNORECASE)
            parsed = json.loads(json_candidate)
            if isinstance(parsed, dict):
                chars = parsed.get("characters") or {}
                terms = parsed.get("terms") or {}
                if isinstance(chars, dict):
                    glossary_updates["characters"] = {
                        str(k): str(v) for k, v in chars.items() if k and v
                    }
                if isinstance(terms, dict):
                    glossary_updates["terms"] = {
                        str(k): str(v) for k, v in terms.items() if k and v
                    }
        except Exception:
            pass

    return TranslationChunkResult(
        translated_title=title,
        translated_text=translation,
        footnotes_text=footnotes,
        glossary_updates=glossary_updates,
    )


def _is_non_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    non_retry_markers = (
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
    )
    if any(m in msg for m in non_retry_markers):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in {400, 401, 402, 403, 404}:
        # Client/auth/billing/model errors won't resolve in short backoff retries
        return True
    return False


GEMINI_TIMEOUT_MS = 90_000


def _call_gemini(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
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
    system_prompt: str,
    user_prompt: str,
) -> str:
    kwargs: dict[str, Any] = {"api_key": api_key or "EMPTY", "timeout": 120.0}
    if base_url.strip():
        kwargs["base_url"] = base_url.strip()
    client = OpenAI(**kwargs)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.35,
    )
    choices = getattr(response, "choices", None) or []
    if not choices or not choices[0].message or not choices[0].message.content:
        raise RuntimeError("Mô hình OpenAI-compatible trả về nội dung rỗng.")
    return choices[0].message.content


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
    previous_tail: str = "",
    stop_event: Optional[threading.Event] = None,
    on_retry: Optional[Callable[[int, int, float, str], None]] = None,
) -> TranslationChunkResult:
    if not api_key.strip() and not base_url.strip():
        raise ValueError("Chưa cung cấp API Key cho mô hình AI.")

    system_prompt = _build_system_prompt(genre=genre, include_footnotes=include_footnotes)
    glossary_text = _format_glossary(glossary)

    tail_section = ""
    if previous_tail.strip():
        tail_section = f"\nNgữ cảnh đoạn liền trước (chỉ để nối mạch văn và xưng hô, KHÔNG dịch lại):\n{previous_tail.strip()}\n"

    user_prompt = (
        f"Bảng nhân vật & thuật ngữ cần giữ nhất quán:\n{glossary_text}\n"
        f"{tail_section}\n"
        f"Tiêu đề phần/chương hiện tại: {title}\n\n"
        f"Văn bản convert cần dịch:\n{source_chunk}"
    )

    last_error: Optional[Exception] = None
    for attempt in range(MAX_RETRIES + 1):
        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã tạm dừng theo yêu cầu.")
        try:
            if provider == "gemini":
                raw = _call_gemini(
                    api_key=api_key.strip(),
                    model=model.strip(),
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            else:
                raw = _call_openai_compatible(
                    api_key=api_key.strip(),
                    base_url=base_url.strip(),
                    model=model.strip(),
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            result = _parse_llm_response(raw, title, include_footnotes)
            invalid_reason = validate_chunk_translation(source_chunk, result.translated_text)
            if invalid_reason:
                raise RuntimeError(f"Bản dịch không hợp lệ: {invalid_reason}")
            result.retries_used = attempt
            return result

        except InterruptedError:
            raise
        except Exception as exc:
            last_error = exc
            if _is_non_retryable_error(exc) or attempt >= MAX_RETRIES:
                raise RuntimeError(f"Lỗi gọi API ({type(exc).__name__}): {exc}") from exc

            delay = min(45.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.2))
            if on_retry:
                on_retry(attempt + 1, MAX_RETRIES, delay, str(exc))

            # Interruptible sleep so pause responds immediately
            slept = 0.0
            while slept < delay:
                if stop_event and stop_event.is_set():
                    raise InterruptedError("Đã tạm dừng trong khi chờ retry.")
                step = min(0.4, delay - slept)
                time.sleep(step)
                slept += step

    raise RuntimeError(f"Thất bại sau {MAX_RETRIES} lần thử lại: {last_error}")
