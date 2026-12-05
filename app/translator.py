from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from google import genai
from google.genai import types as genai_types
from openai import OpenAI

from app.config import MAX_RETRIES, get_gemini_thinking_level, get_max_chunk_chars, load_skill_rules
from app.splitter import split_long_chapter_for_llm


SOURCE_LANG_LABELS = {
    "auto": "Tự động nhận diện",
    "vi_convert": "Truyện convert Hán Việt",
    "zh": "Tiếng Trung gốc (Raw)",
    "en": "Tiếng Anh (English)",
}

GENRE_LABELS = {
    "auto": "Tự động nhận diện thể loại từ nội dung",
    "tien_hiep": "Tiên hiệp / Huyền huyễn (văn phong cổ kính, tráng lệ, Hán Việt chuẩn xác)",
    "kiem_hiep": "Kiếm hiệp / Cổ trang (hào sảng, giang hồ, cổ phong tự nhiên)",
    "quyen_muu": "Quyền mưu / Lịch sử (uy nghiêm, súc tích, chuẩn mực triều chính)",
    "do_thi": "Đô thị / Đời thường / Hài hước (tự nhiên, gãy gọn, khẩu ngữ đời thường)",
    "ngon_tinh": "Ngôn tình / Tâm lý (tinh tế, giàu cảm xúc, mượt mà)",
    "khoa_huyen": "Khoa huyễn / Mạt thế (mạch lạc, dứt khoát, thuật ngữ hiện đại)",
    "fantasy": "Fantasy / Kỳ ảo phương Tây (hùng tráng, huyền bí, thuật ngữ ma pháp chuẩn xác)",
    "trinh_tham": "Trinh thám / Kinh dị / Giật gân (sắc bén, kịch tính, dồn dập)",
    "van_hoc": "Văn học / Đời sống / Lịch sử phương Tây (tinh tế, giàu chất văn, tự nhiên)",
}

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
    if cjk_count >= 20 and (cjk_count / max(1, total_letters)) >= 0.15:
        return "zh"
    if (vi_count / max(1, latin_count + vi_count)) >= 0.04:
        return "vi_convert"
    if latin_count >= 20:
        return "en"
    return "vi_convert"


@dataclass
class TranslationChunkResult:
    translated_title: str
    translated_text: str
    footnotes_text: str
    glossary_updates: dict[str, dict[str, str]]
    retries_used: int = 0


def _build_system_prompt(genre: str, include_footnotes: bool, source_lang: str = "vi_convert") -> str:
    genre_desc = GENRE_LABELS.get(genre, GENRE_LABELS["auto"])

    if source_lang == "zh":
        role_and_rules = """Bạn là dịch giả văn học Trung - Việt chuyên nghiệp, am hiểu sâu sắc văn hóa Á Đông, Hán tự giản thể/phồn thể, cổ văn lẫn văn phong mạng hiện đại.

NGUYÊN TẮC DỊCH TỪ TIẾNG TRUNG GỐC SANG TIẾNG VIỆT:
1. Dịch trực tiếp từ tiếng Trung (Giản thể / Phồn thể) sang tiếng Việt văn học mượt mà, giàu hình ảnh, giữ trọn thần thái và sắc thái biểu cảm của nguyên tác.
2. Tuyệt đối KHÔNG để sót chữ Hán nguyên bản trong phần <TRANSLATION> (trừ trường hợp cực kỳ đặc biệt có chú thích). Chuyển âm Hán Việt chuẩn xác cho tên riêng, địa danh, chiêu thức, cảnh giới tu luyện, phẩm cấp, chức quan; dịch thuần Việt tự nhiên phần tự sự và đối thoại.
3. Không dịch word-by-word hay giữ cấu trúc ngữ pháp Hán văn; chia đoạn hợp lý, xuống dòng mỗi khi đổi người nói, dùng dấu câu tiếng Việt chuẩn.
4. Thống nhất xưng hô theo vai vế và bối cảnh (Ta – Ngươi, Huynh – Đệ, Tại hạ – Các hạ, Trẫm – Ái khanh, Tôi – Anh/Em/Cô...); dịch mượt cả thẻ <TITLE> sang tiếng Việt; ghi cặp Tên/Thuật ngữ tiếng Trung -> Cách dịch Hán Việt/tiếng Việt vào <GLOSSARY_JSON>."""
        glossary_example = '{"characters": {"林风": "Lâm Phong (nam chính, xưng Ta - Ngươi)"}, "terms": {"灵气": "Linh khí"}}'
    elif source_lang == "en":
        role_and_rules = """Bạn là dịch giả văn học Anh - Việt chuyên nghiệp, am hiểu văn học phương Tây, văn hóa Anh-Mỹ, thành ngữ, khẩu ngữ và các dòng tiểu thuyết Fantasy, Trinh thám, Văn học hiện đại, Khoa huyễn.

NGUYÊN TẮC DỊCH TỪ TIẾNG ANH SANG TIẾNG VIỆT:
1. Dịch thoát ý, tự nhiên và giàu chất văn tiếng Việt; tránh lối dịch máy/dịch từng từ (không lạm dụng "bị/được" kiểu câu bị động tiếng Anh, không lặp máy móc "anh ấy/cô ấy/nó/họ" khi ngữ cảnh tiếng Việt đã rõ chủ ngữ).
2. Xử lý thành ngữ, tiếng lóng, cụm động từ (phrasal verbs) và chơi chữ theo ngữ nghĩa tương đương tự nhiên trong tiếng Việt.
3. Chọn hệ thống xưng hô tiếng Việt tinh tế và nhất quán theo mối quan hệ & bối cảnh truyện (ví dụ: Tôi – Anh/Chị/Cô/Ông, Cậu – Tớ, Ta – Ngươi cho bối cảnh Fantasy/cổ đại phương Tây).
4. Giữ nguyên tên riêng phương Tây chuẩn mực hoặc phiên âm quen thuộc nhất quán; dịch thống nhất danh hiệu, địa danh, hệ thống ma pháp/thuật ngữ thế giới quan và ghi vào <GLOSSARY_JSON>; dịch tự nhiên cả tiêu đề chương trong <TITLE>."""
        glossary_example = '{"characters": {"Arthur": "Arthur (hiệp sĩ, xưng Ta - Ngươi / Tôi - Ngài)"}, "terms": {"Arcane Citadel": "Thành Cổ Bí Thuật"}}'
    else:
        skill_rules = load_skill_rules()
        role_and_rules = f"""Bạn là chuyên gia dịch thuật và biên tập tiểu thuyết Trung Quốc (chuyển từ bản Hán Việt convert thô sang tiếng Việt văn học mượt mà, chuẩn mực).

Dưới đây là tài liệu hướng dẫn chuyên môn bắt buộc phải tuân thủ:
---
{skill_rules}
---

NGUYÊN TẮC CHỈNH SỬA CONVERT THÔ:
- Xử lý triệt để văn phong convert: loại bỏ "đích, địa, liễu, tại, bả, một cái..." thừa thãi; đảo trật tự ngữ pháp cho thuần Việt; chia đoạn hợp lý, xuống dòng mỗi khi đổi người nói, dùng dấu câu tiếng Việt chuẩn."""
        glossary_example = '{"characters": {"Tên nhân vật": "Vai vế / xưng hô (vd: Ta - Ngươi, Huynh - Đệ)"}, "terms": {"Từ Hán Việt / thuật ngữ": "Cách dịch thống nhất"}}'

    if include_footnotes:
        if source_lang == "en":
            footnote_instruction = (
                "4. Trong thẻ <FOOTNOTES>...</FOOTNOTES>, liệt kê và giải thích ngắn gọn bằng gạch đầu dòng các thành ngữ phương Tây, điển tích văn hóa/lịch sử, chơi chữ hoặc thuật ngữ thế giới quan thực sự cần thiết cho người đọc (nếu không có thì để trống bên trong thẻ)."
            )
        else:
            footnote_instruction = (
                "4. Trong thẻ <FOOTNOTES>...</FOOTNOTES>, liệt kê và giải thích ngắn gọn bằng gạch đầu dòng các thành ngữ, điển cố, tên kinh sách, chức quan hoặc thuật ngữ đặc thù thực sự cần thiết để người đọc hiểu sâu hơn (nếu không có thuật ngữ nào cần chú giải thì để trống bên trong thẻ)."
            )
    else:
        footnote_instruction = "4. Không xuất chú giải: để trống hoàn toàn thẻ <FOOTNOTES></FOOTNOTES>."

    return f"""{role_and_rules}

QUY TẮC CHUNG BẮT BUỘC CHO LẦN DỊCH NÀY:
1. Thể loại ưu tiên: {genre_desc}.
2. Giữ trọn vẹn toàn bộ tình tiết, lời thoại và ý nghĩa nguyên tác. Không tự ý cắt xén tình tiết, không bỏ sót câu văn, không bình luận ngoài lề.
3. Đảm bảo trình bày rõ ràng: tách đoạn mạch lạc, mỗi lượt thoại của một nhân vật nên xuống dòng rõ ràng theo chuẩn xuất bản tiếng Việt.
{footnote_instruction}
5. Tuân thủ tuyệt đối mục "QUY TẮC TÊN NHÂN VẬT & GHI CHÚ BẮT BUỘC" (nếu có) và các tên/thuật ngữ đã khóa trong "Bảng nhân vật & thuật ngữ cần giữ nhất quán"; tuyệt đối KHÔNG tự ý đổi sang tên gọi khác giữa các chương.
6. BẮT BUỘC trả về đúng cấu trúc thẻ sau (không thêm markdown code fence bọc ngoài):
<TITLE>Tiêu đề chương đã dịch mượt (nếu đầu vào không có tiêu đề riêng thì giữ nguyên hoặc ghi ngắn gọn)</TITLE>
<TRANSLATION>
Toàn bộ nội dung đã dịch mượt...
</TRANSLATION>
<FOOTNOTES>
Các chú giải (nếu bật và có thuật ngữ cần giải thích, ngược lại để trống)
</FOOTNOTES>
<GLOSSARY_JSON>
{glossary_example}
</GLOSSARY_JSON>
Chỉ đưa vào <GLOSSARY_JSON> những nhân vật hoặc thuật ngữ quan trọng MỚI xuất hiện hoặc cần giữ cố định cho các phần/chương sau (tối đa 10 mục mới mỗi lần)."""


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
        return "(Chưa có thuật ngữ/nhân vật nào được ghi nhận)"
    lines: list[str] = []
    selected_chars = _select_relevant_glossary_items(chars, source_chunk, recent_limit=30)
    selected_terms = _select_relevant_glossary_items(terms, source_chunk, recent_limit=20)
    if selected_chars:
        lines.append("Nhân vật & Xưng hô:")
        for k, v in selected_chars:
            lines.append(f"- {k}: {v}")
    if selected_terms:
        lines.append("Thuật ngữ cố định:")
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
        if len(src_clean) >= 200 and len(tr_clean) < max(120, int(len(src_clean) * 0.9)):
            return "Bản dịch quá ngắn hoặc bị cắt cụt so với bản gốc"
        cjk_left = len(_CJK_LANG_RE.findall(tr_clean))
        if cjk_left > max(15, int(len(tr_clean) * 0.15)):
            return "Bản dịch còn sót nhiều chữ Hán chưa được dịch"
    elif len(src_clean) >= 500 and len(tr_clean) < max(120, int(len(src_clean) * 0.35)):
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
    source_lang: str = "vi_convert",
    custom_notes: str = "",
    previous_tail: str = "",
    stop_event: Optional[threading.Event] = None,
    on_retry: Optional[Callable[[int, int, float, str], None]] = None,
) -> TranslationChunkResult:
    if not api_key.strip() and not base_url.strip():
        raise ValueError("Chưa cung cấp API Key cho mô hình AI.")

    system_prompt = _build_system_prompt(
        genre=genre,
        include_footnotes=include_footnotes,
        source_lang=source_lang,
    )
    glossary_text = _format_glossary(glossary, source_chunk=source_chunk)

    notes_section = ""
    if (custom_notes or "").strip():
        notes_section = (
            "QUY TẮC TÊN NHÂN VẬT & GHI CHÚ BẮT BUỘC TỪ NGƯỜI DÙNG "
            "(ƯU TIÊN CAO NHẤT — TUYỆT ĐỐI KHÔNG ĐƯỢC DỊCH KHÁC):\n"
            f"{custom_notes.strip()}\n\n"
        )

    tail_section = ""
    if previous_tail.strip():
        tail_section = f"\nNgữ cảnh đoạn liền trước (chỉ để nối mạch văn và xưng hô, KHÔNG dịch lại):\n{previous_tail.strip()}\n"

    source_label = {
        "zh": "Văn bản tiếng Trung cần dịch",
        "en": "Văn bản tiếng Anh cần dịch",
    }.get(source_lang, "Văn bản convert cần dịch")

    user_prompt = (
        f"{notes_section}"
        f"Bảng nhân vật & thuật ngữ cần giữ nhất quán:\n{glossary_text}\n"
        f"{tail_section}\n"
        f"Tiêu đề phần/chương hiện tại: {title}\n\n"
        f"{source_label}:\n{source_chunk}"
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
            invalid_reason = validate_chunk_translation(
                source_chunk,
                result.translated_text,
                source_lang=source_lang,
            )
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
) -> dict[str, Any]:
    """Translate an arbitrary text snippet or chapter directly, chunking internally if needed."""
    clean = (text or "").strip()
    if not clean:
        raise ValueError("Vui lòng nhập đoạn văn bản cần dịch.")

    effective_lang = detect_source_language([clean]) if source_lang == "auto" else source_lang
    max_chars = get_max_chunk_chars(effective_lang)
    chunks = split_long_chapter_for_llm(clean, max_chars=max_chars)
    if not chunks:
        raise ValueError("Vui lòng nhập đoạn văn bản cần dịch.")

    glossary: dict[str, Any] = {"characters": {}, "terms": {}}
    translated_parts: list[str] = []
    footnote_parts: list[str] = []
    previous_tail = ""
    total_chunks = len(chunks)

    for idx, sub in enumerate(chunks, start=1):
        chunk_title = "Văn bản" if total_chunks == 1 else f"Văn bản (đoạn {idx}/{total_chunks})"
        res = translate_chunk_with_retry(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            genre=genre,
            include_footnotes=include_footnotes,
            title=chunk_title,
            source_chunk=sub,
            glossary=glossary,
            source_lang=effective_lang,
            custom_notes=custom_notes,
            previous_tail=previous_tail,
        )
        glossary = merge_glossary(glossary, res.glossary_updates)
        translated_parts.append(res.translated_text)
        if include_footnotes and res.footnotes_text.strip():
            footnote_parts.append(res.footnotes_text.strip())
        previous_tail = res.translated_text[-600:]

    return {
        "translated_text": "\n\n".join(translated_parts),
        "footnotes_text": "\n".join(footnote_parts),
        "detected_source_lang": effective_lang,
        "chunks_used": total_chunks,
    }
