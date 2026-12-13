from __future__ import annotations

import re

from app.prompt_profiles.base import (
    GENRE_LABELS,
    ParsedChunk,
    PromptPayload,
    PromptProfile,
    strip_think_tags,
)
from app.prompt_profiles.notes import (
    filter_custom_notes_for_text,
    filter_terminology_for_text,
    parse_terminology_pairs,
)
from app.security import sanitize_text_for_llm

_ANCIENT_ZH_PRONOUN_PAIRS: list[tuple[str, str]] = [
    ("我们", "chúng ta"),
    ("你们", "các ngươi"),
    ("我", "ta"),
    ("你", "ngươi"),
    ("他", "hắn"),
    ("她", "nàng"),
]

HUNYUAN_GENRE_PRONOUN_PAIRS: dict[str, list[tuple[str, str]]] = {
    "tien_hiep": _ANCIENT_ZH_PRONOUN_PAIRS,
    "kiem_hiep": _ANCIENT_ZH_PRONOUN_PAIRS,
    "quyen_muu": _ANCIENT_ZH_PRONOUN_PAIRS,
    "fantasy": [
        ("我", "ta"),
        ("你", "ngươi"),
        ("他", "hắn"),
        ("她", "nàng"),
    ],
}

# Built-in Hán Việt anchors for common webnovel terms that HY-MT1.5 otherwise translates overly literally.
# Appended after user_pairs + genre_pairs so user custom_notes always win on conflict, and filtered per-chunk.
HUNYUAN_COMMON_ZH_TERMS: list[tuple[str, str]] = [
    ("副隊長", "Phó đội trưởng"),
    ("副队长", "Phó đội trưởng"),
    ("隊長", "Đội trưởng"),
    ("队长", "Đội trưởng"),
    ("組長", "Tổ trưởng"),
    ("组长", "Tổ trưởng"),
    ("超能力", "siêu năng lực"),
    ("異能", "dị năng"),
    ("异能", "dị năng"),
    ("靈氣", "linh khí"),
    ("灵气", "linh khí"),
    ("副本", "phó bản"),
    ("系統", "hệ thống"),
    ("系统", "hệ thống"),
    ("公會", "công hội"),
    ("公会", "công hội"),
    ("任務", "nhiệm vụ"),
    ("任务", "nhiệm vụ"),
]


def build_polish_prompt(
    *,
    draft_text: str,
    source_text: str = "",
    source_lang: str = "zh",
    genre: str = "auto",
    custom_notes: str = "",
    previous_tail: str = "",
) -> PromptPayload:
    """Build a compact Pass 2 editing prompt to refine Hán Việt names, danh xưng, and webnovel flow."""
    genre_hint = f" Văn phong ưu tiên: {GENRE_LABELS[genre]}." if (genre and genre != "auto" and genre in GENRE_LABELS) else ""
    clean_source_text = sanitize_text_for_llm(source_text, escape_xml_delimiters=False).strip()
    clean_draft_text = sanitize_text_for_llm(draft_text, escape_xml_delimiters=False)
    clean_custom_notes = sanitize_text_for_llm(custom_notes, escape_xml_delimiters=False)
    has_zh_source = bool(clean_source_text) and source_lang == "zh"
    if has_zh_source:
        name_rule = (
            "1) Đối chiếu bản gốc tiếng Trung để chuyển TOÀN BỘ tên người/địa danh bị để Pinyin hoặc dịch sai "
            "(vd: Zhang San → Trương Tam) sang âm Hán Việt chuẩn, trừ khi quy tắc riêng ghi khác. "
        )
    else:
        name_rule = "1) Chuẩn hóa tên riêng sang âm Hán Việt thống nhất theo quy tắc (nếu có). "

    system_prompt = (
        "Bạn là biên tập viên tiểu thuyết mạng tiếng Việt. Hãy biên tập và nhuận sắc bản dịch theo 4 yêu cầu:"
        f"{genre_hint} "
        f"{name_rule}"
        "2) Thống nhất danh xưng/xưng hô đúng vai vế trong ngữ cảnh (không lẫn lộn bạn/cậu trong cùng quan hệ); "
        "TUYỆT ĐỐI KHÔNG tự ý thay thế đại từ (anh ta/cô ta/hắn/y) bằng tên nhân vật hay tên truyện nếu câu gốc không viết tên đó. "
        "3) Sửa cụm từ dịch thô/sát chữ sang khẩu ngữ Việt tự nhiên và từ Hán Việt chuẩn truyện "
        "(vd: Trưởng đội → Đội trưởng, khả năng siêu nhiên → siêu năng lực, Đã nhận được [收到] → Rõ/Đã rõ). "
        "4) Giữ nguyên toàn bộ tình tiết, chủ ngữ và lời thoại; không thêm tên riêng không có trong bản gốc; "
        "chỉ trả về DUY NHẤT văn bản tiếng Việt đã biên tập, không giải thích."
    )
    parts: list[str] = []
    filter_target = clean_source_text if has_zh_source else clean_draft_text
    filter_lang = source_lang if has_zh_source else "vi_convert"
    filtered_notes = filter_custom_notes_for_text(clean_custom_notes, filter_target, filter_lang)
    if filtered_notes:
        parts.append(f"Quy tắc tên nhân vật & xưng hô bắt buộc (chỉ áp dụng khi xuất hiện trong đoạn):\n{filtered_notes}")
    if (previous_tail or "").strip():
        parts.append(f"Mạch văn trước (chỉ tham khảo xưng hô, không viết lại):\n{previous_tail.strip()[-220:]}")
    if has_zh_source:
        parts.append(f"Văn bản gốc tiếng Trung (để đối chiếu tên riêng Hán Việt & sắc thái):\n{clean_source_text}")
    parts.append(f"Bản dịch nháp cần biên tập:\n{clean_draft_text}")
    return PromptPayload(system_prompt=system_prompt, user_prompt="\n\n".join(parts))


class HunyuanMTProfile(PromptProfile):
    """Strict Tencent HY-MT1.5 user-only template with Terminology Intervention & Contextual Translation."""

    name = "hunyuan_mt"
    needs_separate_chapter_title_call = True
    supports_glossary = False
    supports_footnotes = False
    supports_genre = True

    def _build_strict_user_prompt(
        self,
        *,
        source_text: str,
        source_lang: str,
        custom_notes: str,
        genre: str = "auto",
        previous_tail: str = "",
    ) -> str:
        clean_source = sanitize_text_for_llm(source_text, escape_xml_delimiters=False)
        clean_notes = sanitize_text_for_llm(custom_notes, escape_xml_delimiters=False)
        user_pairs = parse_terminology_pairs(clean_notes)
        genre_pairs = HUNYUAN_GENRE_PRONOUN_PAIRS.get(genre, []) if source_lang == "zh" else []
        common_pairs = HUNYUAN_COMMON_ZH_TERMS if source_lang == "zh" else []
        combined_pairs = user_pairs + genre_pairs + common_pairs
        matched_pairs = filter_terminology_for_text(combined_pairs, clean_source, source_lang)
        source_text = clean_source
        context = (previous_tail or "").strip()[-240:]

        if source_lang == "zh":
            if context and matched_pairs:
                glossary_lines = "\n".join(f"{src} 翻译成 {dst}" for src, dst in matched_pairs)
                return (
                    f"{context}\n"
                    f"参考下面的翻译：\n"
                    f"{glossary_lines}\n"
                    f"参考上面的信息，把下面的文本翻译为越南语，注意不需要翻译上文，只需要输出翻译后的结果，不要额外解释：\n"
                    f"{source_text}"
                )
            if context:
                return (
                    f"{context}\n"
                    "参考上面的信息，把下面的文本翻译为越南语，注意不需要翻译上文，也不要额外解释：\n"
                    f"{source_text}"
                )
            if matched_pairs:
                glossary_lines = "\n".join(f"{src} 翻译成 {dst}" for src, dst in matched_pairs)
                return (
                    f"参考下面的翻译：\n"
                    f"{glossary_lines}\n"
                    f"将以下文本翻译为越南语，注意只需要输出翻译后的结果，不要额外解释：\n"
                    f"{source_text}"
                )
            return (
                "将以下文本翻译为越南语，注意只需要输出翻译后的结果，不要额外解释：\n"
                f"{source_text}"
            )

        if matched_pairs:
            glossary_lines = "\n".join(f"{src} 翻译成 {dst}" for src, dst in matched_pairs)
            return (
                f"参考下面的翻译：\n"
                f"{glossary_lines}\n"
                f"将以下文本翻译为越南语，注意只需要输出翻译后的结果，不要额外解释：\n"
                f"{source_text}"
            )

        if context:
            return (
                f"{context}\n"
                "Translate the following segment into Vietnamese based on the context above without translating the context or adding explanation.\n"
                f"{source_text}"
            )

        return (
            "Translate the following segment into Vietnamese, without additional explanation.\n"
            f"{source_text}"
        )

    def build_chunk_prompt(
        self,
        *,
        genre: str,
        include_footnotes: bool,
        title: str,
        source_chunk: str,
        glossary_text: str,
        source_lang: str,
        custom_notes: str = "",
        previous_tail: str = "",
        include_title: bool = True,
        include_glossary: bool = True,
    ) -> PromptPayload:
        # Tencent HY-MT1.5 explicitly expects no system prompt and strict user template
        user_prompt = self._build_strict_user_prompt(
            source_text=source_chunk,
            source_lang=source_lang,
            custom_notes=custom_notes,
            genre=genre,
            previous_tail=previous_tail,
        )
        return PromptPayload(system_prompt=None, user_prompt=user_prompt)

    def parse_chunk_response(
        self,
        raw: str,
        *,
        fallback_title: str,
        include_footnotes: bool,
    ) -> ParsedChunk:
        cleaned = strip_think_tags(raw)
        cleaned = re.sub(r"^(?:翻译结果[:：]\s*|Translation[:：]\s*)", "", cleaned, flags=re.IGNORECASE).strip()
        return ParsedChunk(
            translated_title=fallback_title,
            translated_text=cleaned,
            footnotes_text="",
            glossary_updates={"characters": {}, "terms": {}},
        )

    def build_title_prompt(
        self,
        *,
        title: str,
        author: str,
        source_lang: str,
        genre: str,
        custom_notes: str = "",
    ) -> PromptPayload:
        user_prompt = self._build_strict_user_prompt(
            source_text=title,
            source_lang=source_lang,
            custom_notes=custom_notes,
        )
        return PromptPayload(system_prompt=None, user_prompt=user_prompt)

    def parse_title_response(
        self,
        raw: str,
        *,
        fallback_title: str,
        fallback_author: str,
    ) -> tuple[str, str]:
        cleaned = strip_think_tags(raw)
        cleaned = re.sub(r"^(?:翻译结果[:：]\s*|Translation[:：]\s*)", "", cleaned, flags=re.IGNORECASE).strip()
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        tr_title = lines[0] if lines else fallback_title
        return tr_title or fallback_title, fallback_author
