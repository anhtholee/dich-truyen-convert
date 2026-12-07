from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from app.config import load_skill_rules
from app.security import sanitize_text_for_llm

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

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.DOTALL | re.IGNORECASE)
_PAIR_SEP_RE = re.compile(r"\s*(?:=|＝|->|→|=>)\s*")


@dataclass
class PromptPayload:
    system_prompt: Optional[str]
    user_prompt: str


@dataclass
class ParsedChunk:
    translated_title: str
    translated_text: str
    footnotes_text: str
    glossary_updates: dict[str, dict[str, str]]


def strip_think_tags(text: str) -> str:
    """Remove accidental <think>...</think> reasoning blocks emitted by local models like Qwen3."""
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def extract_tag(text: str, tag: str) -> str:
    pattern = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL | re.IGNORECASE)
    match = pattern.search(text or "")
    return match.group(1).strip() if match else ""


_ANY_PAIR_SEP_RE = re.compile(r"(?:=|＝|->|→|=>|:|：)")


def _split_inline_note_entries(line: str) -> list[str]:
    """Split multiple 'Src = Dst' pairs written on one line (separated by , or ;) outside parentheses."""
    clean = (line or "").strip()
    if not clean:
        return []
    entries: list[str] = []
    start = 0
    depth = 0
    for idx, ch in enumerate(clean):
        if ch in "(（":
            depth += 1
        elif ch in ")）" and depth > 0:
            depth -= 1
        elif depth == 0 and ch in ",，;；":
            left = clean[start:idx].strip()
            right = clean[idx + 1 :].strip()
            if left and right and _ANY_PAIR_SEP_RE.search(left) and _ANY_PAIR_SEP_RE.search(right):
                entries.append(left)
                start = idx + 1
    tail = clean[start:].strip()
    if tail:
        entries.append(tail)
    return entries


def parse_terminology_pairs(custom_notes: str) -> list[tuple[str, str]]:
    """Parse 'Source = Target' entries from custom_notes (newline, comma, or semicolon separated)."""
    pairs: list[tuple[str, str]] = []
    for raw_line in (custom_notes or "").splitlines():
        for entry in _split_inline_note_entries(raw_line):
            line = re.sub(r"^[-*•]\s*", "", entry).strip()
            if not line:
                continue
            parts = _PAIR_SEP_RE.split(line, maxsplit=1)
            if len(parts) != 2 and (":" in line or "：" in line):
                parts = [p.strip() for p in re.split(r"[:：]", line, maxsplit=1)]
            if len(parts) != 2:
                continue
            src = parts[0].strip()
            dst_raw = parts[1].strip()
            # Strip inline explanatory notes such as "Lâm Phong (nam chính, xưng Ta - Ngươi)"
            dst = re.sub(r"\s*[\(（][^\)）]*[\)）]\s*$", "", dst_raw).strip() or dst_raw
            if not src or not dst or len(src) > 40:
                continue
            pairs.append((src, dst))
    return pairs


def filter_terminology_for_text(
    pairs: list[tuple[str, str]],
    text: str,
    source_lang: str,
) -> list[tuple[str, str]]:
    """Return deduplicated (src, dst) pairs whose source term appears in text."""
    if not pairs or not text:
        return []
    is_cjk_source = source_lang == "zh"
    text_cmp = text if is_cjk_source else text.lower()
    seen: set[str] = set()
    matched: list[tuple[str, str]] = []
    for src, dst in pairs:
        key = src if is_cjk_source else src.lower()
        if key in seen:
            continue
        if key in text_cmp:
            seen.add(key)
            matched.append((src, dst))
    return matched


def filter_custom_notes_for_text(custom_notes: str, text: str, source_lang: str) -> str:
    """Keep all freeform rules verbatim while filtering 'Src = Dst' pair entries to terms present in text."""
    raw = (custom_notes or "").strip()
    if not raw:
        return ""
    is_cjk_source = source_lang == "zh"
    text_cmp = text if is_cjk_source else (text or "").lower()
    kept: list[str] = []
    for raw_line in raw.splitlines():
        for entry in _split_inline_note_entries(raw_line):
            line = entry.strip()
            if not line:
                continue
            stripped_bullet = re.sub(r"^[-*•]\s*", "", line).strip()
            parts = _PAIR_SEP_RE.split(stripped_bullet, maxsplit=1)
            if len(parts) != 2 and (":" in stripped_bullet or "：" in stripped_bullet):
                parts = [p.strip() for p in re.split(r"[:：]", stripped_bullet, maxsplit=1)]
            if len(parts) == 2 and parts[0].strip() and parts[1].strip() and len(parts[0].strip()) <= 40:
                src_key = parts[0].strip() if is_cjk_source else parts[0].strip().lower()
                if src_key in text_cmp:
                    kept.append(line)
            else:
                kept.append(line)
    return "\n".join(kept)


class PromptProfile:
    """Base prompt profile abstraction so different model families can plug in cleanly."""

    name: str = "base"
    needs_separate_chapter_title_call: bool = False
    supports_glossary: bool = True
    supports_footnotes: bool = True
    supports_genre: bool = True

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
        raise NotImplementedError

    def parse_chunk_response(
        self,
        raw: str,
        *,
        fallback_title: str,
        include_footnotes: bool,
    ) -> ParsedChunk:
        raise NotImplementedError

    def build_title_prompt(
        self,
        *,
        title: str,
        author: str,
        source_lang: str,
        genre: str,
        custom_notes: str = "",
    ) -> PromptPayload:
        raise NotImplementedError

    def parse_title_response(
        self,
        raw: str,
        *,
        fallback_title: str,
        fallback_author: str,
    ) -> tuple[str, str]:
        raise NotImplementedError


class LiteraryLLMProfile(PromptProfile):
    """Rich literary prompt with XML structure, style instructions, footnotes, and auto-glossary (Gemini, Qwen3)."""

    name = "literary_llm"
    needs_separate_chapter_title_call = False
    supports_glossary = True
    supports_footnotes = True
    supports_genre = True

    def build_system_prompt(
        self,
        genre: str,
        include_footnotes: bool,
        source_lang: str = "vi_convert",
        include_title: bool = True,
        include_glossary: bool = True,
    ) -> str:
        genre_desc = GENRE_LABELS.get(genre, GENRE_LABELS["auto"])

        if source_lang == "zh":
            role_and_rules = (
                "Bạn là dịch giả văn học Trung - Việt chuyên nghiệp.\n"
                "NGUYÊN TẮC DỊCH TIẾNG TRUNG GỐC:\n"
                "- Dịch trực tiếp (Giản/Phồn thể) sang tiếng Việt mượt mà, giàu hình ảnh, giữ trọn thần thái và đủ ý, không cắt xén.\n"
                "- Không để sót chữ Hán; chuyển âm Hán Việt chuẩn cho tên riêng, địa danh, chiêu thức, cảnh giới, chức quan; không dịch word-by-word.\n"
                "- Chia đoạn hợp lý, xuống dòng mỗi lượt thoại; giữ nhất quán xưng hô (Ta–Ngươi, Huynh–Đệ, Tôi–Anh/Cô...)."
            )
            glossary_example = '{"characters": {"林风": "Lâm Phong (Ta-Ngươi)"}, "terms": {"灵气": "Linh khí"}}'
        elif source_lang == "en":
            role_and_rules = (
                "Bạn là dịch giả văn học Anh - Việt chuyên nghiệp.\n"
                "NGUYÊN TẮC DỊCH TIẾNG ANH:\n"
                "- Dịch thoát ý, tự nhiên, tránh dịch máy/lạm dụng bị động ('bị/được') hay lặp đại từ ('anh ấy/cô ấy') khi đã rõ chủ ngữ.\n"
                "- Chuyển ngữ thành ngữ, tiếng lóng, phrasal verbs theo ngữ nghĩa tiếng Việt tương đương; giữ trọn ý, không cắt xén.\n"
                "- Giữ tên riêng phương Tây chuẩn mực; chia đoạn hợp lý, xuống dòng mỗi lượt thoại; xưng hô nhất quán."
            )
            glossary_example = '{"characters": {"Arthur": "Arthur (Ta-Ngươi)"}, "terms": {"Arcane Citadel": "Thành Cổ Bí Thuật"}}'
        else:
            role_and_rules = (
                "Bạn là biên tập viên tiểu thuyết Trung - Việt chuyên nghiệp (chuyển bản Hán Việt convert thô sang tiếng Việt văn học).\n"
                "NGUYÊN TẮC BIÊN TẬP CONVERT:\n"
                "- Loại bỏ trợ từ convert thừa ('đích, địa, liễu, tại, đem/bả, một cái...'); đảo trật tự ngữ pháp Hán văn ngược thành thuần Việt tự nhiên.\n"
                "- Giữ trọn tình tiết, lời thoại và ý nghĩa; không cắt xén hay bình luận ngoài lề.\n"
                "- Chia đoạn mạch lạc, xuống dòng mỗi lượt thoại, dùng từ Hán Việt đúng chỗ, xưng hô nhất quán theo vai vế."
            )
            glossary_example = '{"characters": {"Tên": "Vai/xưng hô"}, "terms": {"Thuật ngữ": "Cách dịch"}}'

        genre_rule = f"\nThể loại ưu tiên: {genre_desc}." if (genre and genre != "auto") else ""
        notes_rule = "\nTuân thủ tuyệt đối 'QUY TẮC BẮT BUỘC' và 'Bảng thuật ngữ' (nếu có)."

        need_xml = include_title or include_footnotes or include_glossary
        if not need_xml:
            return (
                f"{role_and_rules}{genre_rule}{notes_rule}\n"
                "Đầu ra: Chỉ trả về DUY NHẤT văn bản đã dịch tiếng Việt, không thẻ XML, không markdown, không giải thích."
            )

        schema_parts: list[str] = []
        extra_rules: list[str] = []
        if include_title:
            schema_parts.append("<TITLE>Tiêu đề chương đã dịch mượt</TITLE>")
        schema_parts.append("<TRANSLATION>\nToàn bộ nội dung đã dịch...\n</TRANSLATION>")
        if include_footnotes:
            extra_rules.append(
                "- <FOOTNOTES>: chỉ giải thích ngắn điển cố/thành ngữ/thuật ngữ thực sự cần (tối đa 4 gạch đầu dòng, mỗi mục <20 từ; nếu không cần thì bỏ qua hoặc để trống)."
            )
            schema_parts.append("<FOOTNOTES>\nGạch đầu dòng ngắn (tối đa 4 mục, hoặc bỏ trống)\n</FOOTNOTES>")
        if include_glossary:
            extra_rules.append(
                "- <GLOSSARY_JSON>: chỉ ghi tối đa 8 tên/thuật ngữ MỚI quan trọng (giá trị <= 5 từ); nếu không có mục mới thì bỏ qua thẻ này."
            )
            schema_parts.append(f"<GLOSSARY_JSON>\n{glossary_example}\n</GLOSSARY_JSON>")

        extra_block = ("\n" + "\n".join(extra_rules)) if extra_rules else ""
        schema_block = "\n".join(schema_parts)
        return (
            f"{role_and_rules}{genre_rule}{notes_rule}{extra_block}\n"
            f"Trả về đúng cấu trúc sau (không bọc markdown code fence):\n{schema_block}"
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
        system_prompt = self.build_system_prompt(
            genre=genre,
            include_footnotes=include_footnotes,
            source_lang=source_lang,
            include_title=include_title,
            include_glossary=include_glossary,
        )
        parts: list[str] = []
        clean_notes = sanitize_text_for_llm(custom_notes, escape_xml_delimiters=True).strip()
        clean_glossary = sanitize_text_for_llm(glossary_text, escape_xml_delimiters=True).strip()
        clean_tail = sanitize_text_for_llm(previous_tail, escape_xml_delimiters=True).strip()
        clean_title = sanitize_text_for_llm(title, escape_xml_delimiters=True).strip()
        clean_source = sanitize_text_for_llm(source_chunk, escape_xml_delimiters=True)

        if clean_notes:
            parts.append(f"QUY TẮC BẮT BUỘC:\n{clean_notes}")
        if include_glossary and clean_glossary:
            parts.append(f"Bảng thuật ngữ cố định:\n{clean_glossary}")
        if clean_tail:
            parts.append(f"Mạch văn liền trước (chỉ nối giọng/xưng hô, KHÔNG dịch lại):\n{clean_tail[-300:]}")
        if include_title and clean_title:
            parts.append(f"Tiêu đề: {clean_title}")

        source_label = {
            "zh": "Văn bản tiếng Trung",
            "en": "Văn bản tiếng Anh",
        }.get(source_lang, "Văn bản convert")
        parts.append(f"{source_label}:\n{clean_source}")
        return PromptPayload(system_prompt=system_prompt, user_prompt="\n\n".join(parts))

    def parse_chunk_response(
        self,
        raw: str,
        *,
        fallback_title: str,
        include_footnotes: bool,
    ) -> ParsedChunk:
        cleaned = strip_think_tags(raw)
        title = extract_tag(cleaned, "TITLE") or fallback_title
        translation = extract_tag(cleaned, "TRANSLATION")
        footnotes = extract_tag(cleaned, "FOOTNOTES") if include_footnotes else ""
        glossary_raw = extract_tag(cleaned, "GLOSSARY_JSON")

        if not translation:
            stripped = re.sub(
                r"<(?:GLOSSARY_JSON|FOOTNOTES|TITLE)>\s*.*?\s*</(?:GLOSSARY_JSON|FOOTNOTES|TITLE)>",
                "",
                cleaned,
                flags=re.DOTALL | re.IGNORECASE,
            )
            stripped = re.sub(
                r"</?(?:TITLE|TRANSLATION|FOOTNOTES|GLOSSARY_JSON)>",
                "",
                stripped,
                flags=re.IGNORECASE,
            ).strip()
            translation = stripped

        glossary_updates: dict[str, dict[str, str]] = {"characters": {}, "terms": {}}
        if glossary_raw:
            try:
                json_candidate = re.sub(
                    r"^```(?:json)?\s*|\s*```$",
                    "",
                    glossary_raw.strip(),
                    flags=re.IGNORECASE,
                )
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

        return ParsedChunk(
            translated_title=title,
            translated_text=translation,
            footnotes_text=footnotes,
            glossary_updates=glossary_updates,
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
        genre_rule = f" Thể loại: {GENRE_LABELS.get(genre, '')}." if (genre and genre != "auto" and genre in GENRE_LABELS) else ""
        has_author = bool((author or "").strip())
        lang_guidance = {
            "zh": "Dịch tên truyện tiếng Trung sang tiếng Việt/Hán Việt chuẩn, không sót chữ Hán" + ("; chuyển tác giả sang âm Hán Việt." if has_author else "."),
            "en": "Dịch tên truyện tiếng Anh sang tiếng Việt chuẩn xuất bản" + ("; giữ tên tác giả." if has_author else "."),
        }.get(
            source_lang,
            "Chuẩn hóa tên truyện convert sang tiếng Việt đẹp, bỏ tag thừa như [C], [Full]" + ("; giữ/chuẩn hóa tên tác giả." if has_author else "."),
        )

        tag_schema = "<BOOK_TITLE>Tên đã dịch</BOOK_TITLE>"
        if has_author:
            tag_schema += "\n<AUTHOR>Tên tác giả</AUTHOR>"

        system_prompt = (
            f"Biên tập viên văn học.{genre_rule}\n"
            f"{lang_guidance}\n"
            f"Chỉ trả về đúng thẻ sau, không giải thích:\n{tag_schema}"
        )
        clean_notes = sanitize_text_for_llm(custom_notes, escape_xml_delimiters=True).strip()
        clean_title = sanitize_text_for_llm(title, escape_xml_delimiters=True)
        clean_author = sanitize_text_for_llm(author, escape_xml_delimiters=True).strip()
        notes_block = f"Quy tắc:\n{clean_notes}\n\n" if clean_notes else ""
        user_lines = [f"{notes_block}Tên gốc: {clean_title}"]
        if clean_author:
            user_lines.append(f"Tác giả: {clean_author}")
        return PromptPayload(system_prompt=system_prompt, user_prompt="\n".join(user_lines))

    def parse_title_response(
        self,
        raw: str,
        *,
        fallback_title: str,
        fallback_author: str,
    ) -> tuple[str, str]:
        cleaned = strip_think_tags(raw)
        tr_title = extract_tag(cleaned, "BOOK_TITLE") or fallback_title
        tr_author = extract_tag(cleaned, "AUTHOR") if fallback_author else ""
        if tr_author in {"(Không có)", "Không có", "-"}:
            tr_author = fallback_author
        return tr_title.strip() or fallback_title, (tr_author.strip() or fallback_author)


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


class CompactLocalLLMProfile(PromptProfile):
    """Lightweight plain-text prompt for small local Ollama LLMs (e.g., gemma3:4b) without XML/JSON bloat."""

    name = "compact_local_llm"
    needs_separate_chapter_title_call = True
    supports_glossary = False
    supports_footnotes = False
    supports_genre = True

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
        base_system = {
            "zh": (
                "Dịch giả Trung - Việt. Dịch mượt, giữ đủ ý, không sót chữ Hán, "
                "âm Hán Việt chuẩn cho tên riêng/thuật ngữ. Chỉ trả về bản dịch tiếng Việt."
            ),
            "en": (
                "Dịch giả Anh - Việt. Dịch tự nhiên, thoát ý, giữ tên riêng phương Tây. "
                "Chỉ trả về bản dịch tiếng Việt."
            ),
        }.get(
            source_lang,
            "Biên tập viên convert Trung - Việt. Chuyển thành tiếng Việt mượt, bỏ từ thừa "
            "(đích, địa, liễu, tại, bả, một cái...), đảo ngữ pháp thuần Việt, giữ đủ ý/tên riêng. Chỉ trả về văn bản đã sửa.",
        )
        clean_source = sanitize_text_for_llm(source_chunk, escape_xml_delimiters=False)
        clean_notes = sanitize_text_for_llm(custom_notes, escape_xml_delimiters=False)
        filtered_notes = filter_custom_notes_for_text(clean_notes, clean_source, source_lang)
        notes_rule = " Tuân thủ tuyệt đối 'Quy tắc tên riêng' (ưu tiên hơn cách tự dịch)." if filtered_notes else ""
        if genre and genre != "auto" and genre in GENRE_LABELS:
            system_prompt = f"{base_system}{notes_rule} Văn phong: {GENRE_LABELS[genre]}."
        else:
            system_prompt = f"{base_system}{notes_rule}"

        parts: list[str] = []
        if filtered_notes:
            parts.append(f"Quy tắc tên riêng (BẮT BUỘC giữ đúng):\n{filtered_notes}")
        if (previous_tail or "").strip():
            parts.append(f"Mạch văn trước (không dịch lại):\n{previous_tail.strip()[-180:]}")
        if parts:
            parts.append(f"Văn bản cần dịch:\n{clean_source}")
        else:
            parts.append(clean_source)
        return PromptPayload(system_prompt=system_prompt, user_prompt="\n\n".join(parts))

    def parse_chunk_response(
        self,
        raw: str,
        *,
        fallback_title: str,
        include_footnotes: bool,
    ) -> ParsedChunk:
        cleaned = strip_think_tags(raw)
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
        cleaned = re.sub(r"^(?:Bản dịch(?:\s+tiếng Việt)?[:：]\s*|Kết quả[:：]\s*)", "", cleaned, flags=re.IGNORECASE).strip()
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
        if source_lang == "zh":
            sys_msg = (
                "Dịch tên truyện/chương tiếng Trung sang tiếng Việt đẹp và không sót chữ Hán. "
                "Chỉ trả về DUY NHẤT 1 dòng kết quả, không giải thích, không dấu ngoặc kép."
            )
        else:
            sys_msg = (
                "Chỉ trả về DUY NHẤT 1 dòng tên truyện/chương đã dịch hoặc chuẩn hóa sang tiếng Việt đẹp, "
                "không giải thích, không dấu ngoặc kép."
            )
        clean_title = sanitize_text_for_llm(title, escape_xml_delimiters=False)
        clean_notes = sanitize_text_for_llm(custom_notes, escape_xml_delimiters=False).strip()
        user_msg = f"Quy tắc tên riêng:\n{clean_notes}\n\n{clean_title}" if clean_notes else clean_title
        return PromptPayload(system_prompt=sys_msg, user_prompt=user_msg)

    def parse_title_response(
        self,
        raw: str,
        *,
        fallback_title: str,
        fallback_author: str,
    ) -> tuple[str, str]:
        cleaned = strip_think_tags(raw)
        cleaned = re.sub(r"^(?:Bản dịch[:：]\s*|Kết quả[:：]\s*)", "", cleaned, flags=re.IGNORECASE).strip()
        lines = [ln.strip().strip('"\'“”') for ln in cleaned.splitlines() if ln.strip()]
        tr_title = lines[0] if lines else fallback_title
        return tr_title or fallback_title, fallback_author


PROMPT_PROFILES: dict[str, PromptProfile] = {
    LiteraryLLMProfile.name: LiteraryLLMProfile(),
    CompactLocalLLMProfile.name: CompactLocalLLMProfile(),
    HunyuanMTProfile.name: HunyuanMTProfile(),
}


def register_prompt_profile(profile: PromptProfile) -> None:
    """Register a custom PromptProfile by name so new model families scale without changing transport code."""
    PROMPT_PROFILES[profile.name] = profile


def get_prompt_profile(name: str = "literary_llm") -> PromptProfile:
    """Look up a PromptProfile by name, defaulting to 'literary_llm'."""
    return PROMPT_PROFILES.get(name) or PROMPT_PROFILES["literary_llm"]
