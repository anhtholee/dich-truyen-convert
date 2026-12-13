from __future__ import annotations

import json
import re

from app.prompt_profiles.base import (
    GENRE_LABELS,
    ParsedChunk,
    PromptPayload,
    PromptProfile,
    extract_tag,
    strip_think_tags,
)
from app.security import sanitize_text_for_llm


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
