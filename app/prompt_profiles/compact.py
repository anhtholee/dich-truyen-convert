from __future__ import annotations

import re

from app.prompt_profiles.base import (
    GENRE_LABELS,
    ParsedChunk,
    PromptPayload,
    PromptProfile,
    strip_think_tags,
)
from app.prompt_profiles.notes import filter_custom_notes_for_text
from app.security import sanitize_text_for_llm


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
