from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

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
    """Extract stripped inner text for an XML-like schema tag."""
    pattern = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL | re.IGNORECASE)
    match = pattern.search(text or "")
    return match.group(1).strip() if match else ""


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
