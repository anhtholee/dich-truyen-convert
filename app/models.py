from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


SplitMode = Literal["toc", "regex", "chunk"]
ProviderType = Literal["gemini", "openai_compatible"]
JobState = Literal["queued", "running", "paused", "completed", "failed", "cancelled"]
ChapterState = Literal["pending", "translating", "completed", "failed", "skipped"]


@dataclass
class RawChapter:
    index: int
    title: str
    content: str
    from_toc: bool = False


@dataclass
class ParsedDocument:
    title: str
    author: str
    toc_chapters: list[RawChapter] = field(default_factory=list)
    full_text: str = ""
    source_format: str = ""


@dataclass
class SplitResult:
    split_mode: SplitMode
    has_chapters: bool
    chapters: list[RawChapter]


@dataclass
class TranslationSettings:
    provider: ProviderType = "gemini"
    model: str = "gemini-2.5-flash"
    base_url: str = ""
    api_key: str = ""
    genre: str = "auto"
    include_footnotes: bool = True
    max_units: Optional[int] = None  # None = translate all
    start_from_unit: int = 1
