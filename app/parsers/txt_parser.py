from __future__ import annotations

from pathlib import Path
from charset_normalizer import from_bytes

from app.models import ParsedDocument
from app.parsers.utils import normalize_text


def decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "utf-16", "utf-16-le", "utf-16-be"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    match = from_bytes(raw).best()
    if match is not None:
        return str(match)
    return raw.decode("utf-8", errors="replace")


def parse_txt(file_path: Path, title_hint: str) -> ParsedDocument:
    raw = file_path.read_bytes()
    text = normalize_text(decode_bytes(raw))
    return ParsedDocument(
        title=title_hint,
        author="",
        toc_chapters=[],
        full_text=text,
        source_format="txt",
    )
