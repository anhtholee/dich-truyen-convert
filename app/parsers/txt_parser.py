from __future__ import annotations

import codecs
from pathlib import Path
from charset_normalizer import from_bytes

from app.models import ParsedDocument
from app.parsers.utils import normalize_text


def decode_bytes(raw: bytes) -> str:
    if not raw:
        return ""
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig", errors="replace")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass

    match = from_bytes(raw).best()
    if match is not None:
        return str(match)

    for enc in ("gb18030", "big5", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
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
