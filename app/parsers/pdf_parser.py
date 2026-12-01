from __future__ import annotations

from pathlib import Path
import pymupdf

from app.models import ParsedDocument, RawChapter
from app.parsers.utils import normalize_text


def _find_title_offset(page_text: str, title: str) -> int:
    """Locate approximate character offset of a TOC title on a PDF page."""
    clean_title = " ".join(title.split()).lower()
    if not clean_title:
        return 0
    lowered = page_text.lower()
    idx = lowered.find(clean_title)
    if idx != -1:
        return idx
    short_key = clean_title[: min(24, len(clean_title))].strip()
    if short_key:
        idx = lowered.find(short_key)
        if idx != -1:
            return idx
    return 0


def _extract_toc_chapters(doc: pymupdf.Document, page_texts: list[str]) -> list[RawChapter]:
    toc = doc.get_toc(simple=True) or []
    if not toc:
        return []

    # Build monotonic anchor positions (page_idx, char_offset, title)
    # Prefer top-level or deepest meaningful chapter entries
    anchors: list[tuple[int, int, str]] = []
    num_pages = len(page_texts)
    for level, title, page_num in toc:
        p_idx = max(0, min(num_pages - 1, int(page_num) - 1))
        clean_title = " ".join(str(title).split())
        if not clean_title:
            continue
        offset = _find_title_offset(page_texts[p_idx], clean_title)
        if anchors and p_idx == anchors[-1][0] and offset <= anchors[-1][1]:
            # Avoid backward/duplicate anchor on same page unless strictly later
            continue
        anchors.append((p_idx, offset, clean_title))

    if len(anchors) < 2:
        return []

    chapters: list[RawChapter] = []
    for i, (start_p, start_off, title) in enumerate(anchors):
        if i + 1 < len(anchors):
            end_p, end_off, _ = anchors[i + 1]
        else:
            end_p = num_pages - 1
            end_off = len(page_texts[end_p])

        parts: list[str] = []
        if start_p == end_p:
            parts.append(page_texts[start_p][start_off:end_off])
        else:
            parts.append(page_texts[start_p][start_off:])
            for p in range(start_p + 1, end_p):
                parts.append(page_texts[p])
            parts.append(page_texts[end_p][:end_off])

        body = normalize_text("\n\n".join(parts))
        if len(body) < 40:
            continue
        chapters.append(
            RawChapter(
                index=len(chapters) + 1,
                title=title,
                content=body,
                from_toc=True,
            )
        )
    return chapters


def parse_pdf(file_path: Path, title_hint: str) -> ParsedDocument:
    with pymupdf.open(str(file_path)) as doc:
        meta = doc.metadata or {}
        title = (meta.get("title") or "").strip() or title_hint
        author = (meta.get("author") or "").strip()
        page_texts = [page.get_text("text") or "" for page in doc]
        toc_chapters = _extract_toc_chapters(doc, page_texts)

    full_text = normalize_text("\n\n".join(page_texts))
    return ParsedDocument(
        title=title,
        author=author,
        toc_chapters=toc_chapters,
        full_text=full_text,
        source_format="pdf",
    )
