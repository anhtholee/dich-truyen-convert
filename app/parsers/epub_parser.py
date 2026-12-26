from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup

from app.models import ParsedDocument, RawChapter
from app.parsers.utils import html_to_text, is_likely_toc_only, normalize_text


def _flatten_toc(toc_items) -> list[tuple[str, str]]:
    """Flatten ebooklib TOC entries into (title, href) pairs."""
    result: list[tuple[str, str]] = []
    if not toc_items:
        return result
    for item in toc_items:
        if isinstance(item, epub.Link):
            result.append((item.title or "", item.href or ""))
        elif isinstance(item, tuple) and len(item) == 2:
            section, children = item
            if hasattr(section, "title") and getattr(section, "href", ""):
                result.append((section.title or "", section.href or ""))
            result.extend(_flatten_toc(children))
        elif isinstance(item, list):
            result.extend(_flatten_toc(item))
    return result


def _normalize_href(href: str) -> tuple[str, str]:
    clean = unquote(href or "").strip()
    if "#" in clean:
        path_part, frag = clean.split("#", 1)
    else:
        path_part, frag = clean, ""
    return Path(path_part).name.lower(), frag


def _slice_html_by_fragment(html_str: str, start_frag: str, end_frag: str | None) -> str:
    """Extract text between two fragment IDs within the same HTML document."""
    soup = BeautifulSoup(html_str, "lxml")
    if not start_frag:
        return html_to_text(html_str)

    start_el = soup.find(id=start_frag) or soup.find(attrs={"name": start_frag})
    if start_el is None:
        return html_to_text(html_str)

    end_el = None
    if end_frag:
        end_el = soup.find(id=end_frag) or soup.find(attrs={"name": end_frag})

    collected: list[str] = []
    # Collect text starting from start_el in document order
    started = False
    for el in soup.descendants:
        if el is start_el:
            started = True
        if end_el is not None and el is end_el:
            break
        if started and isinstance(el, str) and el.parent.name not in {"script", "style"}:
            collected.append(str(el))
    return normalize_text(" ".join(collected))


def parse_epub(file_path: Path, title_hint: str) -> ParsedDocument:
    book = epub.read_epub(str(file_path))

    titles = book.get_metadata("DC", "title")
    authors = book.get_metadata("DC", "creator")
    title = (titles[0][0].strip() if titles and titles[0][0] else "") or title_hint
    author = authors[0][0].strip() if authors and authors[0][0] else ""

    # Ordered spine documents
    spine_items: list[tuple[str, str, str]] = []  # (basename_lower, full_name, raw_html)
    doc_by_name: dict[str, str] = {}
    doc_by_basename: dict[str, str] = {}
    text_by_basename: dict[str, str] = {}

    spine_ids = [item_id for item_id, _ in (book.spine or [])]
    seen_ids: set[str] = set()

    def _get_doc_text(base_key: str, raw_html: str) -> str:
        cached = text_by_basename.get(base_key)
        if cached is None:
            cached = html_to_text(raw_html)
            text_by_basename[base_key] = cached
        return cached

    def _add_item(item):
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
            return
        name = item.get_name() or ""
        raw_html = item.get_content().decode("utf-8", errors="replace")
        base = Path(unquote(name)).name.lower()
        spine_items.append((base, name, raw_html))
        doc_by_name[unquote(name).lower()] = raw_html
        doc_by_basename[base] = raw_html

    for item_id in spine_ids:
        seen_ids.add(item_id)
        _add_item(book.get_item_with_id(item_id))

    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        if item.get_id() not in seen_ids:
            _add_item(item)

    full_parts = [_get_doc_text(base, raw_html) for base, _, raw_html in spine_items]
    full_text = normalize_text("\n\n".join(p for p in full_parts if p))

    # Extract TOC chapters
    toc_entries = _flatten_toc(book.toc)
    toc_chapters: list[RawChapter] = []

    if toc_entries:
        # Group anchors that point to the same file
        parsed_entries: list[tuple[str, str, str]] = []
        for entry_title, href in toc_entries:
            clean_title = " ".join(entry_title.split())
            if not clean_title or not href:
                continue
            base, frag = _normalize_href(href)
            if base in doc_by_basename:
                parsed_entries.append((clean_title, base, frag))

        spine_order = {base: idx for idx, (base, _, _) in enumerate(spine_items)}

        for i, (ch_title, base, frag) in enumerate(parsed_entries):
            html_content = doc_by_basename.get(base, "")
            if not html_content:
                continue

            next_base, next_frag = (
                (parsed_entries[i + 1][1], parsed_entries[i + 1][2])
                if i + 1 < len(parsed_entries)
                else ("", "")
            )

            if frag and next_base == base and next_frag:
                body = _slice_html_by_fragment(html_content, frag, next_frag)
            elif frag:
                body = _slice_html_by_fragment(html_content, frag, None)
            else:
                # Single file or span multiple spine files until next TOC entry
                start_idx = spine_order.get(base, -1)
                end_idx = spine_order.get(next_base, len(spine_items)) if next_base else len(spine_items)
                if start_idx != -1 and end_idx > start_idx + 1 and not next_frag:
                    chunk_texts = [_get_doc_text(spine_items[k][0], spine_items[k][2]) for k in range(start_idx, end_idx)]
                    body = normalize_text("\n\n".join(t for t in chunk_texts if t))
                else:
                    body = _get_doc_text(base, html_content)

            if is_likely_toc_only(ch_title, body):
                continue

            toc_chapters.append(
                RawChapter(
                    index=len(toc_chapters) + 1,
                    title=ch_title,
                    content=body,
                    from_toc=True,
                )
            )

    return ParsedDocument(
        title=title,
        author=author,
        toc_chapters=toc_chapters,
        full_text=full_text,
        source_format="epub",
    )
