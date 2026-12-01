from __future__ import annotations

import html
import io
import re
from pathlib import Path
from typing import Any
import pymupdf


def _resolve_font_css() -> tuple[str, pymupdf.Archive | None]:
    """Use installed Windows TrueType fonts with full Vietnamese Unicode coverage."""
    fonts_dir = Path("C:/Windows/Fonts")
    candidates = [
        ("times.ttf", "timesbd.ttf", "timesi.ttf", "VnSerif"),
        ("arial.ttf", "arialbd.ttf", "ariali.ttf", "VnSans"),
        ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "VnUI"),
    ]
    for reg, bold, italic, fam in candidates:
        if (fonts_dir / reg).exists():
            rules = [
                f"@font-face {{ font-family: '{fam}'; src: url('{reg}'); font-weight: normal; font-style: normal; }}"
            ]
            if (fonts_dir / bold).exists():
                rules.append(
                    f"@font-face {{ font-family: '{fam}'; src: url('{bold}'); font-weight: bold; font-style: normal; }}"
                )
            if (fonts_dir / italic).exists():
                rules.append(
                    f"@font-face {{ font-family: '{fam}'; src: url('{italic}'); font-weight: normal; font-style: italic; }}"
                )
            return "\n".join(rules), pymupdf.Archive(str(fonts_dir))
    return "", None


def _render_paragraphs(text: str) -> str:
    paras = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    if not paras:
        paras = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return "\n".join(
        f"<p>{html.escape(ln.strip())}</p>"
        for p in paras
        for ln in p.split("\n")
        if ln.strip()
    )


def _render_story_bytes(
    html_str: str,
    font_archive: pymupdf.Archive | None,
    on_element_pos: Any = None,
) -> tuple[bytes, int]:
    """Render a self-contained HTML snippet via pymupdf.Story into PDF bytes and page count."""
    story = pymupdf.Story(html=html_str, archive=font_archive)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    mediabox = pymupdf.paper_rect("a4")
    page_rect = mediabox + (50, 56, -50, -56)

    current_page = [0]

    def _wrapped_cb(el: Any) -> None:
        on_element_pos(el, current_page[0])

    more = True
    while more:
        current_page[0] += 1
        dev = writer.begin_page(mediabox)
        more, _ = story.place(page_rect)
        if on_element_pos is not None:
            story.element_positions(_wrapped_cb)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue(), current_page[0]


def _build_chapter_block(ch: dict[str, Any], has_chapters: bool, include_footnotes: bool) -> str:
    idx = int(ch["unit_index"])
    ch_title = html.escape(ch["title"])
    heading = (
        f'<h2 id="ch-{idx}">{ch_title}</h2>'
        if has_chapters
        else f'<p class="chunk-hdr" id="ch-{idx}">{ch_title}</p>'
    )
    body_html = _render_paragraphs(ch.get("translated_text") or "")

    fn_html = ""
    footnotes = (ch.get("footnotes_text") or "").strip()
    if include_footnotes and footnotes:
        fn_items = "".join(
            f"<li>{html.escape(ln.strip().lstrip('-•* '))}</li>"
            for ln in footnotes.splitlines()
            if ln.strip()
        )
        fn_html = f'<div class="footnotes"><div class="fn-lbl">Chú giải</div><ul>{fn_items}</ul></div>'

    return f'<div class="chapter-block">{heading}{body_html}{fn_html}</div>'


def _wrap_html_doc(body_html: str, css: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<style>{css}</style>
</head>
<body>
{body_html}
</body>
</html>"""


def export_pdf(job: dict[str, Any], chapters: list[dict[str, Any]]) -> bytes:
    title = html.escape(job.get("title") or "Truyện đã dịch")
    author = html.escape(job.get("author") or "")
    has_chapters = bool(job.get("has_chapters"))
    include_footnotes = bool(job.get("include_footnotes"))
    font_face_css, font_archive = _resolve_font_css()
    font_family = "VnSerif, VnSans, VnUI, serif" if font_face_css else "sans-serif"

    shared_css = f"""
  {font_face_css}
  @page {{
    size: A4;
    margin: 22mm 18mm 22mm 18mm;
  }}
  body {{
    font-family: {font_family};
    font-size: 11.5pt;
    line-height: 1.6;
    color: #1b1d21;
  }}
  .cover {{
    text-align: center;
    margin-top: 25mm;
    margin-bottom: 18mm;
  }}
  h1 {{
    font-size: 22pt;
    margin-bottom: 6pt;
  }}
  .author {{
    font-style: italic;
    color: #555;
    font-size: 12pt;
  }}
  .toc-page {{
    page-break-before: always;
    margin-bottom: 10mm;
  }}
  .toc-page h2 {{
    font-size: 15pt;
    margin-bottom: 8pt;
    border-bottom: 1pt solid #ccc;
    padding-bottom: 4pt;
  }}
  .toc-page ol {{
    padding-left: 16pt;
  }}
  .toc-page li {{
    margin-bottom: 4pt;
  }}
  .toc-page a {{
    color: #1a5fb4;
    text-decoration: none;
  }}
  h2 {{
    font-size: 14.5pt;
    margin-top: 0;
    margin-bottom: 10pt;
    color: #111;
  }}
  .chunk-hdr {{
    font-size: 10pt;
    font-weight: bold;
    color: #666;
    margin-top: 10pt;
  }}
  p {{
    margin: 0 0 7pt 0;
    text-align: justify;
  }}
  .footnotes {{
    margin-top: 12pt;
    padding: 8pt 10pt;
    background-color: #f4f2ec;
    border-left: 2.5pt solid #8c7b5c;
    font-size: 9.5pt;
  }}
  .fn-lbl {{
    font-weight: bold;
    margin-bottom: 4pt;
  }}
  .footnotes ul {{
    margin: 0;
    padding-left: 14pt;
  }}
"""

    toc_html = ""
    if has_chapters and chapters:
        toc_items = "\n".join(
            f'<li><a href="#ch-{int(ch["unit_index"])}">{html.escape(ch["title"])}</a></li>'
            for ch in chapters
        )
        toc_html = f"""
        <div class="toc-page">
          <h2>Mục lục</h2>
          <ol>{toc_items}</ol>
        </div>"""

    author_html = f'<p class="author">Tác giả: {author}</p>' if author else ""
    front_html = _wrap_html_doc(
        f'<div class="cover"><h1>{title}</h1>{author_html}</div>{toc_html}',
        shared_css,
    )

    toc_links: list[tuple[int, pymupdf.Rect, str]] = []

    def _on_front_el(el_pos: Any, page_num: int) -> None:
        if not has_chapters:
            return
        if getattr(el_pos, "open_close", 0) & 1:
            href = getattr(el_pos, "href", None)
            if href and isinstance(href, str) and href.startswith("#"):
                rect = getattr(el_pos, "rect", None)
                if rect:
                    toc_links.append((page_num - 1, pymupdf.Rect(rect), href[1:]))

    front_bytes, _ = _render_story_bytes(front_html, font_archive, _on_front_el)

    merged_doc = pymupdf.open()
    try:
        with pymupdf.open(stream=front_bytes, filetype="pdf") as front_doc:
            merged_doc.insert_pdf(front_doc)

        toc_outline: list[list[Any]] = []
        chapter_pages: dict[str, int] = {}

        if has_chapters:
            # Render each chapter independently so PyMuPDF Story stays O(N) instead of O(N^2) on long novels
            for ch in chapters:
                idx = int(ch["unit_index"])
                start_page_0 = len(merged_doc)
                chapter_pages[f"ch-{idx}"] = start_page_0
                toc_outline.append([1, ch["title"], start_page_0 + 1])

                ch_html = _wrap_html_doc(
                    _build_chapter_block(ch, has_chapters=True, include_footnotes=include_footnotes),
                    shared_css,
                )
                ch_bytes, _ = _render_story_bytes(ch_html, font_archive)
                with pymupdf.open(stream=ch_bytes, filetype="pdf") as ch_doc:
                    merged_doc.insert_pdf(ch_doc)
        else:
            # Batch chunked content in small groups to avoid unnecessary blank page breaks
            batch_size = 15
            for i in range(0, len(chapters), batch_size):
                batch = chapters[i : i + batch_size]
                batch_body = "".join(
                    _build_chapter_block(ch, has_chapters=False, include_footnotes=include_footnotes)
                    for ch in batch
                )
                batch_bytes, _ = _render_story_bytes(_wrap_html_doc(batch_body, shared_css), font_archive)
                with pymupdf.open(stream=batch_bytes, filetype="pdf") as batch_doc:
                    merged_doc.insert_pdf(batch_doc)

        if has_chapters:
            if toc_outline:
                merged_doc.set_toc(toc_outline)
            for page_idx, rect, target_id in toc_links:
                if target_id in chapter_pages and 0 <= page_idx < len(merged_doc):
                    merged_doc[page_idx].insert_link(
                        {
                            "kind": pymupdf.LINK_GOTO,
                            "from": rect,
                            "page": chapter_pages[target_id],
                        }
                    )

        try:
            merged_doc.subset_fonts()
        except Exception:
            pass
        return merged_doc.tobytes(garbage=4, deflate=True)
    finally:
        merged_doc.close()
