from __future__ import annotations

import html
import io
import re
import uuid
from typing import Any
from ebooklib import epub


def _paragraphs_to_xhtml(text: str) -> str:
    paras = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    if not paras:
        paras = [ln.strip() for ln in text.split("\n") if ln.strip()]
    out: list[str] = []
    for p in paras:
        for ln in p.split("\n"):
            s = ln.strip()
            if s:
                out.append(f"<p>{html.escape(s)}</p>")
    return "\n".join(out)


def export_epub(job: dict[str, Any], chapters: list[dict[str, Any]]) -> bytes:
    book = epub.EpubBook()
    title = job.get("title") or "Truyện đã dịch"
    author = job.get("author") or "Không rõ"
    has_chapters = bool(job.get("has_chapters"))

    book.set_identifier(f"dich-truyen-{job.get('id', uuid.uuid4())}")
    book.set_title(title)
    book.set_language("vi")
    book.add_author(author)

    style_css = """
    body { font-family: Georgia, serif; line-height: 1.7; padding: 1em; }
    h1, h2 { text-align: center; margin-bottom: 1em; }
    p { text-indent: 1.2em; margin: 0.45em 0; text-align: justify; }
    .toc-list { list-style: none; padding-left: 0; }
    .toc-list li { margin: 0.4em 0; }
    .footnotes { margin-top: 1.5em; padding-top: 0.8em; border-top: 1px solid #ccc; font-size: 0.9em; }
    """
    nav_css = epub.EpubItem(
        uid="style_nav",
        file_name="style/nav.css",
        media_type="text/css",
        content=style_css.encode("utf-8"),
    )
    book.add_item(nav_css)

    spine: list[Any] = ["nav"]
    toc_links: list[epub.Link] = []
    chapter_items: list[epub.EpubHtml] = []

    for ch in chapters:
        idx = int(ch["unit_index"])
        ch_title = ch["title"]
        file_name = f"ch_{idx:04d}.xhtml"
        item = epub.EpubHtml(title=ch_title, file_name=file_name, lang="vi")
        item.add_item(nav_css)

        heading = f"<h2>{html.escape(ch_title)}</h2>" if has_chapters else ""
        body_xhtml = _paragraphs_to_xhtml(ch.get("translated_text") or "")

        footnotes_xhtml = ""
        footnotes = (ch.get("footnotes_text") or "").strip()
        if job.get("include_footnotes") and footnotes:
            fn_lines = "".join(
                f"<li>{html.escape(ln.strip().lstrip('-•* '))}</li>"
                for ln in footnotes.splitlines()
                if ln.strip()
            )
            footnotes_xhtml = f'<div class="footnotes"><strong>Chú giải:</strong><ul>{fn_lines}</ul></div>'

        item.content = f"""<html xmlns="http://www.w3.org/1999/xhtml" lang="vi">
<head><title>{html.escape(ch_title)}</title><link rel="stylesheet" href="style/nav.css" type="text/css"/></head>
<body>
  {heading}
  {body_xhtml}
  {footnotes_xhtml}
</body>
</html>"""
        book.add_item(item)
        chapter_items.append(item)
        if has_chapters:
            toc_links.append(epub.Link(file_name, ch_title, f"ch-{idx}"))

    if has_chapters and chapter_items:
        toc_page = epub.EpubHtml(title="Mục lục", file_name="toc_page.xhtml", lang="vi")
        toc_page.add_item(nav_css)
        li_html = "\n".join(
            f'<li><a href="ch_{int(ch["unit_index"]):04d}.xhtml">{html.escape(ch["title"])}</a></li>'
            for ch in chapters
        )
        toc_page.content = f"""<html xmlns="http://www.w3.org/1999/xhtml" lang="vi">
<head><title>Mục lục</title><link rel="stylesheet" href="style/nav.css" type="text/css"/></head>
<body>
  <h1>{html.escape(title)}</h1>
  <h2>Mục lục</h2>
  <ul class="toc-list">{li_html}</ul>
</body>
</html>"""
        book.add_item(toc_page)
        spine.append(toc_page)
        book.toc = [epub.Link("toc_page.xhtml", "Mục lục", "toc")] + toc_links
    else:
        book.toc = tuple(chapter_items)

    spine.extend(chapter_items)
    book.spine = spine
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    buf = io.BytesIO()
    epub.write_epub(buf, book)
    return buf.getvalue()
