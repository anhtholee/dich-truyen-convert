from __future__ import annotations

import html
import re
from typing import Any


def _render_paragraphs(text: str) -> str:
    paras = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    if not paras:
        paras = [ln.strip() for ln in text.split("\n") if ln.strip()]
    rendered: list[str] = []
    for p in paras:
        lines = [html.escape(ln.strip()) for ln in p.split("\n") if ln.strip()]
        if len(lines) > 1:
            for ln in lines:
                rendered.append(f"<p>{ln}</p>")
        elif lines:
            rendered.append(f"<p>{lines[0]}</p>")
    return "\n".join(rendered)


def _render_footnotes(footnotes: str) -> str:
    lines = [ln.strip() for ln in footnotes.splitlines() if ln.strip()]
    if not lines:
        return ""
    items = "\n".join(f"<li>{html.escape(ln.lstrip('-•* '))}</li>" for ln in lines)
    return f"""
    <aside class="footnotes">
      <div class="footnotes-title">Chú giải</div>
      <ul>{items}</ul>
    </aside>"""


def export_html(job: dict[str, Any], chapters: list[dict[str, Any]]) -> bytes:
    title = html.escape(job.get("title") or "Truyện đã dịch")
    author = html.escape(job.get("author") or "")
    has_chapters = bool(job.get("has_chapters"))

    toc_html = ""
    if has_chapters and chapters:
        toc_items = "\n".join(
            f'<li><a href="#ch-{ch["unit_index"]}">{html.escape(ch["title"])}</a></li>'
            for ch in chapters
        )
        toc_html = f"""
        <nav id="toc" class="toc">
          <h2>Mục lục</h2>
          <ol>{toc_items}</ol>
        </nav>"""

    body_sections: list[str] = []
    for ch in chapters:
        idx = ch["unit_index"]
        ch_title = html.escape(ch["title"])
        heading_html = (
            f'<h2>{ch_title}</h2>'
            if has_chapters
            else f'<h2 class="chunk-label">{ch_title}</h2>'
        )
        back_link = '<p class="back-toc"><a href="#toc">↑ Về mục lục</a></p>' if has_chapters else ""
        content_html = _render_paragraphs(ch.get("translated_text") or "")
        footnotes_html = (
            _render_footnotes(ch.get("footnotes_text") or "")
            if job.get("include_footnotes")
            else ""
        )
        body_sections.append(
            f"""
            <section id="ch-{idx}" class="chapter">
              {heading_html}
              {content_html}
              {footnotes_html}
              {back_link}
            </section>"""
        )

    author_line = f'<p class="author">Tác giả: {author}</p>' if author else ""
    doc_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    body {{
      font-family: "Segoe UI", "Times New Roman", Georgia, serif;
      max-width: 780px;
      margin: 0 auto;
      padding: 2.5rem 1.5rem 4rem;
      line-height: 1.75;
      color: #1f2328;
      background: #fcfbf8;
    }}
    header.book-header {{
      text-align: center;
      margin-bottom: 2.5rem;
      padding-bottom: 1.5rem;
      border-bottom: 1px solid #e2ddd3;
    }}
    h1 {{ font-size: 2rem; margin-bottom: 0.4rem; }}
    .author {{ color: #666; font-style: italic; margin: 0; }}
    .toc {{
      background: #f5f2eb;
      border: 1px solid #e5dfd3;
      border-radius: 8px;
      padding: 1.25rem 1.5rem;
      margin-bottom: 2.5rem;
    }}
    .toc h2 {{ margin-top: 0; font-size: 1.2rem; }}
    .toc ol {{ padding-left: 1.4rem; columns: 2; column-gap: 2rem; }}
    .toc li {{ margin-bottom: 0.35rem; break-inside: avoid; }}
    .toc a {{ color: #1a5fb4; text-decoration: none; }}
    .toc a:hover {{ text-decoration: underline; }}
    .chapter {{ margin-bottom: 3rem; padding-top: 1rem; border-top: 1px solid #ece7dd; }}
    .chapter h2 {{ font-size: 1.35rem; color: #16181d; margin-bottom: 1rem; }}
    .chapter h2.chunk-label {{ color: #6a6d75; font-size: 1rem; }}
    .chapter p {{ margin: 0 0 0.9rem; text-align: justify; }}
    .footnotes {{
      margin-top: 1.25rem;
      padding: 0.9rem 1.1rem;
      background: #f6f4ee;
      border-left: 3px solid #9c8c6c;
      font-size: 0.92rem;
    }}
    .footnotes-title {{ font-weight: 600; margin-bottom: 0.4rem; }}
    .footnotes ul {{ margin: 0; padding-left: 1.2rem; }}
    .back-toc {{ font-size: 0.85rem; margin-top: 1rem; }}
    .back-toc a {{ color: #6b7280; text-decoration: none; }}
    @media (max-width: 640px) {{
      .toc ol {{ columns: 1; }}
    }}
    @media print {{
      body {{ background: #fff; max-width: none; padding: 0; }}
      .back-toc {{ display: none; }}
      .chapter {{ page-break-before: always; border-top: none; }}
    }}
  </style>
</head>
<body>
  <header class="book-header">
    <h1>{title}</h1>
    {author_line}
  </header>
  {toc_html}
  <main>
    {''.join(body_sections)}
  </main>
</body>
</html>
"""
    return doc_html.encode("utf-8")
