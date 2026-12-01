from __future__ import annotations

import io
import re
from typing import Any
import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


def _add_bookmark(paragraph, bookmark_name: str, bookmark_id: int) -> None:
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bookmark_id))
    start.set(qn("w:name"), bookmark_name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bookmark_id))
    paragraph._p.insert(0, start)
    paragraph._p.append(end)


def _add_internal_hyperlink(paragraph, anchor_name: str, text: str) -> None:
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("w:anchor"), anchor_name)
    hyperlink.set(qn("w:history"), "1")

    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1A5FB4")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    r_pr.append(color)
    r_pr.append(underline)
    new_run.append(r_pr)

    text_el = OxmlElement("w:t")
    text_el.text = text
    new_run.append(text_el)

    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def export_docx(job: dict[str, Any], chapters: list[dict[str, Any]]) -> bytes:
    document = docx.Document()
    normal_style = document.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)

    title = job.get("title") or "Truyện đã dịch"
    author = job.get("author") or ""
    has_chapters = bool(job.get("has_chapters"))

    title_para = document.add_heading(title, level=0)
    title_para.alignment = 1  # center
    if author:
        auth_para = document.add_paragraph(f"Tác giả: {author}")
        auth_para.alignment = 1

    if has_chapters and chapters:
        toc_heading = document.add_heading("Mục lục", level=1)
        _add_bookmark(toc_heading, "toc_top", 900000)
        for ch in chapters:
            p = document.add_paragraph()
            p.paragraph_format.space_after = Pt(3)
            _add_internal_hyperlink(p, f"ch_{int(ch['unit_index'])}", ch["title"])
        document.add_page_break()

    for idx_counter, ch in enumerate(chapters, start=1):
        unit_idx = int(ch["unit_index"])
        if has_chapters:
            h = document.add_heading(ch["title"], level=1)
            _add_bookmark(h, f"ch_{unit_idx}", idx_counter)
        else:
            p_lbl = document.add_paragraph()
            run_lbl = p_lbl.add_run(ch["title"])
            run_lbl.bold = True
            run_lbl.font.color.rgb = RGBColor(100, 100, 110)

        text = (ch.get("translated_text") or "").strip()
        paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        if not paras:
            paras = [ln.strip() for ln in text.split("\n") if ln.strip()]
        for para_text in paras:
            for line in para_text.split("\n"):
                s = line.strip()
                if s:
                    p = document.add_paragraph(s)
                    p.paragraph_format.space_after = Pt(6)
                    p.paragraph_format.line_spacing = 1.35

        footnotes = (ch.get("footnotes_text") or "").strip()
        if job.get("include_footnotes") and footnotes:
            fn_title = document.add_paragraph()
            r = fn_title.add_run("Chú giải:")
            r.bold = True
            r.font.size = Pt(10.5)
            for fn_line in footnotes.splitlines():
                s = fn_line.strip()
                if s:
                    fp = document.add_paragraph(s)
                    fp.paragraph_format.left_indent = Pt(18)
                    for run in fp.runs:
                        run.font.size = Pt(10)

        if has_chapters and idx_counter < len(chapters):
            document.add_page_break()

    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()
