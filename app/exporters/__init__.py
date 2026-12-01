from __future__ import annotations

from typing import Any
from app.exporters.html_exporter import export_html
from app.exporters.pdf_exporter import export_pdf
from app.exporters.epub_exporter import export_epub
from app.exporters.docx_exporter import export_docx
from app.exporters.prc_exporter import export_prc
from app.exporters.txt_exporter import export_txt

EXPORT_MIME_TYPES = {
    "pdf": "application/pdf",
    "epub": "application/epub+zip",
    "html": "text/html; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "prc": "application/x-mobipocket-ebook",
    "txt": "text/plain; charset=utf-8",
}


def export_novel(fmt: str, job: dict[str, Any], chapters: list[dict[str, Any]]) -> tuple[bytes, str]:
    key = fmt.lower().strip()
    if key == "pdf":
        return export_pdf(job, chapters), EXPORT_MIME_TYPES["pdf"]
    if key == "epub":
        return export_epub(job, chapters), EXPORT_MIME_TYPES["epub"]
    if key == "html":
        return export_html(job, chapters), EXPORT_MIME_TYPES["html"]
    if key == "docx":
        return export_docx(job, chapters), EXPORT_MIME_TYPES["docx"]
    if key == "prc":
        return export_prc(job, chapters), EXPORT_MIME_TYPES["prc"]
    if key == "txt":
        return export_txt(job, chapters), EXPORT_MIME_TYPES["txt"]
    raise ValueError(f"Định dạng xuất '{fmt}' không được hỗ trợ.")
