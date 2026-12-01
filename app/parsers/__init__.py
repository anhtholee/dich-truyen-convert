from __future__ import annotations

from pathlib import Path
from app.models import ParsedDocument
from app.parsers.pdf_parser import parse_pdf
from app.parsers.epub_parser import parse_epub
from app.parsers.prc_parser import parse_prc
from app.parsers.doc_parser import parse_doc, parse_docx
from app.parsers.txt_parser import parse_txt

SUPPORTED_EXTENSIONS = {".pdf", ".epub", ".prc", ".mobi", ".doc", ".docx", ".txt"}


def parse_novel_file(file_path: Path, original_filename: str | None = None) -> ParsedDocument:
    name = original_filename or file_path.name
    ext = Path(name).suffix.lower()
    title_hint = Path(name).stem.strip() or "Truyện chưa đặt tên"

    if ext == ".pdf":
        return parse_pdf(file_path, title_hint)
    if ext == ".epub":
        return parse_epub(file_path, title_hint)
    if ext in {".prc", ".mobi"}:
        return parse_prc(file_path, title_hint)
    if ext == ".docx":
        return parse_docx(file_path, title_hint)
    if ext == ".doc":
        return parse_doc(file_path, title_hint)
    if ext == ".txt":
        return parse_txt(file_path, title_hint)

    raise ValueError(
        f"Định dạng '{ext}' chưa được hỗ trợ. Vui lòng chọn file PDF, EPUB, PRC, DOC, DOCX hoặc TXT."
    )
