from __future__ import annotations

import re
import tempfile
from pathlib import Path
import docx
import olefile

from app.models import ParsedDocument, RawChapter
from app.parsers.utils import is_likely_toc_only, normalize_text


def _parse_docx_document(file_path: Path, title_hint: str, source_format: str = "docx") -> ParsedDocument:
    document = docx.Document(str(file_path))
    props = document.core_properties
    title = (props.title or "").strip() or title_hint
    author = (props.author or "").strip()

    all_paragraphs: list[str] = []
    heading_chapters: list[RawChapter] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        all_paragraphs.append(text)

        style_name = (para.style.name if para.style else "") or ""
        is_heading = style_name.lower().startswith("heading 1") or style_name.lower().startswith("heading 2")
        if is_heading and len(text) <= 140:
            if current_title is not None:
                body = normalize_text("\n\n".join(current_lines))
                if not is_likely_toc_only(current_title, body):
                    heading_chapters.append(
                        RawChapter(
                            index=len(heading_chapters) + 1,
                            title=current_title,
                            content=body,
                            from_toc=True,
                        )
                    )
            current_title = text
            current_lines = [text]
        elif current_title is not None:
            current_lines.append(text)

    if current_title is not None:
        body = normalize_text("\n\n".join(current_lines))
        if not is_likely_toc_only(current_title, body):
            heading_chapters.append(
                RawChapter(
                    index=len(heading_chapters) + 1,
                    title=current_title,
                    content=body,
                    from_toc=True,
                )
            )

    full_text = normalize_text("\n\n".join(all_paragraphs))
    toc_chapters = heading_chapters if len(heading_chapters) >= 2 else []

    return ParsedDocument(
        title=title,
        author=author,
        toc_chapters=toc_chapters,
        full_text=full_text,
        source_format=source_format,
    )


def _convert_doc_with_word_com(doc_path: Path, out_docx_path: Path) -> bool:
    """Use installed Microsoft Word via COM to convert legacy .doc to .docx cleanly."""
    try:
        import pythoncom
        import win32com.client
    except ImportError:
        return False

    pythoncom.CoInitialize()
    word = None
    doc = None
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        # msoAutomationSecurityForceDisable = 3 (always disable VBA macros in untrusted .doc files)
        word.AutomationSecurity = 3
        doc = word.Documents.Open(
            str(doc_path.resolve()),
            ConfirmConversions=False,
            ReadOnly=True,
            AddToRecentFiles=False,
            UpdateLinks=0,
        )
        # wdFormatXMLDocument = 12
        doc.SaveAs2(str(out_docx_path.resolve()), FileFormat=12)
        return out_docx_path.exists() and out_docx_path.stat().st_size > 0
    except Exception:
        return False
    finally:
        try:
            if doc is not None:
                doc.Close(SaveChanges=False)
        except Exception:
            pass
        try:
            if word is not None:
                word.Quit()
        except Exception:
            pass
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass


def _fallback_parse_ole_doc(file_path: Path, title_hint: str) -> ParsedDocument:
    """Pure-Python fallback text extractor for legacy binary .doc files via olefile."""
    if not olefile.isOleFile(str(file_path)):
        raise ValueError("File .doc không đúng định dạng OLE2 hoặc bị hỏng.")

    with olefile.OleFileIO(str(file_path)) as ole:
        if not ole.exists("WordDocument"):
            raise ValueError("Không tìm thấy luồng WordDocument trong file .doc.")
        word_stream = ole.openstream("WordDocument").read()

    # Read FIB (File Information Block) base offsets to locate text region when possible
    # ccpText at offset 0x004C (4 bytes), fcMin at 0x0018 (4 bytes), fcMac at 0x001C (4 bytes)
    extracted_text = ""
    if len(word_stream) > 0x0200:
        import struct

        fc_min, fc_mac = struct.unpack("<II", word_stream[0x0018:0x0020])
        if 0x0200 <= fc_min < fc_mac <= len(word_stream):
            raw_slice = word_stream[fc_min:fc_mac]
            # Heuristic: check if slice is UTF-16LE (many 0x00 high bytes) or 8-bit CP1252/CP1258
            null_ratio = raw_slice[1::2].count(0) / max(1, len(raw_slice) // 2)
            if null_ratio > 0.35:
                decoded = raw_slice.decode("utf-16-le", errors="ignore")
            else:
                decoded = raw_slice.decode("cp1258", errors="ignore")
            # Word uses \r for paragraphs and \x07 for table cells, \x0c for page breaks
            decoded = decoded.replace("\r", "\n").replace("\x07", "\n").replace("\x0c", "\n")
            decoded = re.sub(r"[\x00-\x08\x0b\x0e-\x1f]", "", decoded)
            if len(decoded.strip()) > 100:
                extracted_text = normalize_text(decoded)

    if not extracted_text:
        # Last-resort UTF-16LE / ASCII printable chunk scan
        utf16_chunks = re.findall(rb"(?:[\x20-\x7e]\x00|[\x00-\xff][\x01-\x1e]){12,}", word_stream)
        parts = []
        for chunk in utf16_chunks:
            try:
                parts.append(chunk.decode("utf-16-le", errors="ignore"))
            except Exception:
                continue
        extracted_text = normalize_text("\n".join(parts))

    if not extracted_text:
        raise ValueError("Không thể trích xuất văn bản từ file .doc này.")

    return ParsedDocument(
        title=title_hint,
        author="",
        toc_chapters=[],
        full_text=extracted_text,
        source_format="doc",
    )


def parse_docx(file_path: Path, title_hint: str) -> ParsedDocument:
    return _parse_docx_document(file_path, title_hint, source_format="docx")


def parse_doc(file_path: Path, title_hint: str) -> ParsedDocument:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_docx = Path(tmp_dir) / f"{file_path.stem}.docx"
        if _convert_doc_with_word_com(file_path, tmp_docx):
            return _parse_docx_document(tmp_docx, title_hint, source_format="doc")
    return _fallback_parse_ole_doc(file_path, title_hint)
