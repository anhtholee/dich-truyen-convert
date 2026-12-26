from __future__ import annotations

import shutil
import struct
from pathlib import Path
from bs4 import BeautifulSoup
import mobi

from app.models import ParsedDocument, RawChapter
from app.parsers.txt_parser import decode_bytes
from app.parsers.utils import html_to_text, is_likely_toc_only, normalize_text
from app.security import parse_xml_safely


MAX_PALMDOC_RECORD_DECOMPRESSED = 5 * 1024 * 1024
MAX_PALMDOC_TOTAL_BYTES = 100 * 1024 * 1024
MAX_NCX_FILE_BYTES = 10 * 1024 * 1024


def _decompress_palmdoc(data: bytes, max_output_bytes: int = MAX_PALMDOC_RECORD_DECOMPRESSED) -> bytes:
    """Decompress PalmDOC LZ77 record with strict output bounds to prevent decompression bombs."""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        c = data[i]
        i += 1
        if 1 <= c <= 8:
            out.extend(data[i : i + c])
            i += c
        elif c <= 0x7F:
            out.append(c)
        elif c >= 0xC0:
            out.append(0x20)
            out.append(c ^ 0x80)
        else:
            if i >= n:
                break
            c2 = data[i]
            i += 1
            pair = ((c << 8) | c2) & 0x3FFF
            dist = pair >> 3
            length = (pair & 0x07) + 3
            if dist == 0 or dist > len(out):
                continue
            for _ in range(length):
                out.append(out[-dist])
        if len(out) > max_output_bytes:
            raise ValueError("Dữ liệu giải nén PalmDOC vượt giới hạn cho phép.")
    return bytes(out)


def _fallback_parse_palmdoc(file_path: Path, title_hint: str) -> ParsedDocument:
    """Pure-Python PalmDOC/PRC fallback reader when mobi.extract fails."""
    raw = file_path.read_bytes()
    if len(raw) < 78:
        raise ValueError("File PRC không hợp lệ hoặc quá nhỏ.")

    num_records = struct.unpack(">H", raw[76:78])[0]
    offsets: list[int] = []
    pos = 78
    for _ in range(num_records):
        if pos + 8 > len(raw):
            break
        rec_offset = struct.unpack(">I", raw[pos : pos + 4])[0]
        offsets.append(rec_offset)
        pos += 8

    if not offsets:
        raise ValueError("Không tìm thấy record dữ liệu trong file PRC.")

    records: list[bytes] = []
    for idx, start in enumerate(offsets):
        end = offsets[idx + 1] if idx + 1 < len(offsets) else len(raw)
        records.append(raw[start:end])

    header0 = records[0]
    if len(header0) < 16:
        raise ValueError("Header PalmDOC không hợp lệ.")

    compression, _, _, text_records, _ = struct.unpack(">HHIIH", header0[:14])
    encoding = "utf-8"
    if len(header0) >= 32 and header0[16:20] == b"MOBI":
        text_encoding = struct.unpack(">I", header0[28:32])[0]
        if text_encoding == 1252:
            encoding = "cp1252"

    chunks: list[bytes] = []
    total_bytes = 0
    max_rec = min(len(records) - 1, text_records)
    for r_idx in range(1, max_rec + 1):
        rec = records[r_idx]
        if compression == 1:
            part = rec
        elif compression == 2:
            part = _decompress_palmdoc(rec)
        else:
            raise ValueError(f"Định dạng nén PRC ({compression}) chưa được hỗ trợ ở fallback.")
        total_bytes += len(part)
        if total_bytes > MAX_PALMDOC_TOTAL_BYTES:
            raise ValueError("Tổng dữ liệu giải nén PRC vượt giới hạn an toàn.")
        chunks.append(part)

    raw_bytes = b"".join(chunks)
    if encoding == "utf-8":
        decoded = decode_bytes(raw_bytes)
    else:
        decoded = raw_bytes.decode(encoding, errors="replace")

    if "<html" in decoded.lower() or "<p" in decoded.lower():
        text = html_to_text(decoded)
    else:
        text = normalize_text(decoded)

    return ParsedDocument(
        title=title_hint,
        author="",
        toc_chapters=[],
        full_text=text,
        source_format="prc",
    )


def _extract_ncx_chapters(ncx_path: Path, html_text: str) -> list[RawChapter]:
    """Parse NCX navPoints against unpacked HTML anchors."""
    try:
        if ncx_path.stat().st_size > MAX_NCX_FILE_BYTES:
            return []
        root = parse_xml_safely(ncx_path.read_bytes(), max_bytes=MAX_NCX_FILE_BYTES)
    except Exception:
        return []

    nav_entries: list[tuple[str, str]] = []
    for nav_point in root.iter():
        if nav_point.tag.endswith("navPoint"):
            label_el = None
            content_el = None
            for child in nav_point:
                if child.tag.endswith("navLabel"):
                    for sub in child.iter():
                        if sub.tag.endswith("text") and sub.text:
                            label_el = sub.text.strip()
                elif child.tag.endswith("content"):
                    content_el = child.attrib.get("src", "")
            if label_el and content_el:
                nav_entries.append((" ".join(label_el.split()), content_el))

    if len(nav_entries) < 2:
        return []

    # Check if src uses filepos anchors or HTML id anchors
    raw_lower = html_text

    anchors: list[tuple[str, int]] = []
    for title, src in nav_entries:
        frag = src.split("#", 1)[1] if "#" in src else ""
        idx = -1
        if frag.startswith("filepos"):
            try:
                idx = int(frag.replace("filepos", ""))
            except ValueError:
                idx = -1
        elif frag:
            marker = f'id="{frag}"'
            idx = raw_lower.find(marker)
            if idx == -1:
                marker2 = f'name="{frag}"'
                idx = raw_lower.find(marker2)
        if idx == -1:
            # Fallback: search chapter title inside HTML text
            idx = raw_lower.find(title)
        if idx != -1 and (not anchors or idx > anchors[-1][1]):
            anchors.append((title, idx))

    if len(anchors) < 2:
        return []

    chapters: list[RawChapter] = []
    for i, (ch_title, start_pos) in enumerate(anchors):
        end_pos = anchors[i + 1][1] if i + 1 < len(anchors) else len(html_text)
        slice_html = html_text[start_pos:end_pos]
        body = html_to_text(slice_html)
        if is_likely_toc_only(ch_title, body):
            continue
        chapters.append(
            RawChapter(
                index=len(chapters) + 1,
                title=ch_title,
                content=body,
                from_toc=True,
            )
        )
    return chapters


def parse_prc(file_path: Path, title_hint: str) -> ParsedDocument:
    temp_dir: str | None = None
    try:
        temp_dir, filepath = mobi.extract(str(file_path))
        extracted_path = Path(filepath)
        temp_root = Path(temp_dir)

        total_extracted = sum(
            p.stat().st_size for p in temp_root.rglob("*") if p.is_file()
        )
        if total_extracted > MAX_PALMDOC_TOTAL_BYTES:
            raise ValueError("Tổng dữ liệu giải nén PRC vượt giới hạn an toàn.")

        if extracted_path.suffix.lower() in {".html", ".htm", ".xhtml"}:
            html_content = decode_bytes(extracted_path.read_bytes())
            soup = BeautifulSoup(html_content, "lxml")
            doc_title = title_hint
            if soup.title and soup.title.string and soup.title.string.strip():
                doc_title = soup.title.string.strip()

            full_text = html_to_text(html_content)
            toc_chapters: list[RawChapter] = []

            ncx_files = list(temp_root.rglob("*.ncx"))
            if ncx_files:
                toc_chapters = _extract_ncx_chapters(ncx_files[0], html_content)

            return ParsedDocument(
                title=doc_title,
                author="",
                toc_chapters=toc_chapters,
                full_text=full_text,
                source_format="prc",
            )
        elif extracted_path.suffix.lower() == ".epub":
            from app.parsers.epub_parser import parse_epub

            doc = parse_epub(extracted_path, title_hint)
            doc.source_format = "prc"
            return doc
        else:
            raw_text = decode_bytes(extracted_path.read_bytes())
            return ParsedDocument(
                title=title_hint,
                author="",
                toc_chapters=[],
                full_text=normalize_text(raw_text),
                source_format="prc",
            )
    except Exception:
        return _fallback_parse_palmdoc(file_path, title_hint)
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
