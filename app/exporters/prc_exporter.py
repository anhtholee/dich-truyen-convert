from __future__ import annotations

import html
import re
import struct
import time
from typing import Any


def _build_mobi_html_and_offsets(job: dict[str, Any], chapters: list[dict[str, Any]]) -> bytes:
    """Build Mobipocket-compatible UTF-8 HTML with exact 10-digit filepos TOC anchors."""
    title = html.escape(job.get("title") or "Truyện đã dịch")
    author = html.escape(job.get("author") or "")
    has_chapters = bool(job.get("has_chapters"))

    header_html = f"<html><head><title>{title}</title></head><body>"
    header_html += f"<h1 align=\"center\">{title}</h1>"
    if author:
        header_html += f"<p align=\"center\"><i>Tác giả: {author}</i></p>"

    # Build chapter HTML fragments first so we can compute exact filepos offsets
    chapter_blocks: list[str] = []
    for ch in chapters:
        ch_title = html.escape(ch["title"])
        block_parts: list[str] = ["<mbp:pagebreak/>"]
        if has_chapters:
            block_parts.append(f"<h2>{ch_title}</h2>")
        else:
            block_parts.append(f"<p><b>{ch_title}</b></p>")

        text = (ch.get("translated_text") or "").strip()
        paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        if not paras:
            paras = [ln.strip() for ln in text.split("\n") if ln.strip()]
        for para in paras:
            for ln in para.split("\n"):
                s = ln.strip()
                if s:
                    block_parts.append(f"<p>{html.escape(s)}</p>")

        footnotes = (ch.get("footnotes_text") or "").strip()
        if job.get("include_footnotes") and footnotes:
            block_parts.append("<p><b>Chú giải:</b></p>")
            for fn_ln in footnotes.splitlines():
                s = fn_ln.strip()
                if s:
                    block_parts.append(f"<p><small>{html.escape(s)}</small></p>")

        chapter_blocks.append("".join(block_parts))

    if has_chapters and chapters:
        # Placeholder 10-digit filepos tokens so length is invariant when patched
        toc_lines = ["<mbp:pagebreak/><h2>Mục lục</h2>"]
        for i, ch in enumerate(chapters):
            toc_lines.append(
                f'<p><a filepos="0000000000">{html.escape(ch["title"])}</a></p>'
            )
        toc_template = "".join(toc_lines)
        prefix_bytes = (header_html + toc_template).encode("utf-8")

        offsets: list[int] = []
        cursor = len(prefix_bytes)
        for block in chapter_blocks:
            offsets.append(cursor)
            cursor += len(block.encode("utf-8"))

        # Patch exact 10-digit byte offsets in TOC
        toc_patched_lines = ["<mbp:pagebreak/><h2>Mục lục</h2>"]
        for i, ch in enumerate(chapters):
            toc_patched_lines.append(
                f'<p><a filepos="{offsets[i]:010d}">{html.escape(ch["title"])}</a></p>'
            )
        toc_final = "".join(toc_patched_lines)
        full_html = header_html + toc_final + "".join(chapter_blocks) + "</body></html>"
    else:
        full_html = header_html + "".join(chapter_blocks) + "</body></html>"

    return full_html.encode("utf-8")


def export_prc(job: dict[str, Any], chapters: list[dict[str, Any]]) -> bytes:
    """
    Generate a clean, uncompressed UTF-8 Mobipocket (.prc) ebook
    with PalmDB + MOBI header + chapter filepos hyperlinks.
    """
    title_str = (job.get("title") or "Truyện đã dịch").strip()
    title_bytes = title_str.encode("utf-8")[:64]

    html_bytes = _build_mobi_html_and_offsets(job, chapters)
    record_size = 4096
    text_records = [
        html_bytes[i : i + record_size] for i in range(0, len(html_bytes), record_size)
    ] or [b" "]
    num_text_records = len(text_records)

    # Record 0: PalmDOC (16 bytes) + MOBI header (232 bytes) + Full Title + padding
    mobi_header_len = 232
    full_name_offset = 16 + mobi_header_len
    rec0_body = bytearray(full_name_offset + len(title_bytes) + 2)

    # PalmDOC header: compression=1 (none), unused=0, text_len, record_count, record_size=4096, encryption=0
    struct.pack_into(
        ">HHIHHHH",
        rec0_body,
        0,
        1,
        0,
        len(html_bytes),
        num_text_records,
        record_size,
        0,
        0,
    )

    # MOBI header starts at byte 16
    rec0_body[16:20] = b"MOBI"
    struct.pack_into(">I", rec0_body, 20, mobi_header_len)
    struct.pack_into(">I", rec0_body, 24, 2)  # Mobipocket book
    struct.pack_into(">I", rec0_body, 28, 65001)  # UTF-8
    struct.pack_into(">I", rec0_body, 32, int(time.time()) & 0xFFFFFFFF)
    struct.pack_into(">I", rec0_body, 36, 6)  # MOBI format version 6
    # Unused index pointers set to 0xFFFFFFFF
    for off in range(40, 80, 4):
        struct.pack_into(">I", rec0_body, off, 0xFFFFFFFF)
    struct.pack_into(">I", rec0_body, 80, 1)  # First non-book index? keep safe
    struct.pack_into(">I", rec0_body, 84, full_name_offset)
    struct.pack_into(">I", rec0_body, 88, len(title_bytes))
    struct.pack_into(">I", rec0_body, 92, 0x042A)  # Vietnamese locale (1066)
    struct.pack_into(">I", rec0_body, 104, 6)  # Min version
    struct.pack_into(">I", rec0_body, 108, num_text_records + 1)  # First image/non-text index
    for off in (112, 116, 120, 124, 152, 156, 192, 208, 224, 240):
        if off + 4 <= full_name_offset:
            struct.pack_into(">I", rec0_body, off, 0xFFFFFFFF)
    struct.pack_into(">I", rec0_body, 128, 0)  # EXTH flags (none)

    rec0_body[full_name_offset : full_name_offset + len(title_bytes)] = title_bytes

    eof_record = b"\xe9\x8e\r\n"
    all_records = [bytes(rec0_body)] + text_records + [eof_record]
    total_records = len(all_records)

    # PalmDB Header (78 bytes) + Record Info List (8 bytes * total_records) + 2 zero bytes
    pdb_name = re.sub(r"[^A-Za-z0-9 _-]", "", title_str)[:31].encode("ascii", errors="ignore") or b"DichTruyen"
    pdb_header = bytearray(78)
    pdb_header[: len(pdb_name)] = pdb_name
    now_palm = int(time.time()) + 2082844800
    struct.pack_into(">HHIIIIII", pdb_header, 32, 0, 0, now_palm, now_palm, 0, 0, 0, 0)
    pdb_header[60:68] = b"BOOKMOBI"
    struct.pack_into(">IIH", pdb_header, 68, 0, 0, total_records)

    data_start = 78 + total_records * 8 + 2
    rec_info = bytearray()
    offset = data_start
    for idx, rec in enumerate(all_records):
        rec_info.extend(struct.pack(">IB3s", offset, 0, idx.to_bytes(3, "big")))
        offset += len(rec)

    out = bytearray()
    out.extend(pdb_header)
    out.extend(rec_info)
    out.extend(b"\x00\x00")
    for rec in all_records:
        out.extend(rec)
    return bytes(out)
