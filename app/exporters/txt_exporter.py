from __future__ import annotations

from typing import Any


def export_txt(job: dict[str, Any], chapters: list[dict[str, Any]]) -> bytes:
    title = job.get("title") or "Truyện đã dịch"
    author = job.get("author") or ""
    has_chapters = bool(job.get("has_chapters"))

    lines: list[str] = [title]
    if author:
        lines.append(f"Tác giả: {author}")
    lines.append("=" * 50)
    lines.append("")

    for ch in chapters:
        if has_chapters:
            lines.append(ch["title"])
            lines.append("-" * min(40, max(12, len(ch["title"]))))
        else:
            lines.append(f"[{ch['title']}]")
        lines.append("")
        lines.append((ch.get("translated_text") or "").strip())

        footnotes = (ch.get("footnotes_text") or "").strip()
        if job.get("include_footnotes") and footnotes:
            lines.append("")
            lines.append("Chú giải:")
            lines.append(footnotes)

        lines.append("")
        lines.append("")

    return "\n".join(lines).encode("utf-8")
