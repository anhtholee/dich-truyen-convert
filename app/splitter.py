from __future__ import annotations

import re
from statistics import median

from app.config import MAX_CHUNK_CHARS
from app.models import ParsedDocument, RawChapter, SplitResult


_EN_NUMBER_WORD = (
    r"(?:One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve|"
    r"Thirteen|Fourteen|Fifteen|Sixteen|Seventeen|Eighteen|Nineteen|"
    r"Twenty|Thirty|Forty|Fifty|Sixty|Seventy|Eighty|Ninety)"
    r"(?:[-\s]+(?:One|Two|Three|Four|Five|Six|Seven|Eight|Nine))?"
)
_ZH_NUMBER = r"[零〇一二三四五六七八九十百千万两\d]+"

_CHAPTER_RE = re.compile(
    rf"^\s*(?:"
    # Vietnamese convert headings
    rf"(?:Quyển\s+[^\n:–—-]{{1,30}}\s*[-–—:]\s*)?"
    rf"(?:Chương|Hồi|Tiết|Phần|Chapter|Ch\.?)\s+"
    rf"(?:thứ\s+)?(?:\d+|[IVXLCDM]+|[MộtHaiBaBốnNămSáuBảyTámChínMườiLinhLẻMốtTưLămNhấtNhịTamTứNgũLụcThấtBátCửuThậpBáchThiênVạn\s]{{1,25}})"
    rf"(?:\s*[:.\-–—]\s*[^\n]{{0,100}}|\s+[^\n]{{0,100}})?"
    rf"|Đệ\s+(?:\d+|[NhấtNhịTamTứNgũLụcThấtBátCửuThậpBáchThiênVạn\s]{{1,20}})\s+(?:chương|hồi)(?:\s*[:.\-–—]?\s*[^\n]{{0,100}})?"
    rf"|(?:Văn án|Lời mở đầu|Mở đầu|Tự chương|Vĩ thanh|Hậu ký|Ngoại truyện(?:\s+\d+)?)(?:\s*[:.\-–—]\s*[^\n]{{0,80}})?"
    # Chinese raw headings
    rf"|(?:第\s*{_ZH_NUMBER}\s*[卷部篇]\s*[:：\-–—\s]*)?第\s*{_ZH_NUMBER}\s*[章节回節篇幕話话](?:\s*[:：.\-–—]\s*[^\n]{{0,100}}|\s+[^\n]{{0,100}})?"
    rf"|(?:楔子|序章|序言|序幕|引子|引言|前言|终章|終章|尾声|尾聲|后记|後記|番外(?:\s*{_ZH_NUMBER})?)(?:\s*[:：.\-–—]\s*[^\n]{{0,80}})?"
    # English headings
    rf"|(?:(?:Book|Part|Volume|Act)\s+(?:\d+|[IVXLCDM]+|{_EN_NUMBER_WORD})\s*[:.\-–—]\s*)?"
    rf"(?:Chapter|Ch\.?|Part|Book|Volume|Act)\s+(?:\d+|[IVXLCDM]+|{_EN_NUMBER_WORD})(?:\s*[:.\-–—]\s*[^\n]{{0,100}}|\s+[^\n]{{0,100}})?"
    rf"|(?:Prologue|Epilogue|Prelude|Interlude(?:\s+(?:\d+|[IVXLCDM]+))?|Preface|Foreword|Afterword|Author'?s\s+Note)(?:\s*[:.\-–—]\s*[^\n]{{0,80}})?"
    rf")\s*$",
    re.IGNORECASE,
)

_NUMBERED_CHAPTER_RE = re.compile(
    rf"^\s*(?:"
    rf"(?:(?:Quyển\s+[^\n:–—-]{{1,30}}\s*[-–—:]\s*)?(?:Chương|Hồi|Chapter)\s+(?:thứ\s+)?(?:\d+|[IVXLCDM]+)|Đệ\s+)"
    rf"|(?:第\s*{_ZH_NUMBER}\s*[卷部篇]\s*[:：\-–—\s]*)?第\s*{_ZH_NUMBER}\s*[章节回節篇幕話话]"
    rf"|(?:(?:Book|Part|Volume|Act)\s+(?:\d+|[IVXLCDM]+|{_EN_NUMBER_WORD})\s*[:.\-–—]\s*)?(?:Chapter|Ch\.?|Part|Book|Volume|Act)\s+(?:\d+|[IVXLCDM]+|{_EN_NUMBER_WORD})\b"
    rf")",
    re.IGNORECASE,
)


def _is_valid_heading_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 120:
        return False
    # Reject lines that look like mid-sentence prose or dialogue
    if s.endswith((",", ";", "…", "，", "；", "。", "、")) or s.startswith(('"', "“", "‘", "-", "—", "「", "『")):
        return False
    return bool(_CHAPTER_RE.match(s))


def _validate_chapters(chapters: list[RawChapter], total_chars: int) -> bool:
    if not chapters:
        return False
    if total_chars < 100:
        return False

    lengths = [len(ch.content.strip()) for ch in chapters]
    non_trivial = [ln for ln in lengths if ln >= 120]

    if len(chapters) == 1:
        return total_chars <= 25000 and lengths[0] >= 120

    if len(non_trivial) < 2:
        return False

    med = median(lengths)
    if med < 150:
        return False

    covered = sum(lengths)
    if covered < total_chars * 0.45:
        return False

    return True


def _split_by_regex(full_text: str) -> list[RawChapter]:
    lines = full_text.split("\n")
    candidates: list[tuple[int, str]] = []
    for idx, line in enumerate(lines):
        if _is_valid_heading_line(line):
            candidates.append((idx, " ".join(line.strip().split())))

    if not candidates:
        return []

    # Require at least 2 numbered chapters unless the text is very short
    numbered_count = sum(1 for _, title in candidates if _NUMBERED_CHAPTER_RE.match(title))
    if numbered_count < 2 and len(full_text) > 25000:
        return []

    # Build raw sections and filter out consecutive TOC index lines (body < 80 chars)
    sections: list[RawChapter] = []
    for i, (start_line, title) in enumerate(candidates):
        end_line = candidates[i + 1][0] if i + 1 < len(candidates) else len(lines)
        body_lines = lines[start_line + 1 : end_line]
        body_text = "\n".join(body_lines).strip()

        # Skip TOC index entries at top of file where next heading appears right away
        if len(body_text) < 80 and i + 1 < len(candidates):
            continue

        full_body = f"{title}\n\n{body_text}".strip() if body_text else title
        sections.append(
            RawChapter(
                index=len(sections) + 1,
                title=title,
                content=full_body,
                from_toc=False,
            )
        )

    if not sections:
        return []

    # Preserve substantial prologue before first detected chapter if >= 300 chars
    first_line = candidates[0][0]
    if first_line > 0:
        prologue = "\n".join(lines[:first_line]).strip()
        if len(prologue) >= 300 and not _looks_like_toc_block(prologue):
            sections.insert(
                0,
                RawChapter(
                    index=1,
                    title="Mở đầu",
                    content=prologue,
                    from_toc=False,
                ),
            )
            for idx, ch in enumerate(sections, start=1):
                ch.index = idx

    return sections


def _looks_like_toc_block(text: str) -> bool:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) < 3:
        return False
    heading_hits = sum(1 for ln in lines if _is_valid_heading_line(ln))
    return heading_hits >= max(2, len(lines) * 0.5)


_SENTENCE_END_RE = re.compile(r"[。！？!?…]+[”\"』」\)\]]*|(?<!\d)\.(?!\d)[”\"』」\)\]]*")


def _split_sentences(line: str) -> list[str]:
    """Split a single line into sentence units while keeping ending punctuation and closing quotes attached."""
    out: list[str] = []
    pos = 0
    for match in _SENTENCE_END_RE.finditer(line):
        seg = line[pos : match.end()].strip()
        if seg:
            out.append(seg)
        pos = match.end()
    tail = line[pos:].strip()
    if tail:
        out.append(tail)
    return out or ([line.strip()] if line.strip() else [])


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Split an oversized block at single newlines first, then sentences, then max_chars as last resort."""
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    units: list[str] = []
    for ln in lines:
        if len(ln) <= max_chars:
            units.append(ln)
            continue
        for sent in _split_sentences(ln):
            if len(sent) <= max_chars:
                units.append(sent)
            else:
                for start in range(0, len(sent), max_chars):
                    piece = sent[start : start + max_chars].strip()
                    if piece:
                        units.append(piece)

    packed: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for unit in units:
        sep = 1 if cur else 0
        if cur and cur_len + sep + len(unit) > max_chars:
            packed.append("\n".join(cur))
            cur = [unit]
            cur_len = len(unit)
        else:
            cur.append(unit)
            cur_len += sep + len(unit)
    if cur:
        packed.append("\n".join(cur))
    return packed


def split_by_length(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[RawChapter]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    if not paragraphs:
        paragraphs = [ln.strip() for ln in text.split("\n") if ln.strip()]

    chunks: list[RawChapter] = []
    current_parts: list[str] = []
    current_len = 0

    for para in paragraphs:
        # Handle single oversized paragraph cleanly (single-newline / sentence / fallback boundaries)
        if len(para) > max_chars:
            if current_parts:
                chunks.append(
                    RawChapter(
                        index=len(chunks) + 1,
                        title=f"Phần {len(chunks) + 1}",
                        content="\n\n".join(current_parts),
                        from_toc=False,
                    )
                )
                current_parts = []
                current_len = 0
            for sub in _split_oversized_block(para, max_chars):
                chunks.append(
                    RawChapter(
                        index=len(chunks) + 1,
                        title=f"Phần {len(chunks) + 1}",
                        content=sub,
                        from_toc=False,
                    )
                )
            continue

        added_len = len(para) + (2 if current_parts else 0)
        if current_len + added_len > max_chars and current_parts:
            chunks.append(
                RawChapter(
                    index=len(chunks) + 1,
                    title=f"Phần {len(chunks) + 1}",
                    content="\n\n".join(current_parts),
                    from_toc=False,
                )
            )
            current_parts = [para]
            current_len = len(para)
        else:
            current_parts.append(para)
            current_len += added_len

    if current_parts:
        chunks.append(
            RawChapter(
                index=len(chunks) + 1,
                title=f"Phần {len(chunks) + 1}",
                content="\n\n".join(current_parts),
                from_toc=False,
            )
        )

    return chunks


def split_novel(doc: ParsedDocument, max_chunk_chars: int = MAX_CHUNK_CHARS) -> SplitResult:
    """
    3-tier chapter splitting:
      1. TOC chapters from original file if valid
      2. Regex chapter detection + validation
      3. Length-based chunks fallback
    """
    total_chars = len(doc.full_text.strip())

    # Tier 1: TOC
    if _validate_chapters(doc.toc_chapters, total_chars):
        chapters = [
            RawChapter(
                index=idx,
                title=ch.title,
                content=ch.content,
                from_toc=True,
            )
            for idx, ch in enumerate(doc.toc_chapters, start=1)
        ]
        return SplitResult(split_mode="toc", has_chapters=True, chapters=chapters)

    # Tier 2: Regex + validation
    regex_chapters = _split_by_regex(doc.full_text)
    if _validate_chapters(regex_chapters, total_chars):
        return SplitResult(split_mode="regex", has_chapters=True, chapters=regex_chapters)

    # Tier 3: Length chunks
    chunks = split_by_length(doc.full_text, max_chars=max_chunk_chars)
    return SplitResult(split_mode="chunk", has_chapters=False, chapters=chunks)


def split_long_chapter_for_llm(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split an oversized chapter at paragraph boundaries for safe LLM translation."""
    clean = text.strip()
    if len(clean) <= max_chars:
        return [clean] if clean else []
    sub_chunks = split_by_length(clean, max_chars=max_chars)
    return [c.content for c in sub_chunks if c.content.strip()]
