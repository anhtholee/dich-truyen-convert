from __future__ import annotations

import re
from typing import Optional

_PAIR_SEP_RE = re.compile(r"\s*(?:=|＝|->|→|=>)\s*")
_ANY_PAIR_SEP_RE = re.compile(r"(?:=|＝|->|→|=>|:|：)")


def _split_inline_note_entries(line: str) -> list[str]:
    """Split multiple 'Src = Dst' pairs written on one line (separated by , or ;) outside parentheses."""
    clean = (line or "").strip()
    if not clean:
        return []
    entries: list[str] = []
    start = 0
    depth = 0
    for idx, ch in enumerate(clean):
        if ch in "(（":
            depth += 1
        elif ch in ")）" and depth > 0:
            depth -= 1
        elif depth == 0 and ch in ",，;；":
            left = clean[start:idx].strip()
            right = clean[idx + 1 :].strip()
            if left and right and _ANY_PAIR_SEP_RE.search(left) and _ANY_PAIR_SEP_RE.search(right):
                entries.append(left)
                start = idx + 1
    tail = clean[start:].strip()
    if tail:
        entries.append(tail)
    return entries


def _parse_pair_entry(entry: str) -> Optional[tuple[str, str]]:
    """Parse a single bullet-trimmed 'Source = Target' entry if valid."""
    line = re.sub(r"^[-*•]\s*", "", entry).strip()
    if not line:
        return None
    parts = _PAIR_SEP_RE.split(line, maxsplit=1)
    if len(parts) != 2 and (":" in line or "：" in line):
        parts = [p.strip() for p in re.split(r"[:：]", line, maxsplit=1)]
    if len(parts) != 2:
        return None
    src = parts[0].strip()
    dst_raw = parts[1].strip()
    if not src or not dst_raw or len(src) > 40:
        return None
    return src, dst_raw


def parse_terminology_pairs(custom_notes: str) -> list[tuple[str, str]]:
    """Parse 'Source = Target' entries from custom_notes (newline, comma, or semicolon separated)."""
    pairs: list[tuple[str, str]] = []
    for raw_line in (custom_notes or "").splitlines():
        for entry in _split_inline_note_entries(raw_line):
            parsed = _parse_pair_entry(entry)
            if not parsed:
                continue
            src, dst_raw = parsed
            # Strip inline explanatory notes such as "Lâm Phong (nam chính, xưng Ta - Ngươi)"
            dst = re.sub(r"\s*[\(（][^\)）]*[\)）]\s*$", "", dst_raw).strip() or dst_raw
            if dst:
                pairs.append((src, dst))
    return pairs


def filter_terminology_for_text(
    pairs: list[tuple[str, str]],
    text: str,
    source_lang: str,
) -> list[tuple[str, str]]:
    """Return deduplicated (src, dst) pairs whose source term appears in text."""
    if not pairs or not text:
        return []
    is_cjk_source = source_lang == "zh"
    text_cmp = text if is_cjk_source else text.lower()
    seen: set[str] = set()
    matched: list[tuple[str, str]] = []
    for src, dst in pairs:
        key = src if is_cjk_source else src.lower()
        if key in seen:
            continue
        if key in text_cmp:
            seen.add(key)
            matched.append((src, dst))
    return matched


def filter_custom_notes_for_text(custom_notes: str, text: str, source_lang: str) -> str:
    """Keep all freeform rules verbatim while filtering 'Src = Dst' pair entries to terms present in text."""
    raw = (custom_notes or "").strip()
    if not raw:
        return ""
    is_cjk_source = source_lang == "zh"
    text_cmp = text if is_cjk_source else (text or "").lower()
    kept: list[str] = []
    for raw_line in raw.splitlines():
        for entry in _split_inline_note_entries(raw_line):
            line = entry.strip()
            if not line:
                continue
            parsed = _parse_pair_entry(line)
            if parsed:
                src_key = parsed[0] if is_cjk_source else parsed[0].lower()
                if src_key in text_cmp:
                    kept.append(line)
            else:
                kept.append(line)
    return "\n".join(kept)
