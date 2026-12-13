from __future__ import annotations

from typing import Any


def _select_relevant_glossary_items(
    entries: dict[str, str],
    source_chunk: str,
    recent_limit: int,
) -> list[tuple[str, str]]:
    """Return every entry appearing in source_chunk plus up to recent_limit recent entries."""
    if not entries:
        return []
    src_lower = (source_chunk or "").lower()
    matched: list[tuple[str, str]] = []
    matched_keys: set[str] = set()
    if src_lower:
        for k, v in entries.items():
            if k.lower() in src_lower:
                matched.append((k, v))
                matched_keys.add(k)

    recent: list[tuple[str, str]] = []
    if recent_limit > 0:
        for k, v in reversed(list(entries.items())):
            if k not in matched_keys:
                recent.append((k, v))
                if len(recent) >= recent_limit:
                    break
        recent.reverse()

    return matched + recent


def _format_glossary(glossary: dict[str, Any], source_chunk: str = "") -> str:
    chars = glossary.get("characters") or {}
    terms = glossary.get("terms") or {}
    if not chars and not terms:
        return ""
    lines: list[str] = []
    selected_chars = _select_relevant_glossary_items(chars, source_chunk, recent_limit=6)
    selected_terms = _select_relevant_glossary_items(terms, source_chunk, recent_limit=4)
    if selected_chars:
        lines.append("Nhân vật & Xưng hô:")
        for k, v in selected_chars:
            lines.append(f"- {k}: {v}")
    if selected_terms:
        lines.append("Thuật ngữ:")
        for k, v in selected_terms:
            lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def _merge_glossary_bucket(
    existing: dict[str, Any],
    incoming: dict[str, Any],
) -> dict[str, str]:
    """Merge new entries without ever evicting or overwriting first-seen canonical keys."""
    merged: dict[str, str] = {}
    seen_lower: set[str] = set()
    for k, v in (existing or {}).items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs:
            merged[ks] = vs
            seen_lower.add(ks.lower())

    for k, v in (incoming or {}).items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs and ks.lower() not in seen_lower:
            merged[ks] = vs
            seen_lower.add(ks.lower())
    return merged


def merge_glossary(base: dict[str, Any], updates: dict[str, dict[str, str]]) -> dict[str, Any]:
    merged_chars = _merge_glossary_bucket(base.get("characters") or {}, updates.get("characters") or {})
    merged_terms = _merge_glossary_bucket(base.get("terms") or {}, updates.get("terms") or {})
    return {"characters": merged_chars, "terms": merged_terms}
