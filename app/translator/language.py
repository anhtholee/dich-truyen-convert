from __future__ import annotations

import math
import re
from typing import Iterable

from app.text_utils import CJK_LANG_RE

_VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ"
    r"àáạảãầấậẩẫằắặẳẵ"
    r"èéẹẻẽềếệểễ"
    r"ìíịỉĩ"
    r"òóọỏõồốộổỗờớợởỡ"
    r"ùúụủũừứựửữ"
    r"ỳýỵỷỹ"
    r"ÀÁẠẢÃẦẤẬẨẪẰẮẶẲẴ"
    r"ÈÉẸẺẼỀẾỆỂỄ"
    r"ÌÍỊỈĨ"
    r"ÒÓỌỎÕỒỐỘỔỖỜỚỢỞỠ"
    r"ÙÚỤỦŨỪỨỰỬỮ"
    r"ỲÝỴỶỸ]"
)
_LATIN_ASCII_RE = re.compile(r"[A-Za-z]")


def detect_source_language(texts: Iterable[str]) -> str:
    """Detect whether source novel text is raw Chinese ('zh'), English ('en'), or Vietnamese convert ('vi_convert')."""
    sampled_chars = 0
    cjk_count = 0
    vi_count = 0
    latin_count = 0

    for text in texts:
        if not text:
            continue
        remaining = 25000 - sampled_chars
        if remaining <= 0:
            break
        snippet = text[:remaining]
        non_ws = len(re.sub(r"\s+", "", snippet))
        if non_ws == 0:
            continue
        sampled_chars += non_ws
        cjk_count += len(CJK_LANG_RE.findall(snippet))
        vi_count += len(_VI_DIACRITIC_RE.findall(snippet))
        latin_count += len(_LATIN_ASCII_RE.findall(snippet))

    total_letters = cjk_count + vi_count + latin_count
    if total_letters == 0:
        return "vi_convert"
    cjk_ratio = cjk_count / total_letters
    if (cjk_count >= 2 and cjk_ratio >= 0.30) or (cjk_count >= 20 and cjk_ratio >= 0.15):
        return "zh"
    if vi_count >= 1 and (vi_count / max(1, latin_count + vi_count)) >= 0.04:
        return "vi_convert"
    if latin_count >= 3:
        return "en"
    if cjk_count > 0:
        return "zh"
    return "vi_convert"


def _normalize_blank_lines(text: str) -> str:
    """Normalize line endings and collapse 3+ consecutive newlines so local models do not stop early."""
    normalized = re.sub(r"\r\n?", "\n", text or "")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    cjk = len(CJK_LANG_RE.findall(text))
    non_cjk = max(0, len(text) - cjk)
    return max(1, int(math.ceil(cjk * 1.1 + non_cjk / 3.2)))
