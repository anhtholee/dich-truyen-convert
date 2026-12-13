from __future__ import annotations

import re
from typing import Optional

from app.text_utils import CJK_LANG_RE

_BARE_CHAPTER_HEADER_RE = re.compile(
    r"^(?:chương|hồi|phần|đoạn|quyển|chapter|part)\s*\d+$",
    re.IGNORECASE,
)
_BARE_ZH_CHAPTER_RE = re.compile(
    r"^第\s*([0-9零〇一二三四五六七八九十百千万萬两兩]+)\s*([章回节節卷集幕部篇])$"
)
_ZH_UNIT_LABELS = {
    "章": "Chương",
    "回": "Hồi",
    "节": "Tiết",
    "節": "Tiết",
    "卷": "Quyển",
    "集": "Tập",
    "幕": "Màn",
    "部": "Bộ",
    "篇": "Thiên",
}
_BARE_ZH_FIXED_TITLES = {
    "楔子": "Phần mở đầu",
    "序": "Lời mở đầu",
    "序章": "Lời mở đầu",
    "序言": "Lời mở đầu",
    "前言": "Lời mở đầu",
    "引子": "Lời mở đầu",
    "尾声": "Vĩ thanh",
    "尾聲": "Vĩ thanh",
    "后记": "Hậu ký",
    "後記": "Hậu ký",
    "番外": "Ngoại truyện",
    "完本感言": "Lời cảm ơn hoàn truyện",
}


def zh_numeral_to_int(text: str) -> Optional[int]:
    """Convert standard Chinese or ASCII numerals (e.g. '十二', '一百零五', '12') into an integer."""
    s = (text or "").strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    digits = {
        "零": 0,
        "〇": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "兩": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    units = {"十": 10, "百": 100, "千": 1000}
    if len(s) >= 2 and all(ch in digits for ch in s):
        return int("".join(str(digits[ch]) for ch in s))
    total = 0
    section = 0
    num = 0
    has_num = False
    for ch in s:
        if ch in digits:
            num = digits[ch]
            has_num = True
        elif ch in units:
            unit = units[ch]
            if unit == 10 and not has_num:
                num = 1
            section += num * unit
            num = 0
            has_num = False
        elif ch in ("万", "萬"):
            section += num
            if section == 0 and not has_num:
                section = 1
            total += section * 10000
            section = 0
            num = 0
            has_num = False
        else:
            return None
    return total + section + num


def translate_bare_structural_title(title: str, source_lang: str) -> Optional[str]:
    """Deterministically translate subtitleless Chinese chapter markers (e.g. '第一章' -> 'Chương 1') without an LLM call."""
    clean = (title or "").strip()
    if not clean or source_lang != "zh":
        return None
    if clean in _BARE_ZH_FIXED_TITLES:
        return _BARE_ZH_FIXED_TITLES[clean]
    m = _BARE_ZH_CHAPTER_RE.fullmatch(clean)
    if not m:
        return None
    num = zh_numeral_to_int(m.group(1))
    unit_label = _ZH_UNIT_LABELS.get(m.group(2))
    if num is None or not unit_label:
        return None
    return f"{unit_label} {num}"


def should_translate_chapter_title(title: str, source_lang: str) -> bool:
    """Return True when a chapter heading carries meaningful words that require LLM translation."""
    clean = (title or "").strip()
    if not clean or _BARE_CHAPTER_HEADER_RE.fullmatch(clean):
        return False
    if translate_bare_structural_title(clean, source_lang) is not None:
        return False
    if source_lang == "zh" and not CJK_LANG_RE.search(clean):
        return False
    return True
