from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Iterable, Optional

CJK_LANG_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_RANGE_TOKEN_RE = re.compile(r"^(\d+)(?:\s*[-–—]\s*(\d+))?$")


def utc_now() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def parse_chapter_selection(spec: str, total_units: int) -> list[int]:
    """Parse expressions like '1-3', '1-3, 5, 6, 7', or '5' into a sorted unique list of 1-based indices."""
    clean = (spec or "").strip()
    if not clean:
        raise ValueError("Vui lòng nhập số chương/mục cần dịch (VD: 1-3, 5, 6, 7 hoặc 4).")
    if total_units < 1:
        raise ValueError("Truyện không có chương/mục hợp lệ để chọn.")

    tokens = [tok.strip() for tok in re.split(r"[,;，；]+", clean) if tok.strip()]
    if not tokens:
        raise ValueError("Vui lòng nhập số chương/mục cần dịch (VD: 1-3, 5, 6, 7 hoặc 4).")

    selected: set[int] = set()
    for tok in tokens:
        m = _RANGE_TOKEN_RE.fullmatch(tok)
        if not m:
            raise ValueError(
                f"Định dạng khoảng chọn không hợp lệ: '{tok}'. Chỉ hỗ trợ số đơn hoặc khoảng (VD: 1-3, 5, 6, 7)."
            )
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) is not None else start
        if start < 1 or end < 1:
            raise ValueError(f"Số chương/mục phải từ 1 trở lên (không hợp lệ: '{tok}').")
        if start > end:
            raise ValueError(
                f"Khoảng không hợp lệ '{tok}': số bắt đầu ({start}) phải nhỏ hơn hoặc bằng số kết thúc ({end})."
            )
        if end > total_units:
            raise ValueError(
                f"Mục {end} vượt quá tổng số mục của truyện ({total_units})."
            )
        selected.update(range(start, end + 1))

    return sorted(selected)


def parse_int_list_json(raw: Optional[str]) -> list[int]:
    """Parse a JSON integer array into sorted unique positive unit indices."""
    clean = (raw or "").strip()
    if not clean:
        return []
    try:
        parsed = json.loads(clean)
        if isinstance(parsed, list):
            return sorted({int(x) for x in parsed if int(x) >= 1})
    except Exception:
        pass
    return []


def format_unit_ranges(units: Iterable[int]) -> str:
    """Format sorted/unsorted 1-based chapter indices compactly, e.g. [1,2,3,5,6,7] -> '1-3, 5-7'."""
    ordered = sorted({int(u) for u in units if int(u) >= 1})
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for num in ordered[1:]:
        if num == prev + 1:
            prev = num
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = num
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ", ".join(ranges)


def count_words_and_tokens(texts: Iterable[str]) -> tuple[int, int]:
    """Count words and approximate LLM tokens in a single streaming pass with minimal memory."""
    total_chars = 0
    total_words = 0
    cjk_chars = 0

    for text in texts:
        if not text:
            continue
        total_chars += len(text)
        if CJK_LANG_RE.search(text):
            n_cjk = len(CJK_LANG_RE.findall(text))
            cjk_chars += n_cjk
            non_cjk_words = len(CJK_LANG_RE.sub(" ", text).split())
            total_words += n_cjk + non_cjk_words
        else:
            total_words += len(text.split())

    if total_chars == 0 or total_words == 0:
        return 0, 0

    non_cjk_chars = max(0, total_chars - cjk_chars)
    non_cjk_words = max(0, total_words - cjk_chars)
    if non_cjk_words > 0:
        non_cjk_tokens = (non_cjk_chars / 3.5 + non_cjk_words * 1.4) / 2.0
    else:
        non_cjk_tokens = non_cjk_chars / 3.5 if non_cjk_chars > 0 else 0.0

    approx_tokens = max(1, round(cjk_chars + non_cjk_tokens))
    return total_words, approx_tokens


def compute_content_checksum(chapters: Iterable[tuple[str, str]]) -> str:
    """Compute a format-independent SHA-256 fingerprint from normalized chapter titles & text."""
    hasher = hashlib.sha256()
    for title, content in chapters:
        norm_title = re.sub(r"\s+", " ", title or "").strip()
        norm_content = re.sub(r"\s+", " ", content or "").strip()
        hasher.update(norm_title.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(norm_content.encode("utf-8"))
        hasher.update(b"\x1e")
    return hasher.hexdigest()
