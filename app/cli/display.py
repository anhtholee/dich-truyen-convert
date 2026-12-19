from __future__ import annotations

import json
import sys
from typing import Any, Optional

from app.translator import GENRE_LABELS, SOURCE_LANG_LABELS


def configure_stdio() -> None:
    """Ensure UTF-8 output on Windows terminals without crashing on non-standard streams."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as MM:SS or H:MM:SS."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_speed(tokens_per_sec: Optional[float]) -> str:
    """Format translation speed in tok/s."""
    if tokens_per_sec is None or tokens_per_sec <= 0:
        return ""
    return f"{tokens_per_sec:.1f} tok/s"


def format_int(n: int) -> str:
    """Format integer with dot thousands separator (Vietnamese style)."""
    return f"{int(n):,}".replace(",", ".")


def emit_json(data: Any) -> None:
    """Write UTF-8 JSON to stdout."""
    print(json.dumps(data, ensure_ascii=False, indent=2), flush=True)


def _truncate(text: str, max_len: int) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_len:
        return clean
    return clean[: max(0, max_len - 1)] + "…"


class ProgressReporter:
    """Render live translation progress for both interactive TTY and non-TTY output."""

    def __init__(self, *, quiet: bool = False, json_mode: bool = False) -> None:
        self.quiet = quiet
        self.json_mode = json_mode
        self.is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)()) and not quiet and not json_mode
        self._last_width = 0
        self._last_line = ""
        self._active = False

    def update(
        self,
        *,
        done: int,
        total: int,
        elapsed_seconds: float,
        tokens_per_sec: Optional[float],
        message: str,
    ) -> None:
        if self.quiet or self.json_mode:
            return
        safe_total = max(1, int(total))
        pct = min(100.0, (max(0, int(done)) / safe_total) * 100.0)
        parts = [f"{done}/{safe_total}", f"{pct:4.1f}%", format_duration(elapsed_seconds)]
        speed = format_speed(tokens_per_sec)
        if speed:
            parts.append(speed)
        line = f"[{' | '.join(parts)}] {_truncate(message, 72)}"

        if self.is_tty:
            pad = max(0, self._last_width - len(line))
            sys.stdout.write(f"\r{line}{' ' * pad}")
            sys.stdout.flush()
            self._last_width = len(line)
            self._active = True
        else:
            if line != self._last_line:
                print(line, flush=True)
                self._last_line = line

    def finish(self, message: Optional[str] = None) -> None:
        if self.quiet or self.json_mode:
            return
        if self.is_tty and self._active:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._active = False
            self._last_width = 0
        if message:
            print(message, flush=True)

    def info(self, message: str) -> None:
        if self.quiet or self.json_mode:
            return
        if self.is_tty and self._active:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._active = False
            self._last_width = 0
        print(message, flush=True)


def render_presets(presets: list[dict[str, Any]]) -> str:
    lines = ["Các mô hình dịch đã cấu hình:"]
    for p in presets:
        langs = ", ".join(p.get("supported_source_langs") or [])
        fn_note = "có chú giải" if p.get("supports_footnotes") else "không chú giải"
        lines.append(f"  • {p['id']:<20}  {p['model']:<28}  [{langs}] ({fn_note})")
        lines.append(f"    {p['label']}")
        if p.get("hint"):
            lines.append(f"    Ghi chú: {p['hint']}")
    return "\n".join(lines)


def render_inspect(info: dict[str, Any]) -> str:
    lang_code = info.get("source_lang") or "vi_convert"
    lang_label = SOURCE_LANG_LABELS.get(lang_code, lang_code)
    split_labels = {
        "toc": "Mục lục gốc",
        "regex": "Nhận diện tiêu đề chương",
        "chunk": "Chia đoạn theo độ dài",
    }
    split_label = split_labels.get(info.get("split_mode") or "", info.get("split_mode") or "")
    lines = [
        f"Tiêu đề: {info.get('title') or ''}",
    ]
    if info.get("author"):
        lines.append(f"Tác giả: {info['author']}")
    lines.append(f"File: {info.get('filename') or ''} ({(info.get('source_format') or '').upper()})")
    lines.append(
        f"Ngôn ngữ: {lang_label} • Số từ: {format_int(info.get('word_count') or 0)} từ • "
        f"Ước tính: ~{format_int(info.get('approx_token_count') or 0)} token"
    )
    lines.append(f"Tách theo {split_label} • Phát hiện {info.get('total_units') or 0} chương/phần")
    if info.get("resumed"):
        completed = int(info.get("completed_units") or 0)
        total = int(info.get("total_units") or 0)
        missing = info.get("missing_in_between") or []
        next_unit = info.get("next_unit") or 1
        lines.append(f"Job ID: {info.get('job_id')}")
        if missing:
            lines.append(
                f"Tìm thấy phiên dịch cũ: đã dịch {completed}/{total} chương "
                f"(còn thiếu {len(missing)} mục ở giữa). Tiếp tục từ mục {next_unit}."
            )
        else:
            lines.append(
                f"Tìm thấy phiên dịch cũ: đã dịch đủ {completed}/{total} chương. "
                f"Tiếp tục từ mục {next_unit}."
            )
        if info.get("model_preset"):
            polish = info.get("polish_mode") or "none"
            lines.append(f"Cấu hình gần nhất: preset={info['model_preset']}, polish={polish}")
    else:
        lines.append("Chưa có phiên dịch cũ trong CSDL.")
    samples = info.get("sample_titles") or []
    if samples:
        lines.append("Mẫu tiêu đề:")
        for idx, t in enumerate(samples, start=1):
            lines.append(f"  {idx}. {t}")
    return "\n".join(lines)


def render_jobs(jobs: list[dict[str, Any]]) -> str:
    if not jobs:
        return "Chưa có tác vụ dịch nào trong CSDL."
    lines = [
        f"{'JOB ID':<14} {'TRẠNG THÁI':<12} {'TIẾN ĐỘ':<12} {'TỐC ĐỘ':<11} {'MÔ HÌNH':<14} TIÊU ĐỀ"
    ]
    lines.append("-" * 96)
    for j in jobs:
        sel = j.get("selected_units") or []
        if sel:
            prog = f"{j.get('selected_completed_units', 0)}/{len(sel)}*"
        else:
            prog = f"{j.get('completed_units', 0)}/{j.get('total_units', 0)}"
        speed = format_speed(j.get("last_tokens_per_sec")) or "-"
        status = j.get("status") or ""
        if j.get("hidden_in_history"):
            status = f"{status}(ẩn)"
        preset = j.get("model_preset") or j.get("model") or ""
        title = _truncate(j.get("title") or j.get("filename") or "", 44)
        lines.append(f"{j['id']:<14} {status:<12} {prog:<12} {speed:<11} {_truncate(preset, 14):<14} {title}")
    return "\n".join(lines)


def render_settings_lines(
    *,
    model_preset: str,
    model_label: str,
    source_lang: str,
    genre: str,
    polish_mode: str,
    include_footnotes: bool,
    max_words: int,
    custom_notes: str,
) -> list[str]:
    lang_label = SOURCE_LANG_LABELS.get(source_lang, source_lang)
    genre_label = GENRE_LABELS.get(genre, genre)
    polish_label = polish_mode if polish_mode else "Không (Tắt)"
    fn_label = "Bật" if include_footnotes else "Tắt"
    limit_label = "Không giới hạn" if max_words <= 0 else f"{format_int(max_words)} từ/ký tự Hán"
    notes_label = f"{len(custom_notes)} ký tự ({_truncate(custom_notes, 48)})" if custom_notes else "(Trống)"
    return [
        f"  Mô hình (preset) : {model_preset} — {model_label}",
        f"  Ngôn ngữ gốc     : {source_lang} ({lang_label})",
        f"  Thể loại         : {genre} ({genre_label})",
        f"  Pass 2 nhuận sắc : {polish_label}",
        f"  Chú giải (FN)    : {fn_label}",
        f"  Giới hạn văn bản : {limit_label}",
        f"  Ghi chú nhân vật : {notes_label}",
    ]
