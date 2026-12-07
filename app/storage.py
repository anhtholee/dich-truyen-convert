from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from app.config import DB_PATH
from app.models import ParsedDocument, SplitResult

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_RANGE_TOKEN_RE = re.compile(r"^(\d+)(?:\s*[-–—]\s*(\d+))?$")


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


def _parse_int_list_json(raw: Optional[str]) -> list[int]:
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
        if _CJK_RE.search(text):
            n_cjk = len(_CJK_RE.findall(text))
            cjk_chars += n_cjk
            non_cjk_words = len(_CJK_RE.sub(" ", text).split())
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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStorage:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_checksum TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    original_title TEXT NOT NULL DEFAULT '',
                    author TEXT NOT NULL DEFAULT '',
                    original_author TEXT NOT NULL DEFAULT '',
                    title_translated INTEGER NOT NULL DEFAULT 0,
                    source_format TEXT NOT NULL,
                    split_mode TEXT NOT NULL,
                    has_chapters INTEGER NOT NULL,
                    total_units INTEGER NOT NULL,
                    target_units INTEGER NOT NULL,
                    selected_units_json TEXT NOT NULL DEFAULT '',
                    skipped_units_json TEXT NOT NULL DEFAULT '',
                    completed_units INTEGER NOT NULL DEFAULT 0,
                    current_unit INTEGER NOT NULL DEFAULT 0,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    base_url TEXT NOT NULL DEFAULT '',
                    model_preset TEXT NOT NULL DEFAULT 'default',
                    polish_mode TEXT NOT NULL DEFAULT '',
                    source_lang TEXT NOT NULL DEFAULT 'vi_convert',
                    genre TEXT NOT NULL DEFAULT 'auto',
                    include_footnotes INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'queued',
                    status_message TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    glossary_json TEXT NOT NULL DEFAULT '{}',
                    custom_notes TEXT NOT NULL DEFAULT '',
                    hidden_in_history INTEGER NOT NULL DEFAULT 0,
                    word_count INTEGER NOT NULL DEFAULT -1,
                    approx_token_count INTEGER NOT NULL DEFAULT -1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT NOT NULL DEFAULT '',
                    finished_at TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS chapters (
                    job_id TEXT NOT NULL,
                    unit_index INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL DEFAULT '',
                    footnotes_text TEXT NOT NULL DEFAULT '',
                    partial_state_json TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (job_id, unit_index),
                    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
                );
                """
            )
            # Migrate: add new columns to existing databases gracefully
            for table, col, definition in [
                ("jobs", "file_checksum", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "started_at", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "finished_at", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "hidden_in_history", "INTEGER NOT NULL DEFAULT 0"),
                ("jobs", "word_count", "INTEGER NOT NULL DEFAULT -1"),
                ("jobs", "approx_token_count", "INTEGER NOT NULL DEFAULT -1"),
                ("jobs", "source_lang", "TEXT NOT NULL DEFAULT 'vi_convert'"),
                ("jobs", "custom_notes", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "original_title", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "original_author", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "title_translated", "INTEGER NOT NULL DEFAULT 0"),
                ("jobs", "model_preset", "TEXT NOT NULL DEFAULT 'default'"),
                ("jobs", "polish_mode", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "selected_units_json", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "skipped_units_json", "TEXT NOT NULL DEFAULT ''"),
                ("chapters", "partial_state_json", "TEXT NOT NULL DEFAULT ''"),
            ]:
                try:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {definition}")
                except Exception:
                    pass  # column already exists

    def create_job(
        self,
        job_id: str,
        filename: str,
        parsed: ParsedDocument,
        split_result: SplitResult,
        target_units: int,
        provider: str,
        model: str,
        base_url: str,
        genre: str,
        include_footnotes: bool,
        file_checksum: str = "",
        source_lang: str = "vi_convert",
    ) -> None:
        now = _utc_now()
        total_units = len(split_result.chapters)
        clamped_target = max(1, min(target_units, total_units))
        word_count, approx_token_count = count_words_and_tokens(
            s for ch in split_result.chapters for s in (ch.title, ch.content)
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, filename, file_checksum, title, original_title, author, original_author, title_translated, source_format, split_mode, has_chapters,
                    total_units, target_units, completed_units, current_unit,
                    provider, model, base_url, source_lang, genre, include_footnotes,
                    status, status_message, error_message, glossary_json,
                    word_count, approx_token_count,
                    created_at, updated_at, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?, 'queued', 'Đang chuẩn bị...', '', '{}', ?, ?, ?, ?, '', '')
                """,
                (
                    job_id,
                    filename,
                    file_checksum,
                    parsed.title,
                    parsed.title,
                    parsed.author,
                    parsed.author,
                    parsed.source_format,
                    split_result.split_mode,
                    1 if split_result.has_chapters else 0,
                    total_units,
                    clamped_target,
                    provider,
                    model,
                    base_url,
                    source_lang,
                    genre,
                    1 if include_footnotes else 0,
                    word_count,
                    approx_token_count,
                    now,
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO chapters (
                    job_id, unit_index, title, source_text, translated_text, footnotes_text,
                    status, retry_count, error_message, updated_at
                ) VALUES (?, ?, ?, ?, '', '', 'pending', 0, '', ?)
                """,
                [
                    (job_id, ch.index, ch.title, ch.content, now)
                    for ch in split_result.chapters
                ],
            )

    def _hydrate_job_row(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["has_chapters"] = bool(d["has_chapters"])
        d["include_footnotes"] = bool(d["include_footnotes"])
        d["title_translated"] = bool(d.get("title_translated") or 0)
        d["original_title"] = d.get("original_title") or d.get("title") or ""
        d["original_author"] = d.get("original_author") or d.get("author") or ""
        d["custom_notes"] = d.get("custom_notes") or ""
        d["model_preset"] = d.get("model_preset") or "default"
        d["polish_mode"] = d.get("polish_mode") or ""
        selected_units = _parse_int_list_json(d.get("selected_units_json"))
        skipped_units = _parse_int_list_json(d.get("skipped_units_json"))
        d["selected_units"] = selected_units
        d["skipped_units"] = skipped_units
        if selected_units:
            skipped_set = set(skipped_units)
            effective_selected = [u for u in selected_units if u not in skipped_set]
            if effective_selected:
                placeholders = ",".join("?" for _ in effective_selected)
                cnt_row = conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM chapters WHERE job_id = ? AND status = 'completed' AND unit_index IN ({placeholders})",
                    [d["id"], *effective_selected],
                ).fetchone()
                d["selected_completed_units"] = int(cnt_row["cnt"]) if cnt_row else 0
            else:
                d["selected_completed_units"] = 0
        else:
            d["selected_completed_units"] = int(d.get("completed_units") or 0)
        try:
            d["glossary"] = json.loads(d["glossary_json"] or "{}")
        except json.JSONDecodeError:
            d["glossary"] = {}

        wc = d.get("word_count")
        tc = d.get("approx_token_count")
        if wc is None or int(wc) < 0 or tc is None or int(tc) < 0:
            cur = conn.execute(
                "SELECT title, source_text FROM chapters WHERE job_id = ?",
                (d["id"],),
            )
            word_count, approx_token_count = count_words_and_tokens(
                s for title, src in cur for s in (title, src)
            )
            conn.execute(
                "UPDATE jobs SET word_count = ?, approx_token_count = ? WHERE id = ?",
                (word_count, approx_token_count, d["id"]),
            )
            d["word_count"] = word_count
            d["approx_token_count"] = approx_token_count
        else:
            d["word_count"] = int(wc)
            d["approx_token_count"] = int(tc)
        return d

    def find_job_by_checksum(self, checksum: str) -> Optional[dict[str, Any]]:
        """Return the most recent job for the given file checksum, or None."""
        if not checksum:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE file_checksum = ? ORDER BY created_at DESC LIMIT 1",
                (checksum,),
            ).fetchone()
            if not row:
                return None
            return self._hydrate_job_row(conn, row)

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return self._hydrate_job_row(conn, row)

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, filename, title, source_format, split_mode, has_chapters,
                       total_units, target_units, selected_units_json, skipped_units_json, completed_units, current_unit,
                       provider, model, source_lang, genre, include_footnotes, status, status_message,
                       error_message, created_at, updated_at
                FROM jobs
                WHERE COALESCE(hidden_in_history, 0) = 0
                ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["has_chapters"] = bool(d["has_chapters"])
                d["include_footnotes"] = bool(d["include_footnotes"])
                selected_units = _parse_int_list_json(d.pop("selected_units_json", ""))
                skipped_units = _parse_int_list_json(d.pop("skipped_units_json", ""))
                d["selected_units"] = selected_units
                d["skipped_units"] = skipped_units
                if selected_units:
                    skipped_set = set(skipped_units)
                    effective_selected = [u for u in selected_units if u not in skipped_set]
                    if effective_selected:
                        placeholders = ",".join("?" for _ in effective_selected)
                        cnt_row = conn.execute(
                            f"SELECT COUNT(*) AS cnt FROM chapters WHERE job_id = ? AND status = 'completed' AND unit_index IN ({placeholders})",
                            [d["id"], *effective_selected],
                        ).fetchone()
                        d["selected_completed_units"] = int(cnt_row["cnt"]) if cnt_row else 0
                    else:
                        d["selected_completed_units"] = 0
                else:
                    d["selected_completed_units"] = int(d.get("completed_units") or 0)
                out.append(d)
            return out

    def hide_job_from_history(self, job_id: str) -> bool:
        """Hide a job from the recent list while keeping all job and chapter rows in SQLite."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET hidden_in_history = 1 WHERE id = ?",
                (job_id,),
            )
            return cur.rowcount > 0

    def hide_all_jobs_from_history(self) -> int:
        """Hide all jobs from the recent list while keeping all translated data in SQLite."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET hidden_in_history = 1 WHERE COALESCE(hidden_in_history, 0) = 0"
            )
            return cur.rowcount

    def show_job_in_history(self, job_id: str) -> None:
        """Make a job visible again in the recent list when reopened or resumed."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET hidden_in_history = 0 WHERE id = ?",
                (job_id,),
            )

    def get_chapters(self, job_id: str, only_completed: bool = False) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if only_completed:
                rows = conn.execute(
                    "SELECT * FROM chapters WHERE job_id = ? AND status = 'completed' ORDER BY unit_index ASC",
                    (job_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chapters WHERE job_id = ? ORDER BY unit_index ASC",
                    (job_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_chapter_summaries(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT unit_index, title, status, retry_count, error_message,
                       length(translated_text) AS translated_chars
                FROM chapters WHERE job_id = ? ORDER BY unit_index ASC
                """,
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_job_status(
        self,
        job_id: str,
        *,
        title: Optional[str] = None,
        original_title: Optional[str] = None,
        author: Optional[str] = None,
        original_author: Optional[str] = None,
        title_translated: Optional[bool] = None,
        status: Optional[str] = None,
        status_message: Optional[str] = None,
        error_message: Optional[str] = None,
        current_unit: Optional[int] = None,
        completed_units: Optional[int] = None,
        target_units: Optional[int] = None,
        selected_units: Optional[list[int]] = None,
        skipped_units: Optional[list[int]] = None,
        glossary: Optional[dict[str, Any]] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        model_preset: Optional[str] = None,
        polish_mode: Optional[str] = None,
        started_at: Optional[str] = None,
        finished_at: Optional[str] = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [_utc_now()]

        mapping = {
            "title": title,
            "original_title": original_title,
            "author": author,
            "original_author": original_author,
            "status": status,
            "status_message": status_message,
            "error_message": error_message,
            "current_unit": current_unit,
            "completed_units": completed_units,
            "target_units": target_units,
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "model_preset": model_preset,
            "polish_mode": polish_mode,
            "started_at": started_at,
            "finished_at": finished_at,
        }
        if title_translated is not None:
            fields.append("title_translated = ?")
            values.append(1 if title_translated else 0)
        for col, val in mapping.items():
            if val is not None:
                fields.append(f"{col} = ?")
                values.append(val)
        if glossary is not None:
            fields.append("glossary_json = ?")
            values.append(json.dumps(glossary, ensure_ascii=False))
        if selected_units is not None:
            cleaned_sel = sorted({int(u) for u in selected_units if int(u) >= 1})
            fields.append("selected_units_json = ?")
            values.append(json.dumps(cleaned_sel) if cleaned_sel else "")
        if skipped_units is not None:
            cleaned_skip = sorted({int(u) for u in skipped_units if int(u) >= 1})
            fields.append("skipped_units_json = ?")
            values.append(json.dumps(cleaned_skip) if cleaned_skip else "")

        values.append(job_id)
        sql = f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?"
        with self._lock, self._connect() as conn:
            conn.execute(sql, tuple(values))

    def update_chapter(
        self,
        job_id: str,
        unit_index: int,
        *,
        status: Optional[str] = None,
        translated_text: Optional[str] = None,
        footnotes_text: Optional[str] = None,
        partial_state_json: Optional[str] = None,
        retry_count: Optional[int] = None,
        error_message: Optional[str] = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [_utc_now()]
        for col, val in (
            ("status", status),
            ("translated_text", translated_text),
            ("footnotes_text", footnotes_text),
            ("partial_state_json", partial_state_json),
            ("retry_count", retry_count),
            ("error_message", error_message),
        ):
            if val is not None:
                fields.append(f"{col} = ?")
                values.append(val)

        values.extend([job_id, unit_index])
        sql = f"UPDATE chapters SET {', '.join(fields)} WHERE job_id = ? AND unit_index = ?"
        with self._lock, self._connect() as conn:
            conn.execute(sql, tuple(values))

    def recount_completed(self, job_id: str) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chapters WHERE job_id = ? AND status = 'completed'",
                (job_id,),
            ).fetchone()
            cnt = int(row["cnt"]) if row else 0
            conn.execute(
                "UPDATE jobs SET completed_units = ?, updated_at = ? WHERE id = ?",
                (cnt, _utc_now(), job_id),
            )
            return cnt

    def audit_chapters(self, job_id: str) -> dict[str, Any]:
        """Audit all chapters in SQL without loading full text, detecting gaps and broken outputs."""
        with self._lock, self._connect() as conn:
            job_row = conn.execute(
                "SELECT source_lang, skipped_units_json FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            source_lang = (job_row["source_lang"] if job_row else "vi_convert") or "vi_convert"
            skipped_units = _parse_int_list_json(job_row["skipped_units_json"] if job_row else "")
            skipped_set = set(skipped_units)
            rows = conn.execute(
                """
                SELECT unit_index, title, status, error_message,
                       length(trim(source_text, ' ' || char(9) || char(10) || char(13))) AS src_len,
                       length(trim(translated_text, ' ' || char(9) || char(10) || char(13))) AS tr_len,
                       instr(upper(translated_text), '<TRANSLATION>') AS has_tr_tag,
                       instr(upper(translated_text), '<GLOSSARY_JSON>') AS has_gl_tag
                FROM chapters
                WHERE job_id = ?
                ORDER BY unit_index ASC
                """,
                (job_id,),
            ).fetchall()

        valid_completed_indices: set[int] = set()
        broken_completed: list[dict[str, Any]] = []
        failed_chapters: list[dict[str, Any]] = []
        row_info: list[tuple[int, str, str, str, str]] = []

        for r in rows:
            idx = int(r["unit_index"])
            title = r["title"]
            status = r["status"]
            err = (r["error_message"] or "").strip()
            src_len = int(r["src_len"] or 0)
            tr_len = int(r["tr_len"] or 0)
            has_tr_tag = int(r["has_tr_tag"] or 0)
            has_gl_tag = int(r["has_gl_tag"] or 0)

            broken_reason = ""
            if status == "completed":
                if tr_len == 0:
                    broken_reason = "Bản dịch bị rỗng"
                elif has_tr_tag > 0 or has_gl_tag > 0:
                    broken_reason = "Lẫn thẻ kỹ thuật từ AI"
                elif source_lang == "zh":
                    if src_len >= 200 and tr_len < max(100, int(src_len * 0.6)):
                        broken_reason = "Bản dịch quá ngắn / bị cắt cụt"
                elif src_len >= 500 and tr_len < max(120, int(src_len * 0.35)):
                    broken_reason = "Bản dịch quá ngắn / bị cắt cụt"

                if broken_reason:
                    broken_completed.append(
                        {"unit_index": idx, "title": title, "reason": broken_reason}
                    )
                else:
                    valid_completed_indices.add(idx)
            elif status == "failed":
                failed_chapters.append(
                    {"unit_index": idx, "title": title, "error_message": err}
                )

            row_info.append((idx, title, status, err, broken_reason))

        highest_completed = max(valid_completed_indices) if valid_completed_indices else 0
        missing_in_between: list[dict[str, Any]] = []
        for idx, title, status, err, broken_reason in row_info:
            if idx in skipped_set:
                continue
            if idx < highest_completed and idx not in valid_completed_indices:
                reason = broken_reason or (err if status == "failed" and err else "Chưa dịch")
                missing_in_between.append(
                    {
                        "unit_index": idx,
                        "title": title,
                        "status": status,
                        "reason": reason,
                    }
                )

        next_unit = len(rows) + 1
        for idx, _, _, _, _ in row_info:
            if idx not in valid_completed_indices and idx not in skipped_set:
                next_unit = idx
                break

        return {
            "total_units": len(rows),
            "valid_completed_units": len(valid_completed_indices),
            "completed_unit_indices": sorted(valid_completed_indices),
            "highest_completed": highest_completed,
            "next_unit": next_unit,
            "missing_in_between": missing_in_between,
            "broken_completed": broken_completed,
            "failed_chapters": failed_chapters,
        }

    def requeue_problem_chapters(self, job_id: str, include_translating: bool = True) -> dict[str, Any]:
        """Re-queue broken completed chapters and failed/interrupted chapters back to pending (never touching skipped units)."""
        audit = self.audit_chapters(job_id)
        job = self.get_job(job_id) or {}
        skipped_set = {int(u) for u in (job.get("skipped_units") or [])}
        requeued_broken: list[int] = []
        now = _utc_now()
        reset_statuses = ("failed", "translating") if include_translating else ("failed",)

        with self._lock, self._connect() as conn:
            for item in audit["broken_completed"]:
                idx = int(item["unit_index"])
                if idx in skipped_set:
                    continue
                conn.execute(
                    """
                    UPDATE chapters
                    SET status = 'pending', translated_text = '', footnotes_text = '',
                        partial_state_json = '', retry_count = 0, error_message = '', updated_at = ?
                    WHERE job_id = ? AND unit_index = ?
                    """,
                    (now, job_id, idx),
                )
                requeued_broken.append(idx)

            placeholders = ",".join("?" for _ in reset_statuses)
            if skipped_set:
                skip_ph = ",".join("?" for _ in skipped_set)
                conn.execute(
                    f"""
                    UPDATE chapters
                    SET status = 'pending', retry_count = 0, error_message = '', updated_at = ?
                    WHERE job_id = ? AND status IN ({placeholders}) AND unit_index NOT IN ({skip_ph})
                    """,
                    [now, job_id, *reset_statuses, *sorted(skipped_set)],
                )
            else:
                conn.execute(
                    f"""
                    UPDATE chapters
                    SET status = 'pending', retry_count = 0, error_message = '', updated_at = ?
                    WHERE job_id = ? AND status IN ({placeholders})
                    """,
                    [now, job_id, *reset_statuses],
                )

        completed_count = self.recount_completed(job_id)
        updated_audit = self.audit_chapters(job_id)
        updated_audit["requeued_broken_units"] = requeued_broken
        updated_audit["completed_units"] = completed_count
        return updated_audit

    def recover_stale_running_jobs(self) -> int:
        """Reset any jobs left in 'running' state after a previous server stop/crash."""
        now = _utc_now()
        with self._lock, self._connect() as conn:
            stale_rows = conn.execute(
                "SELECT id FROM jobs WHERE status = 'running'"
            ).fetchall()
            if not stale_rows:
                return 0
            stale_ids = [r["id"] for r in stale_rows]
            placeholders = ",".join("?" for _ in stale_ids)
            conn.execute(
                f"""
                UPDATE chapters
                SET status = 'pending', updated_at = ?
                WHERE job_id IN ({placeholders}) AND status = 'translating'
                """,
                [now, *stale_ids],
            )
            conn.execute(
                f"""
                UPDATE jobs
                SET status = 'paused',
                    status_message = 'Phiên dịch trước bị gián đoạn khi máy chủ dừng. Bấm "Tiếp tục dịch" để chạy tiếp.',
                    updated_at = ?
                WHERE id IN ({placeholders})
                """,
                [now, *stale_ids],
            )
            return len(stale_ids)

    def reset_job(self, job_id: str) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE chapters
                SET status = 'pending', translated_text = '', footnotes_text = '',
                    partial_state_json = '', retry_count = 0, error_message = '', updated_at = ?
                WHERE job_id = ?
                """,
                (now, job_id),
            )
            conn.execute(
                """
                UPDATE jobs
                SET title = CASE WHEN original_title != '' THEN original_title ELSE title END,
                    author = CASE WHEN original_author != '' THEN original_author ELSE author END,
                    title_translated = 0,
                    completed_units = 0, current_unit = 0, selected_units_json = '', status = 'queued',
                    status_message = 'Đã đặt lại tiến độ. Sẵn sàng dịch lại từ đầu.',
                    error_message = '', glossary_json = '{}',
                    started_at = '', finished_at = '', updated_at = ?
                WHERE id = ?
                """,
                (now, job_id),
            )
