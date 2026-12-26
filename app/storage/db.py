from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from app.config import DB_PATH
from app.models import ParsedDocument, SplitResult
from app.storage.audit import JobAuditMixin
from app.text_utils import compute_content_checksum, count_words_and_tokens, parse_int_list_json, utc_now


class JobStorage(JobAuditMixin):
    """SQLite persistence layer for translation jobs and chapter checkpoints."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_checksum TEXT NOT NULL DEFAULT '',
                    content_checksum TEXT NOT NULL DEFAULT '',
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
                    last_tokens_per_sec REAL NOT NULL DEFAULT 0,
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
            for table, col, definition in [
                ("jobs", "file_checksum", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "content_checksum", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "started_at", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "finished_at", "TEXT NOT NULL DEFAULT ''"),
                ("jobs", "hidden_in_history", "INTEGER NOT NULL DEFAULT 0"),
                ("jobs", "word_count", "INTEGER NOT NULL DEFAULT -1"),
                ("jobs", "approx_token_count", "INTEGER NOT NULL DEFAULT -1"),
                ("jobs", "last_tokens_per_sec", "REAL NOT NULL DEFAULT 0"),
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
            conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_file_checksum ON jobs(file_checksum);
                CREATE INDEX IF NOT EXISTS idx_jobs_content_checksum ON jobs(content_checksum);
                CREATE INDEX IF NOT EXISTS idx_jobs_history_created ON jobs(hidden_in_history, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_chapters_job_status ON chapters(job_id, status);
                """
            )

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
        content_checksum: str = "",
        source_lang: str = "vi_convert",
    ) -> None:
        now = utc_now()
        total_units = len(split_result.chapters)
        clamped_target = max(1, min(target_units, total_units))
        eff_content_checksum = content_checksum or compute_content_checksum(
            (ch.title, ch.content) for ch in split_result.chapters
        )
        word_count, approx_token_count = count_words_and_tokens(
            s for ch in split_result.chapters for s in (ch.title, ch.content)
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, filename, file_checksum, content_checksum, title, original_title, author, original_author, title_translated, source_format, split_mode, has_chapters,
                    total_units, target_units, completed_units, current_unit,
                    provider, model, base_url, source_lang, genre, include_footnotes,
                    status, status_message, error_message, glossary_json,
                    word_count, approx_token_count,
                    created_at, updated_at, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?, 'queued', 'Đang chuẩn bị...', '', '{}', ?, ?, ?, ?, '', '')
                """,
                (
                    job_id,
                    filename,
                    file_checksum,
                    eff_content_checksum,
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

    def _count_selected_completed(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        selected_units: list[int],
        skipped_units: list[int],
        completed_units: int,
    ) -> int:
        if not selected_units:
            return int(completed_units or 0)
        skipped_set = set(skipped_units)
        effective_selected = [u for u in selected_units if u not in skipped_set]
        if not effective_selected:
            return 0
        placeholders = ",".join("?" for _ in effective_selected)
        cnt_row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM chapters WHERE job_id = ? AND status = 'completed' AND unit_index IN ({placeholders})",
            [job_id, *effective_selected],
        ).fetchone()
        return int(cnt_row["cnt"]) if cnt_row else 0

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
        selected_units = parse_int_list_json(d.get("selected_units_json"))
        skipped_units = parse_int_list_json(d.get("skipped_units_json"))
        d["selected_units"] = selected_units
        d["skipped_units"] = skipped_units
        d["selected_completed_units"] = self._count_selected_completed(
            conn,
            d["id"],
            selected_units,
            skipped_units,
            d.get("completed_units") or 0,
        )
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
        raw_tps = d.get("last_tokens_per_sec")
        try:
            tps_val = float(raw_tps) if raw_tps is not None else 0.0
        except (TypeError, ValueError):
            tps_val = 0.0
        d["last_tokens_per_sec"] = round(tps_val, 1) if tps_val > 0 else None
        return d

    def find_job_by_checksum(self, checksum: str) -> Optional[dict[str, Any]]:
        """Return the best matching job for the given raw file checksum, preferring completed progress."""
        if not checksum:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE file_checksum = ? ORDER BY completed_units DESC, updated_at DESC LIMIT 1",
                (checksum,),
            ).fetchone()
            if not row:
                return None
            return self._hydrate_job_row(conn, row)

    def find_job_by_content(
        self,
        content_checksum: str,
        *,
        original_title: str = "",
        total_units: int = 0,
        word_count: int = 0,
    ) -> Optional[dict[str, Any]]:
        """Fallback resume lookup by normalized parsed-content checksum or legacy book signature."""
        with self._lock, self._connect() as conn:
            if content_checksum:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE content_checksum = ? ORDER BY completed_units DESC, updated_at DESC LIMIT 1",
                    (content_checksum,),
                ).fetchone()
                if row:
                    return self._hydrate_job_row(conn, row)

            clean_title = (original_title or "").strip()
            if clean_title and total_units > 0 and word_count > 0:
                row = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE COALESCE(content_checksum, '') = ''
                      AND (original_title = ? OR title = ?)
                      AND total_units = ?
                      AND word_count = ?
                    ORDER BY completed_units DESC, updated_at DESC
                    LIMIT 1
                    """,
                    (clean_title, clean_title, total_units, word_count),
                ).fetchone()
                if row:
                    return self._hydrate_job_row(conn, row)
        return None

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return self._hydrate_job_row(conn, row)

    def list_jobs(self, limit: int = 20, *, include_hidden: bool = False) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if include_hidden:
                rows = conn.execute(
                    """
                    SELECT id, filename, title, source_format, split_mode, has_chapters,
                           total_units, target_units, selected_units_json, skipped_units_json, completed_units, current_unit,
                           provider, model, model_preset, polish_mode, source_lang, genre, include_footnotes,
                           status, status_message, error_message, last_tokens_per_sec,
                           COALESCE(hidden_in_history, 0) AS hidden_in_history,
                           created_at, updated_at
                    FROM jobs
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, filename, title, source_format, split_mode, has_chapters,
                           total_units, target_units, selected_units_json, skipped_units_json, completed_units, current_unit,
                           provider, model, model_preset, polish_mode, source_lang, genre, include_footnotes,
                           status, status_message, error_message, last_tokens_per_sec,
                           COALESCE(hidden_in_history, 0) AS hidden_in_history,
                           created_at, updated_at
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
                d["hidden_in_history"] = bool(d.get("hidden_in_history", 0))
                raw_tps = d.get("last_tokens_per_sec")
                try:
                    tps_val = float(raw_tps) if raw_tps is not None else 0.0
                except (TypeError, ValueError):
                    tps_val = 0.0
                d["last_tokens_per_sec"] = round(tps_val, 1) if tps_val > 0 else None
                selected_units = parse_int_list_json(d.pop("selected_units_json", ""))
                skipped_units = parse_int_list_json(d.pop("skipped_units_json", ""))
                d["selected_units"] = selected_units
                d["skipped_units"] = skipped_units
                d["selected_completed_units"] = self._count_selected_completed(
                    conn,
                    d["id"],
                    selected_units,
                    skipped_units,
                    d.get("completed_units") or 0,
                )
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

    def delete_job_permanently(self, job_id: str) -> bool:
        """Permanently delete a job, its chapters (via CASCADE), and reclaim SQLite space."""
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
                deleted = cur.rowcount > 0
            if deleted:
                vconn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
                try:
                    vconn.execute("VACUUM")
                finally:
                    vconn.close()
            return deleted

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

    def update_job_settings(
        self,
        job_id: str,
        *,
        source_lang: str,
        genre: str,
        include_footnotes: bool,
        custom_notes: str,
        model_preset: str,
        polish_mode: str,
    ) -> None:
        """Persist pre-start translation preferences and un-hide job in history."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET source_lang = ?, genre = ?, include_footnotes = ?, custom_notes = ?, model_preset = ?, polish_mode = ?, hidden_in_history = 0 WHERE id = ?",
                (
                    source_lang,
                    genre,
                    1 if include_footnotes else 0,
                    custom_notes,
                    model_preset,
                    polish_mode,
                    job_id,
                ),
            )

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
        file_checksum: Optional[str] = None,
        content_checksum: Optional[str] = None,
        last_tokens_per_sec: Optional[float] = None,
        started_at: Optional[str] = None,
        finished_at: Optional[str] = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [utc_now()]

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
            "file_checksum": file_checksum,
            "content_checksum": content_checksum,
            "last_tokens_per_sec": last_tokens_per_sec,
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
        title: Optional[str] = None,
        status: Optional[str] = None,
        translated_text: Optional[str] = None,
        footnotes_text: Optional[str] = None,
        partial_state_json: Optional[str] = None,
        retry_count: Optional[int] = None,
        error_message: Optional[str] = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [utc_now()]
        for col, val in (
            ("title", title),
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
                (cnt, utc_now(), job_id),
            )
            return cnt
