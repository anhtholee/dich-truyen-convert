from __future__ import annotations

import sqlite3
from typing import Any

from app.text_utils import parse_int_list_json, utc_now


class JobAuditMixin:
    """Chapter integrity audit, problem requeuing, stale-job recovery, and job reset methods."""

    def audit_chapters(self, job_id: str) -> dict[str, Any]:
        """Audit all chapters in SQL without loading full text, detecting gaps and broken outputs."""
        with self._lock, self._connect() as conn:
            job_row = conn.execute(
                "SELECT source_lang, skipped_units_json FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            source_lang = (job_row["source_lang"] if job_row else "vi_convert") or "vi_convert"
            skipped_units = parse_int_list_json(job_row["skipped_units_json"] if job_row else "")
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
        now = utc_now()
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
        now = utc_now()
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
        now = utc_now()
        with self._lock:
            with self._connect() as conn:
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
                        last_tokens_per_sec = 0,
                        started_at = '', finished_at = '', updated_at = ?
                    WHERE id = ?
                    """,
                    (now, job_id),
                )
            vconn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
            try:
                vconn.execute("VACUUM")
            finally:
                vconn.close()
