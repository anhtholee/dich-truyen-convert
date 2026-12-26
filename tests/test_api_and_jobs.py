from __future__ import annotations

import io
import json
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from tests.helpers import FakeOllamaClient, FakeOllamaStreamResponse, temp_job_env, wait_for_job_done

from app.main import app
from app.models import ParsedDocument, RawChapter, SplitResult
from app.splitter import split_long_chapter_for_llm
from app.storage import format_unit_ranges, parse_chapter_selection
from app.translator import (
    GEMINI_TIMEOUT_MS,
    TranslationChunkResult,
    _is_non_retryable_error,
)


class ApiAndJobLifecycleTests(unittest.TestCase):
    def test_fastapi_endpoints(self):
        client = TestClient(app)
        r_home = client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("Dịch Truyện convert", r_home.text)
        self.assertNotIn('id="providerSelect"', r_home.text)
        self.assertNotIn('id="modelInput"', r_home.text)
        self.assertNotIn('id="apiKeyInput"', r_home.text)

        r_def = client.get("/api/defaults")
        self.assertEqual(r_def.status_code, 200)
        self.assertIn("genres", r_def.json())

        novel_txt = (
            "Chương 1: Thiên địa sơ khai\n\n"
            + ("Hắn tại trên núi tu luyện thập phần chăm chỉ liễu. " * 8)
            + "\n\nChương 2: Hạ sơn lịch luyện\n\n"
            + ("Một cái tuấn mỹ đích thiếu niên bước vào thành trì. " * 8)
        ).encode("utf-8")

        r_ins = client.post(
            "/api/inspect",
            files={"file": ("truyen_mau.txt", io.BytesIO(novel_txt), "text/plain")},
        )
        self.assertEqual(r_ins.status_code, 200)
        info = r_ins.json()
        self.assertEqual(info["split_mode"], "regex")
        self.assertEqual(info["total_units"], 2)
        job_id = info["job_id"]

        def _fake_translate(**kwargs):
            title = kwargs["title"]
            return TranslationChunkResult(
                translated_title=title,
                translated_text=f"Bản dịch mượt của {title}.",
                footnotes_text="- Ghi chú mẫu.",
                glossary_updates={"characters": {"Hắn": "Ta - Ngươi"}, "terms": {}},
                retries_used=0,
            )

        with (
            patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-2.5-flash", "")),
            patch("app.main.get_env_api_key", return_value="fake-key-for-test"),
            patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))),
            patch("app.worker.translate_chunk_with_retry", side_effect=_fake_translate),
        ):
            r_start = client.post(
                f"/api/jobs/{job_id}/start",
                json={
                    "model_preset": "default",
                    "genre": "tien_hiep",
                    "include_footnotes": True,
                    "target_units": 1,
                },
            )
            self.assertEqual(r_start.status_code, 200)

            st = wait_for_job_done(client, job_id, max_polls=30, interval=0.1)
            self.assertEqual(st["job"]["status"], "completed")
            self.assertEqual(st["job"]["completed_units"], 1)

        for fmt in ("pdf", "epub", "html", "docx", "prc", "txt"):
            exp = client.get(f"/api/jobs/{job_id}/export/{fmt}")
            self.assertEqual(exp.status_code, 200, f"Export {fmt} failed: {exp.text}")
            self.assertGreater(len(exp.content), 100)

    def test_402_non_retryable_and_failed_job_resume_clears_error(self):
        class Fake402Error(Exception):
            code = 402

        self.assertTrue(
            _is_non_retryable_error(
                Fake402Error("402 RESOURCE_EXHAUSTED. Your prepayment credits are depleted.")
            )
        )
        self.assertFalse(
            _is_non_retryable_error(
                RuntimeError("429 Too Many Requests: Rate limit exceeded")
            )
        )

        client = TestClient(app)
        novel_txt = (
            "Chương 1: Khởi đầu\n\n"
            + ("Hắn bước vào sơn cốc cổ xưa đầy sương mù. " * 6)
            + "\n\nChương 2: Tiến bước\n\n"
            + ("Ánh kiếm lóe lên giữa màn đêm tĩnh mịch. " * 6)
        ).encode("utf-8")

        with temp_job_env("test_jobs.db") as (_, _):
            r_ins = client.post(
                "/api/inspect",
                files={"file": ("retry_sample.txt", io.BytesIO(novel_txt), "text/plain")},
            )
            self.assertEqual(r_ins.status_code, 200)
            job_id = r_ins.json()["job_id"]

            # First run fails with 402 error
            with (
                patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-2.5-flash", "")),
                patch("app.main.get_env_api_key", return_value="fake-key"),
                patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))),
                patch(
                    "app.worker.translate_chunk_with_retry",
                    side_effect=RuntimeError("Lỗi gọi API (ClientError): 402 RESOURCE_EXHAUSTED"),
                ),
            ):
                r_fail_start = client.post(
                    f"/api/jobs/{job_id}/start",
                    json={"model_preset": "default", "target_units": 2},
                )
                self.assertEqual(r_fail_start.status_code, 200)
                st = wait_for_job_done(client, job_id, max_polls=30, interval=0.05)
                self.assertEqual(st["job"]["status"], "failed")
                self.assertIn("402 RESOURCE_EXHAUSTED", st["job"]["error_message"])
                r_compact = client.get(f"/api/jobs/{job_id}?compact=1")
                self.assertEqual(r_compact.status_code, 200)
                self.assertIn("compact", r_compact.json())
                self.assertFalse(r_compact.json()["compact"])

            # Reloading the same file resumes the existing job by checksum
            r_reins = client.post(
                "/api/inspect",
                files={"file": ("retry_sample.txt", io.BytesIO(novel_txt), "text/plain")},
            )
            self.assertEqual(r_reins.status_code, 200)
            self.assertTrue(r_reins.json()["resumed"])
            self.assertEqual(r_reins.json()["job_id"], job_id)

            # Restarting clears error_message and completes remaining chapters
            def _ok_translate(**kwargs):
                return TranslationChunkResult(
                    translated_title=kwargs["title"],
                    translated_text=f"Bản dịch của {kwargs['title']}.",
                    footnotes_text="",
                    glossary_updates={"characters": {}, "terms": {}},
                    retries_used=0,
                )

            with (
                patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-2.5-flash", "")),
                patch("app.main.get_env_api_key", return_value="fake-key"),
                patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))),
                patch("app.worker.translate_chunk_with_retry", side_effect=_ok_translate),
            ):
                r_ok_start = client.post(
                    f"/api/jobs/{job_id}/start",
                    json={"model_preset": "default", "target_units": 2},
                )
                self.assertEqual(r_ok_start.status_code, 200)
                st2 = wait_for_job_done(client, job_id, max_polls=30, interval=0.05)
                self.assertEqual(st2["job"]["status"], "completed")
                self.assertEqual(st2["job"]["error_message"], "")
                self.assertEqual(st2["job"]["completed_units"], 2)

    def test_recover_stale_running_jobs_and_gemini_timeout(self):
        self.assertGreaterEqual(GEMINI_TIMEOUT_MS, 30_000)

        with temp_job_env("stale_test.db", with_worker=False, patch_main=False) as (temp_storage, _):
            parsed = ParsedDocument(
                title="Test Stale",
                author="",
                source_format="txt",
                full_text="Chương 1\nNội dung mẫu.",
            )
            split_res = SplitResult(
                split_mode="regex",
                has_chapters=True,
                chapters=[RawChapter(index=1, title="Chương 1", content="Nội dung mẫu.")],
            )
            temp_storage.create_job(
                job_id="stale1",
                filename="stale.txt",
                parsed=parsed,
                split_result=split_res,
                target_units=1,
                provider="gemini",
                model="gemini-2.5-flash",
                base_url="",
                genre="auto",
                include_footnotes=False,
                file_checksum="abc123",
            )
            temp_storage.update_chapter("stale1", 1, status="translating")
            temp_storage.update_job_status("stale1", status="running", status_message="Đang dịch...")

            recovered = temp_storage.recover_stale_running_jobs()
            self.assertEqual(recovered, 1)

            job = temp_storage.get_job("stale1")
            chapters = temp_storage.get_chapters("stale1")
            self.assertEqual(job["status"], "paused")
            self.assertEqual(chapters[0]["status"], "pending")

    def test_pause_mid_chapter_saves_subchunk_and_resumes(self):
        with temp_job_env("partial_test.db", patch_main=False) as (temp_storage, temp_worker):
            long_ch = "Hắn tại trên núi tu luyện thập phần chăm chỉ. " * 260  # >10,000 chars -> 2 sub-chunks
            sub_count = len(split_long_chapter_for_llm(long_ch))
            self.assertGreaterEqual(sub_count, 2)

            parsed = ParsedDocument(
                title="Test Partial",
                author="",
                source_format="txt",
                full_text=f"Chương 1: Trường Thiên\n\n{long_ch}",
            )
            split_res = SplitResult(
                split_mode="regex",
                has_chapters=True,
                chapters=[RawChapter(index=1, title="Chương 1: Trường Thiên", content=long_ch)],
            )
            temp_storage.create_job(
                job_id="part1",
                filename="part.txt",
                parsed=parsed,
                split_result=split_res,
                target_units=1,
                provider="gemini",
                model="gemini-2.5-flash",
                base_url="",
                genre="auto",
                include_footnotes=False,
                file_checksum="partchk",
            )

            calls = []
            chunk1_done = threading.Event()

            def _translate_and_pause(**kwargs):
                calls.append(kwargs["source_chunk"])
                if len(calls) == 1:
                    chunk1_done.set()
                    # Wait briefly until pause is triggered before returning chunk 1
                    for _ in range(40):
                        if temp_worker._stop_events["part1"].is_set():
                            break
                        time.sleep(0.02)
                return TranslationChunkResult(
                    translated_title="Chương 1: Trường Thiên",
                    translated_text=f"Bản dịch phần {len(calls)}. " + ("Nội dung đã dịch mượt mà. " * 150),
                    footnotes_text="",
                    glossary_updates={"characters": {}, "terms": {}},
                    retries_used=0,
                )

            with (
                patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))),
                patch("app.worker.translate_chunk_with_retry", side_effect=_translate_and_pause),
            ):
                temp_worker.start_job("part1", "fake-key")
                self.assertTrue(chunk1_done.wait(timeout=3.0))
                self.assertTrue(temp_worker.pause_job("part1"))
                for t in list(temp_worker._threads.values()):
                    t.join(timeout=3.0)

                job_paused = temp_storage.get_job("part1")
                ch_paused = temp_storage.get_chapters("part1")[0]
                self.assertEqual(job_paused["status"], "paused")
                self.assertEqual(ch_paused["status"], "pending")
                pstate = json.loads(ch_paused["partial_state_json"])
                self.assertEqual(pstate["done_sub_chunks"], 1)
                self.assertEqual(len(calls), 1)

                # Resume: must skip sub-chunk 1 and only translate remaining sub-chunks
                temp_worker.start_job("part1", "fake-key")
                for t in list(temp_worker._threads.values()):
                    t.join(timeout=3.0)

                job_done = temp_storage.get_job("part1")
                ch_done = temp_storage.get_chapters("part1")[0]
                self.assertEqual(job_done["status"], "completed")
                self.assertEqual(ch_done["status"], "completed")
                self.assertEqual(ch_done["partial_state_json"], "")
                self.assertEqual(len(calls), sub_count)
                self.assertIn("Bản dịch phần 1.", ch_done["translated_text"])
                self.assertIn("Bản dịch phần 2.", ch_done["translated_text"])

    def test_audit_and_auto_retranslate_in_between_gaps(self):
        client = TestClient(app)
        chapters_txt = "\n\n".join(
            f"Chương {i}: Thử thách thứ {i}\n\n" + (f"Nội dung gốc chương {i} rất dài và chi tiết. " * 20)
            for i in range(1, 6)
        ).encode("utf-8")

        with temp_job_env("gap_test.db") as (temp_storage, _):
            r_ins = client.post(
                "/api/inspect",
                files={"file": ("gap_novel.txt", io.BytesIO(chapters_txt), "text/plain")},
            )
            self.assertEqual(r_ins.status_code, 200)
            job_id = r_ins.json()["job_id"]
            self.assertEqual(r_ins.json()["total_units"], 5)

            valid_body = "Bản dịch hoàn chỉnh và đầy đủ ý nghĩa của chương này. " * 20
            # Mark 1, 3, 5 validly completed; 2 failed; 4 broken/truncated completed
            for idx in (1, 3, 5):
                temp_storage.update_chapter(job_id, idx, status="completed", translated_text=valid_body)
            temp_storage.update_chapter(job_id, 2, status="failed", error_message="Timeout")
            temp_storage.update_chapter(job_id, 4, status="completed", translated_text="Ngắn")
            temp_storage.update_job_status(job_id, status="paused", completed_units=4)

            # Re-upload the same file -> must detect gap 2 and broken chapter 4
            r_reins = client.post(
                "/api/inspect",
                files={"file": ("gap_novel.txt", io.BytesIO(chapters_txt), "text/plain")},
            )
            self.assertEqual(r_reins.status_code, 200)
            reinfo = r_reins.json()
            self.assertTrue(reinfo["resumed"])
            self.assertEqual(reinfo["completed_units"], 3)
            self.assertEqual(reinfo["next_unit"], 2)
            self.assertEqual(reinfo["requeued_broken_units"], [4])
            self.assertEqual([g["unit_index"] for g in reinfo["missing_in_between"]], [2, 4])

            translated_calls = []

            def _fill_gap_translate(**kwargs):
                translated_calls.append(kwargs["title"])
                return TranslationChunkResult(
                    translated_title=kwargs["title"],
                    translated_text="Bản dịch bù đầy đủ cho " + kwargs["title"] + ". " + ("Câu văn mượt mà. " * 40),
                    footnotes_text="",
                    glossary_updates={"characters": {}, "terms": {}},
                    retries_used=0,
                )

            with (
                patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-2.5-flash", "")),
                patch("app.main.get_env_api_key", return_value="fake-key"),
                patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))),
                patch("app.worker.translate_chunk_with_retry", side_effect=_fill_gap_translate),
            ):
                r_start = client.post(
                    f"/api/jobs/{job_id}/start",
                    json={"model_preset": "default", "target_units": 5},
                )
                self.assertEqual(r_start.status_code, 200)
                st = wait_for_job_done(client, job_id, max_polls=40, interval=0.05)

            self.assertEqual(len(translated_calls), 2)
            self.assertEqual(translated_calls, ["Chương 2: Thử thách thứ 2", "Chương 4: Thử thách thứ 4"])
            self.assertEqual(st["job"]["status"], "completed")
            self.assertEqual(st["job"]["completed_units"], 5)
            self.assertEqual(st["audit"]["missing_in_between"], [])

    def test_backend_only_ai_config_start_payload(self):
        client = TestClient(app)
        novel_txt = (
            "Chương 1: Khởi hành\n\n"
            + ("Hắn cầm kiếm rời khỏi sơn trang dưới ánh bình minh. " * 15)
        ).encode("utf-8")

        with temp_job_env("backend_cfg.db") as (_, _):
            captured = {}

            def _fake_translate(**kwargs):
                captured["provider"] = kwargs["provider"]
                captured["model"] = kwargs["model"]
                captured["base_url"] = kwargs["base_url"]
                captured["api_key"] = kwargs["api_key"]
                return TranslationChunkResult(
                    translated_title=kwargs["title"],
                    translated_text="Bản dịch hoàn chỉnh từ cấu hình backend. " * 25,
                    footnotes_text="",
                    glossary_updates={"characters": {}, "terms": {}},
                    retries_used=0,
                )

            with (
                patch("app.main.get_env_ai_config", return_value=("openai_compatible", "custom-model", "http://localhost:11434/v1")),
                patch("app.main.get_env_api_key", return_value="backend-secret-key"),
                patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))),
                patch("app.worker.translate_chunk_with_retry", side_effect=_fake_translate),
            ):
                r_ins = client.post(
                    "/api/inspect",
                    files={"file": ("cfg_novel.txt", io.BytesIO(novel_txt), "text/plain")},
                )
                self.assertEqual(r_ins.status_code, 200)
                job_id = r_ins.json()["job_id"]

                # UI now only sends genre, include_footnotes, and target_units
                r_start = client.post(
                    f"/api/jobs/{job_id}/start",
                    json={"genre": "kiem_hiep", "include_footnotes": False, "target_units": 1},
                )
                self.assertEqual(r_start.status_code, 200)
                st = wait_for_job_done(client, job_id, max_polls=30, interval=0.05)

                self.assertEqual(st["job"]["status"], "completed")
                self.assertEqual(captured["provider"], "openai_compatible")
                self.assertEqual(captured["model"], "custom-model")
                self.assertEqual(captured["base_url"], "http://localhost:11434/v1")
                self.assertEqual(captured["api_key"], "backend-secret-key")

    def test_clear_recent_history_preserves_db_and_resumes(self):
        client = TestClient(app)
        novel_1 = (
            "Chương 1: Khởi đầu\n\n"
            + ("Ánh trăng chiếu xuống mặt hồ tĩnh lặng giữa rừng sâu. " * 15)
        ).encode("utf-8")
        novel_2 = (
            "Chương 1: Ngoại truyện\n\n"
            + ("Gió nhẹ thổi qua triền đồi xanh rì bóng trúc. " * 15)
        ).encode("utf-8")

        with temp_job_env("history_clear.db", with_worker=False) as (temp_storage, _):
            r1 = client.post(
                "/api/inspect",
                files={"file": ("novel_1.txt", io.BytesIO(novel_1), "text/plain")},
            )
            r2 = client.post(
                "/api/inspect",
                files={"file": ("novel_2.txt", io.BytesIO(novel_2), "text/plain")},
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 200)
            job1 = r1.json()["job_id"]
            job2 = r2.json()["job_id"]

            # Simulate realistic translated chapter saved in DB for job1
            sample_translation = "Bản dịch chương 1 đã lưu bền vững trong cơ sở dữ liệu. " * 15
            temp_storage.update_chapter(
                job1,
                1,
                status="completed",
                translated_text=sample_translation,
            )
            temp_storage.recount_completed(job1)
            temp_storage.update_job_status(job1, status="paused")

            listed = client.get("/api/jobs").json()["jobs"]
            self.assertEqual({j["id"] for j in listed}, {job1, job2})

            # Hide individual job1 from recent list -> job1 disappears from /api/jobs
            hide_res = client.post(f"/api/jobs/{job1}/hide")
            self.assertEqual(hide_res.status_code, 200)
            listed_after_one = client.get("/api/jobs").json()["jobs"]
            self.assertEqual([j["id"] for j in listed_after_one], [job2])

            # DB & export for job1 remain intact
            chapters_j1 = temp_storage.get_chapters(job1, only_completed=True)
            self.assertEqual(len(chapters_j1), 1)
            self.assertIn("Bản dịch chương 1", chapters_j1[0]["translated_text"])
            export_res = client.get(f"/api/jobs/{job1}/export/txt")
            self.assertEqual(export_res.status_code, 200)
            self.assertIn("Bản dịch chương 1", export_res.text)

            # Clear all recent entries -> /api/jobs empty, DB still preserves both jobs
            clear_res = client.post("/api/jobs/clear-history")
            self.assertEqual(clear_res.status_code, 200)
            self.assertEqual(clear_res.json()["cleared"], 1)
            self.assertEqual(client.get("/api/jobs").json()["jobs"], [])
            self.assertIsNotNone(temp_storage.get_job(job1))
            self.assertIsNotNone(temp_storage.get_job(job2))

            # Re-uploading novel_1 resumes the preserved DB job and restores it to recent history
            r1_again = client.post(
                "/api/inspect",
                files={"file": ("novel_1.txt", io.BytesIO(novel_1), "text/plain")},
            )
            self.assertEqual(r1_again.status_code, 200)
            self.assertTrue(r1_again.json()["resumed"])
            self.assertEqual(r1_again.json()["job_id"], job1)
            self.assertEqual(r1_again.json()["completed_units"], 1)
            listed_restored = client.get("/api/jobs").json()["jobs"]
            self.assertEqual([j["id"] for j in listed_restored], [job1])

            # Re-uploading CRLF-repacked copy (different raw SHA-256, same book content) ALSO resumes preserved job1!
            novel_1_crlf = novel_1.decode("utf-8").replace("\n", "\r\n").encode("utf-8")
            r1_content_resume = client.post(
                "/api/inspect",
                files={"file": ("novel_1_repacked.txt", io.BytesIO(novel_1_crlf), "text/plain")},
            )
            self.assertEqual(r1_content_resume.status_code, 200)
            self.assertTrue(r1_content_resume.json()["resumed"])
            self.assertEqual(r1_content_resume.json()["job_id"], job1)
            self.assertEqual(r1_content_resume.json()["completed_units"], 1)

            # UI separates history navigation (no delete from DB) from 'Xóa tiến độ' on loaded file summary
            html_text = client.get("/").text
            js_text = client.get("/static/app.js").text
            self.assertIn("sessionStorage.setItem(TEXT_STATE_STORAGE_KEY", js_text)
            self.assertIn("clearProgressBtn", html_text)
            self.assertIn("Xóa tiến độ", html_text)
            self.assertNotIn("Xóa hẳn", js_text)

            # Permanent purge API (DELETE /api/jobs/{job_id}) still deletes DB rows + chapters
            self.assertEqual(client.delete("/api/jobs/bad;id").status_code, 400)
            self.assertEqual(client.delete("/api/jobs/doesnotexist").status_code, 404)
            del_res = client.delete(f"/api/jobs/{job1}")
            self.assertEqual(del_res.status_code, 200)
            self.assertIsNone(temp_storage.get_job(job1))
            self.assertEqual(temp_storage.get_chapters(job1), [])
            r1_fresh = client.post(
                "/api/inspect",
                files={"file": ("novel_1.txt", io.BytesIO(novel_1), "text/plain")},
            )
            self.assertEqual(r1_fresh.status_code, 200)
            self.assertFalse(r1_fresh.json()["resumed"])
            self.assertNotEqual(r1_fresh.json()["job_id"], job1)

    def test_custom_chapter_selection_and_skip_already_translated(self):
        # 1. Unit tests for parse_chapter_selection and format_unit_ranges
        self.assertEqual(parse_chapter_selection("1-3", 10), [1, 2, 3])
        self.assertEqual(parse_chapter_selection("1-3, 5, 6, 7", 10), [1, 2, 3, 5, 6, 7])
        self.assertEqual(parse_chapter_selection("5", 10), [5])
        self.assertEqual(parse_chapter_selection("7, 1 - 3; 2, 5–6", 10), [1, 2, 3, 5, 6, 7])
        self.assertEqual(format_unit_ranges([1, 2, 3, 5, 6, 7]), "1-3, 5-7")
        self.assertEqual(format_unit_ranges([4]), "4")

        for bad in ("", "5-2", "0", "1-11", "abc", "1--3"):
            with self.assertRaises(ValueError):
                parse_chapter_selection(bad, 10)

        # 2. End-to-end API & worker: 1-3 -> 1-3,5,6,7 (no retranslate!) -> single already-done -> single pending
        client = TestClient(app)
        html_res = client.get("/")
        self.assertEqual(html_res.status_code, 200)
        self.assertIn("customRangeInput", html_res.text)
        self.assertIn("customRangeSummary", html_res.text)

        novel_txt = "\n\n".join(
            f"Chương {i}: Hành trình {i}\n\n" + (f"Nội dung chương {i} đầy đủ chi tiết và kịch tính. " * 20)
            for i in range(1, 8)
        ).encode("utf-8")

        with temp_job_env("custom_sel.db") as (_, _):
            translated_titles = []

            def _fake_chunk(**kwargs):
                translated_titles.append(kwargs["title"])
                return TranslationChunkResult(
                    translated_title=kwargs["title"],
                    translated_text=f"Bản dịch hoàn chỉnh của {kwargs['title']}. " + ("Mạch văn mượt mà tự nhiên. " * 25),
                    footnotes_text="",
                    glossary_updates={"characters": {}, "terms": {}},
                    retries_used=0,
                )

            with (
                patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-2.5-flash", "")),
                patch("app.main.get_env_api_key", return_value="fake-key"),
                patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))),
                patch("app.worker.translate_chunk_with_retry", side_effect=_fake_chunk),
            ):
                r_ins = client.post(
                    "/api/inspect",
                    files={"file": ("sel_novel.txt", io.BytesIO(novel_txt), "text/plain")},
                )
                self.assertEqual(r_ins.status_code, 200)
                job_id = r_ins.json()["job_id"]
                self.assertEqual(r_ins.json()["total_units"], 7)

                # Invalid range returns HTTP 400
                bad_res = client.post(
                    f"/api/jobs/{job_id}/start",
                    json={"chapter_selection": "1-99"},
                )
                self.assertEqual(bad_res.status_code, 400)

                # Run 1: "1-3" -> translates chapters 1, 2, 3
                r1 = client.post(f"/api/jobs/{job_id}/start", json={"chapter_selection": "1-3"})
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["selected_units"], [1, 2, 3])
                st1 = wait_for_job_done(client, job_id)
                self.assertEqual(st1["job"]["status"], "completed")
                self.assertEqual(st1["job"]["selected_units"], [1, 2, 3])
                self.assertEqual(st1["job"]["selected_completed_units"], 3)
                self.assertEqual(st1["job"]["completed_units"], 3)
                self.assertEqual(st1["audit"]["completed_unit_indices"], [1, 2, 3])
                self.assertEqual(len(translated_titles), 3)

                # Run 2: "1-3, 5, 6, 7" -> must skip 1, 2, 3 and translate ONLY 5, 6, 7
                r2 = client.post(f"/api/jobs/{job_id}/start", json={"chapter_selection": "1-3, 5, 6, 7"})
                self.assertEqual(r2.status_code, 200)
                st2 = wait_for_job_done(client, job_id)
                self.assertEqual(st2["job"]["status"], "completed")
                self.assertEqual(st2["job"]["selected_units"], [1, 2, 3, 5, 6, 7])
                self.assertEqual(st2["job"]["selected_completed_units"], 6)
                self.assertEqual(st2["job"]["completed_units"], 6)
                self.assertEqual(st2["audit"]["completed_unit_indices"], [1, 2, 3, 5, 6, 7])
                self.assertEqual(
                    translated_titles,
                    [
                        "Chương 1: Hành trình 1",
                        "Chương 2: Hành trình 2",
                        "Chương 3: Hành trình 3",
                        "Chương 5: Hành trình 5",
                        "Chương 6: Hành trình 6",
                        "Chương 7: Hành trình 7",
                    ],
                )

                # Run 3: single already-translated chapter "5" -> 0 new calls, reflected as already translated
                r3 = client.post(f"/api/jobs/{job_id}/start", json={"chapter_selection": "5"})
                self.assertEqual(r3.status_code, 200)
                st3 = wait_for_job_done(client, job_id)
                self.assertEqual(st3["job"]["status"], "completed")
                self.assertEqual(st3["job"]["selected_units"], [5])
                self.assertEqual(st3["job"]["selected_completed_units"], 1)
                self.assertIn("không dịch lại", st3["job"]["status_message"])
                self.assertEqual(len(translated_titles), 6)

                # Run 4: single untranslated chapter "4" -> translates ONLY chapter 4
                r4 = client.post(f"/api/jobs/{job_id}/start", json={"chapter_selection": "4"})
                self.assertEqual(r4.status_code, 200)
                st4 = wait_for_job_done(client, job_id)
                self.assertEqual(st4["job"]["status"], "completed")
                self.assertEqual(st4["job"]["selected_units"], [4])
                self.assertEqual(st4["job"]["selected_completed_units"], 1)
                self.assertEqual(st4["job"]["completed_units"], 7)
                self.assertEqual(st4["audit"]["completed_unit_indices"], [1, 2, 3, 4, 5, 6, 7])
                self.assertEqual(translated_titles[-1], "Chương 4: Hành trình 4")
                self.assertEqual(len(translated_titles), 7)

                # Inspect resume exposes completed_unit_indices and selected_units
                r_reins = client.post(
                    "/api/inspect",
                    files={"file": ("sel_novel.txt", io.BytesIO(novel_txt), "text/plain")},
                )
                self.assertEqual(r_reins.status_code, 200)
                self.assertEqual(r_reins.json()["completed_unit_indices"], [1, 2, 3, 4, 5, 6, 7])
                self.assertEqual(r_reins.json()["selected_units"], [4])

    def test_skip_chapters_persists_through_full_book_translation(self):
        client = TestClient(app)
        html_res = client.get("/")
        self.assertIn("skipChaptersInput", html_res.text)

        novel_txt = "\n\n".join(
            f"Chương {i}: Mục {i}\n\n" + (f"Nội dung mục {i} đầy đủ tình tiết hấp dẫn. " * 20)
            for i in range(1, 7)
        ).encode("utf-8")

        with temp_job_env("skip_test.db") as (temp_storage, _):
            called_titles = []

            def _fake_chunk(**kwargs):
                called_titles.append(kwargs["title"])
                return TranslationChunkResult(
                    translated_title=kwargs["title"],
                    translated_text=f"Bản dịch hoàn chỉnh của {kwargs['title']}. " + ("Văn phong trôi chảy. " * 25),
                    footnotes_text="",
                    glossary_updates={"characters": {}, "terms": {}},
                    retries_used=0,
                )

            with (
                patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-2.5-flash", "")),
                patch("app.main.get_env_api_key", return_value="fake-key"),
                patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))),
                patch("app.worker.translate_chunk_with_retry", side_effect=_fake_chunk),
            ):
                r_ins = client.post(
                    "/api/inspect",
                    files={"file": ("skip_novel.txt", io.BytesIO(novel_txt), "text/plain")},
                )
                job_id = r_ins.json()["job_id"]

                # Invalid skip expression returns HTTP 400
                bad_skip = client.post(f"/api/jobs/{job_id}/start", json={"skip_chapters": "1-99"})
                self.assertEqual(bad_skip.status_code, 400)

                # Run 1: translate first 4 chapters while skipping chapters 1 and 2
                r1 = client.post(
                    f"/api/jobs/{job_id}/start",
                    json={"target_units": 4, "skip_chapters": "1-2"},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["skipped_units"], [1, 2])
                st1 = wait_for_job_done(client, job_id)
                self.assertEqual(st1["job"]["status"], "completed")
                self.assertEqual(st1["job"]["skipped_units"], [1, 2])
                self.assertEqual(st1["audit"]["completed_unit_indices"], [3, 4])
                self.assertEqual(st1["audit"]["missing_in_between"], [])
                self.assertEqual(called_titles, ["Chương 3: Mục 3", "Chương 4: Mục 4"])

                # Run 2: "Dịch toàn bộ truyện" without re-sending skip_chapters -> must STILL skip 1, 2 and translate only 5, 6
                r2 = client.post(f"/api/jobs/{job_id}/start", json={"target_units": 6})
                self.assertEqual(r2.status_code, 200)
                st2 = wait_for_job_done(client, job_id)
                self.assertEqual(st2["job"]["status"], "completed")
                self.assertEqual(st2["job"]["skipped_units"], [1, 2])
                self.assertEqual(st2["audit"]["completed_unit_indices"], [3, 4, 5, 6])
                self.assertEqual(st2["audit"]["missing_in_between"], [])
                self.assertEqual(
                    called_titles,
                    ["Chương 3: Mục 3", "Chương 4: Mục 4", "Chương 5: Mục 5", "Chương 6: Mục 6"],
                )

                # Chapters 1 and 2 remain completely untouched in DB
                chapters_db = {c["unit_index"]: c for c in temp_storage.get_chapters(job_id)}
                self.assertEqual(chapters_db[1]["status"], "pending")
                self.assertEqual(chapters_db[1]["translated_text"], "")
                self.assertEqual(chapters_db[2]["status"], "pending")
                self.assertEqual(chapters_db[2]["translated_text"], "")

                # Re-upload resume returns skipped_units=[1, 2]
                r_re = client.post(
                    "/api/inspect",
                    files={"file": ("skip_novel.txt", io.BytesIO(novel_txt), "text/plain")},
                )
                self.assertEqual(r_re.json()["skipped_units"], [1, 2])
                self.assertEqual(r_re.json()["missing_in_between"], [])

                # Run 3: clearing skip_chapters="" translates previously skipped 1 and 2 without redoing 3..6
                r3 = client.post(
                    f"/api/jobs/{job_id}/start",
                    json={"target_units": 6, "skip_chapters": ""},
                )
                self.assertEqual(r3.status_code, 200)
                st3 = wait_for_job_done(client, job_id)
                self.assertEqual(st3["job"]["skipped_units"], [])
                self.assertEqual(st3["audit"]["completed_unit_indices"], [1, 2, 3, 4, 5, 6])
                self.assertEqual(
                    called_titles,
                    [
                        "Chương 3: Mục 3",
                        "Chương 4: Mục 4",
                        "Chương 5: Mục 5",
                        "Chương 6: Mục 6",
                        "Chương 1: Mục 1",
                        "Chương 2: Mục 2",
                    ],
                )

    def test_speed_reporting_text_and_file_jobs(self):
        client = TestClient(app)

        def _ollama_speed_handler(method, url, body, client_obj, **kwargs):
            model_name = body.get("model", "")
            user_msg = body["messages"][-1]["content"]
            if "HY-MT" in model_name:
                out = "Lâm Phong chậm rãi bước vào sơn môn. " * 6
            elif "<TRANSLATION>" in user_msg or "Dịch chương" in user_msg:
                out = "<TITLE>Chương 1</TITLE><TRANSLATION>" + ("Hắn chậm rãi bước vào sơn môn. " * 6) + "</TRANSLATION>"
            else:
                out = "Hắn quả thực là bậc cao nhân Trung Nguyên. " * 5
            lines = [
                json.dumps({"message": {"role": "assistant", "content": out[:20]}, "done": False}, ensure_ascii=False),
                json.dumps({"message": {"role": "assistant", "content": out[20:]}, "done": False}, ensure_ascii=False),
                json.dumps(
                    {
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "eval_count": 100,
                        "eval_duration": 2_000_000_000,
                    },
                    ensure_ascii=False,
                ),
            ]
            return FakeOllamaStreamResponse(lines)

        with patch("app.translator.httpx.Client", lambda **kw: FakeOllamaClient(_ollama_speed_handler, **kw)):
            # 1. Tab 2 non-stream JSON response exposes tokens_per_sec & output_tokens
            r_txt = client.post(
                "/api/translate-text",
                json={
                    "model_preset": "gemma4_e2b",
                    "source_lang": "vi_convert",
                    "text": "Hắn đích thực là một vị cao nhân từ Trung Nguyên tới.",
                },
            )
            self.assertEqual(r_txt.status_code, 200)
            self.assertEqual(r_txt.json()["tokens_per_sec"], 50.0)
            self.assertEqual(r_txt.json()["output_tokens"], 100)

            # 2. Tab 2 NDJSON stream exposes tokens_per_sec on done event
            r_stream = client.post(
                "/api/translate-text/stream",
                json={
                    "model_preset": "gemma4_e2b",
                    "source_lang": "vi_convert",
                    "text": "Hắn đích thực là một vị cao nhân từ Trung Nguyên tới.",
                },
            )
            self.assertEqual(r_stream.status_code, 200)
            events = [json.loads(line) for line in r_stream.text.splitlines() if line.strip()]
            done_events = [e for e in events if e.get("type") == "done"]
            self.assertEqual(len(done_events), 1)
            self.assertEqual(done_events[0]["tokens_per_sec"], 50.0)
            self.assertEqual(done_events[0]["output_tokens"], 100)

            # 3. Tab 1 persists last_tokens_per_sec in SQLite & exposes tokens_per_sec via GET /api/jobs/{job_id}
            with temp_job_env("speed_file.db"):
                novel_txt = (
                    "Chương 1: Mở đầu\n\n"
                    + ("Hắn tại trên núi tu luyện thập phần chăm chỉ. " * 6)
                ).encode("utf-8")
                r_ins = client.post(
                    "/api/inspect",
                    files={"file": ("speed_sample.txt", io.BytesIO(novel_txt), "text/plain")},
                )
                self.assertEqual(r_ins.status_code, 200)
                job_id = r_ins.json()["job_id"]

                with patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))):
                    r_start = client.post(
                        f"/api/jobs/{job_id}/start",
                        json={"model_preset": "gemma4_e2b", "source_lang": "vi_convert", "target_units": 1},
                    )
                    self.assertEqual(r_start.status_code, 200)
                    st = wait_for_job_done(client, job_id, max_polls=30, interval=0.05)

                self.assertEqual(st["job"]["status"], "completed")
                self.assertEqual(st["tokens_per_sec"], 50.0)
                self.assertEqual(st["job"]["last_tokens_per_sec"], 50.0)

                r_reset = client.post(f"/api/jobs/{job_id}/reset")
                self.assertEqual(r_reset.status_code, 200)
                st_after_reset = client.get(f"/api/jobs/{job_id}").json()
                self.assertIsNone(st_after_reset["tokens_per_sec"])
                self.assertIsNone(st_after_reset["job"]["last_tokens_per_sec"])
