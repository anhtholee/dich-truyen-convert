from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.exporters import export_novel
from app.main import app
from app.models import ParsedDocument, RawChapter
from app.parsers import parse_novel_file
from app.splitter import split_long_chapter_for_llm, split_novel
from app.storage import JobStorage
from app.translator import (
    GEMINI_TIMEOUT_MS,
    TranslationChunkResult,
    _is_non_retryable_error,
    _parse_llm_response,
    translate_chunk_with_retry,
    validate_chunk_translation,
)
from app.worker import TranslationWorkerManager


SAMPLE_JOB = {
    "id": "testjob01",
    "title": "Truyện Thử Nghiệm Hán Việt",
    "author": "Tác Giả Mẫu",
    "has_chapters": True,
    "include_footnotes": True,
}

SAMPLE_CHAPTERS = [
    {
        "unit_index": 1,
        "title": "Chương 1: Khởi Đầu Gian Nan",
        "translated_text": (
            "Ánh trăng bàng bạc chiếu xuống sân viện thanh tịnh.\n\n"
            "\"Huynh đệ, ngươi rốt cuộc đã chuẩn bị xong chưa?\" Lý Thanh khẽ hỏi, ánh mắt lộ vẻ kiên định."
        ),
        "footnotes_text": "- Sân viện: Khoảng sân trong phủ đệ cổ đại.",
    },
    {
        "unit_index": 2,
        "title": "Chương 2: Phong Ba Nổi Lên",
        "translated_text": (
            "Sáng sớm hôm sau, tin tức kinh thiên động địa đã truyền khắp kinh thành.\n\n"
            "Tại hạ vốn không muốn tranh đấu, nhưng thế sự bức người, đành phải xuất kiếm."
        ),
        "footnotes_text": "- Kinh thiên động địa: Chấn động trời đất, ý chỉ sự việc vô cùng nghiêm trọng.",
    },
]


class PipelineTests(unittest.TestCase):
    def test_splitter_tiers(self):
        # Tier 1: TOC valid
        toc_doc = ParsedDocument(
            title="Test",
            author="",
            toc_chapters=[
                RawChapter(1, "Chương 1: Mở đầu", "Nội dung chương 1 " * 25, from_toc=True),
                RawChapter(2, "Chương 2: Tiếp theo", "Nội dung chương 2 " * 25, from_toc=True),
            ],
            full_text=("Nội dung chương 1 " * 25) + "\n\n" + ("Nội dung chương 2 " * 25),
        )
        res1 = split_novel(toc_doc)
        self.assertEqual(res1.split_mode, "toc")
        self.assertTrue(res1.has_chapters)
        self.assertEqual(len(res1.chapters), 2)

        # Tier 2: Regex with leading TOC index skipped
        regex_text = "\n".join(
            [
                "Mục lục",
                "Chương 1: Khởi đầu",
                "Chương 2: Đột phá",
                "",
                "Chương 1: Khởi đầu",
                "Hắn tại trên bàn cầm lấy một cái trường kiếm, ánh mắt sắc bén nhìn về phương xa. " * 6,
                "",
                "Chương 2: Đột phá",
                "Sau ba ngày bế quan tu luyện, linh khí trong cơ thể hắn cuối cùng cũng bùng phát. " * 6,
            ]
        )
        regex_doc = ParsedDocument(title="Regex Test", author="", toc_chapters=[], full_text=regex_text)
        res2 = split_novel(regex_doc)
        self.assertEqual(res2.split_mode, "regex")
        self.assertTrue(res2.has_chapters)
        self.assertEqual(len(res2.chapters), 2)

        # Tier 3: Length chunk fallback
        plain_text = "\n\n".join([f"Đoạn văn thứ {i}: " + ("chữ mẫu " * 120) for i in range(1, 30)])
        chunk_doc = ParsedDocument(title="Chunk Test", author="", toc_chapters=[], full_text=plain_text)
        res3 = split_novel(chunk_doc)
        self.assertEqual(res3.split_mode, "chunk")
        self.assertFalse(res3.has_chapters)
        self.assertGreater(len(res3.chapters), 1)

        # Long chapter sub-splitting
        long_ch = "\n\n".join(["Đoạn dài " * 400 for _ in range(5)])
        subs = split_long_chapter_for_llm(long_ch, max_chars=4000)
        self.assertGreater(len(subs), 2)

    def test_exporters_and_roundtrip_parsers(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # HTML
            html_bytes, _ = export_novel("html", SAMPLE_JOB, SAMPLE_CHAPTERS)
            html_str = html_bytes.decode("utf-8")
            self.assertIn('href="#ch-1"', html_str)
            self.assertIn('id="ch-2"', html_str)

            # TXT
            txt_bytes, _ = export_novel("txt", SAMPLE_JOB, SAMPLE_CHAPTERS)
            self.assertIn("Chương 1: Khởi Đầu Gian Nan", txt_bytes.decode("utf-8"))

            # PDF (check Vietnamese text, outline TOC, and internal hyperlinks)
            pdf_bytes, _ = export_novel("pdf", SAMPLE_JOB, SAMPLE_CHAPTERS)
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
                self.assertGreaterEqual(len(pdf_doc), 4)
                toc = pdf_doc.get_toc()
                self.assertEqual(len(toc), 2)
                full_pdf_text = "\n".join(p.get_text("text") for p in pdf_doc).replace("\xa0", " ")
                self.assertIn("Khởi Đầu Gian Nan", full_pdf_text)
                links_found = sum(len(p.get_links()) for p in pdf_doc)
                self.assertGreaterEqual(links_found, 2)

            pdf_path = tmp_dir / "sample.pdf"
            pdf_path.write_bytes(pdf_bytes)
            parsed_pdf = parse_novel_file(pdf_path)
            self.assertGreaterEqual(len(parsed_pdf.toc_chapters), 2)

            # EPUB roundtrip
            epub_bytes, _ = export_novel("epub", SAMPLE_JOB, SAMPLE_CHAPTERS)
            epub_path = tmp_dir / "sample.epub"
            epub_path.write_bytes(epub_bytes)
            parsed_epub = parse_novel_file(epub_path)
            self.assertGreaterEqual(len(parsed_epub.toc_chapters), 2)

            # DOCX roundtrip
            docx_bytes, _ = export_novel("docx", SAMPLE_JOB, SAMPLE_CHAPTERS)
            docx_path = tmp_dir / "sample.docx"
            docx_path.write_bytes(docx_bytes)
            parsed_docx = parse_novel_file(docx_path)
            self.assertGreaterEqual(len(parsed_docx.toc_chapters), 2)

            # PRC roundtrip
            prc_bytes, _ = export_novel("prc", SAMPLE_JOB, SAMPLE_CHAPTERS)
            prc_path = tmp_dir / "sample.prc"
            prc_path.write_bytes(prc_bytes)
            parsed_prc = parse_novel_file(prc_path)
            self.assertIn("Phong Ba Nổi Lên", parsed_prc.full_text)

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

        with patch("app.worker.translate_chunk_with_retry", side_effect=_fake_translate):
            r_start = client.post(
                f"/api/jobs/{job_id}/start",
                json={
                    "provider": "gemini",
                    "model": "gemini-2.5-flash",
                    "base_url": "",
                    "api_key": "fake-key-for-test",
                    "genre": "tien_hiep",
                    "include_footnotes": True,
                    "target_units": 1,
                },
            )
            self.assertEqual(r_start.status_code, 200)

            # Wait briefly for background thread to complete 1 unit
            import time

            for _ in range(30):
                st = client.get(f"/api/jobs/{job_id}").json()
                if st["job"]["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.1)

            st = client.get(f"/api/jobs/{job_id}").json()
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

        import gc
        import time

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            temp_storage = JobStorage(db_path=Path(tmp) / "test_jobs.db")
            temp_worker = TranslationWorkerManager(temp_storage)
            with patch("app.main.storage", temp_storage), patch("app.main.worker_manager", temp_worker):
                r_ins = client.post(
                    "/api/inspect",
                    files={"file": ("retry_sample.txt", io.BytesIO(novel_txt), "text/plain")},
                )
                self.assertEqual(r_ins.status_code, 200)
                job_id = r_ins.json()["job_id"]

                # First run fails with 402 error
                with patch(
                    "app.worker.translate_chunk_with_retry",
                    side_effect=RuntimeError("Lỗi gọi API (ClientError): 402 RESOURCE_EXHAUSTED"),
                ):
                    r_fail_start = client.post(
                        f"/api/jobs/{job_id}/start",
                        json={"provider": "gemini", "model": "gemini-2.5-flash", "api_key": "fake-key", "target_units": 2},
                    )
                    self.assertEqual(r_fail_start.status_code, 200)
                    for _ in range(30):
                        st = client.get(f"/api/jobs/{job_id}").json()
                        if st["job"]["status"] in {"completed", "failed"}:
                            break
                        time.sleep(0.05)
                    st = client.get(f"/api/jobs/{job_id}").json()
                    self.assertEqual(st["job"]["status"], "failed")
                    self.assertIn("402 RESOURCE_EXHAUSTED", st["job"]["error_message"])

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

                with patch("app.worker.translate_chunk_with_retry", side_effect=_ok_translate):
                    r_ok_start = client.post(
                        f"/api/jobs/{job_id}/start",
                        json={"provider": "gemini", "model": "gemini-2.5-flash", "api_key": "fake-key", "target_units": 2},
                    )
                    self.assertEqual(r_ok_start.status_code, 200)
                    for _ in range(30):
                        st2 = client.get(f"/api/jobs/{job_id}").json()
                        if st2["job"]["status"] in {"completed", "failed"}:
                            break
                        time.sleep(0.05)
                    st2 = client.get(f"/api/jobs/{job_id}").json()
                    self.assertEqual(st2["job"]["status"], "completed")
                    self.assertEqual(st2["job"]["error_message"], "")
                    self.assertEqual(st2["job"]["completed_units"], 2)
                for t in list(temp_worker._threads.values()):
                    t.join(timeout=2.0)
            del temp_worker, temp_storage
            gc.collect()

    def test_recover_stale_running_jobs_and_gemini_timeout(self):
        self.assertGreaterEqual(GEMINI_TIMEOUT_MS, 30_000)
        import gc

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            temp_storage = JobStorage(db_path=Path(tmp) / "stale_test.db")
            from app.models import SplitResult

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
            del temp_storage
            gc.collect()

    def test_pause_mid_chapter_saves_subchunk_and_resumes(self):
        import gc
        import json
        import threading
        import time

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            temp_storage = JobStorage(db_path=Path(tmp) / "partial_test.db")
            temp_worker = TranslationWorkerManager(temp_storage)
            from app.models import SplitResult

            long_ch = ("Hắn tại trên núi tu luyện thập phần chăm chỉ. " * 260)  # >10,000 chars -> 2 sub-chunks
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

            with patch("app.worker.translate_chunk_with_retry", side_effect=_translate_and_pause):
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

            del temp_worker, temp_storage
            gc.collect()

    def test_translation_quality_validation_and_tag_stripping(self):
        self.assertIsNotNone(validate_chunk_translation("Nội dung", ""))
        self.assertIsNotNone(validate_chunk_translation("A" * 1000, "Quá ngắn"))
        self.assertIsNotNone(validate_chunk_translation("Nội dung", "Bản dịch <GLOSSARY_JSON>{}</GLOSSARY_JSON>"))
        self.assertIsNone(validate_chunk_translation("A" * 1000, "Bản dịch đầy đủ. " * 60))

        raw_no_trans_tag = (
            "<TITLE>Chương 1: Mới</TITLE>\n"
            "Đây là nội dung đã dịch mượt mà.\n"
            "<FOOTNOTES>- Chú thích mẫu</FOOTNOTES>\n"
            '<GLOSSARY_JSON>{"characters": {"A": "B"}, "terms": {}}</GLOSSARY_JSON>'
        )
        parsed = _parse_llm_response(raw_no_trans_tag, "Fallback", include_footnotes=True)
        self.assertEqual(parsed.translated_title, "Chương 1: Mới")
        self.assertEqual(parsed.translated_text, "Đây là nội dung đã dịch mượt mà.")
        self.assertNotIn("GLOSSARY_JSON", parsed.translated_text)

        source_long = "Hắn tại trên núi tu luyện thập phần chăm chỉ. " * 25
        responses = iter(
            [
                "<TRANSLATION>Quá ngắn</TRANSLATION>",
                f"<TRANSLATION>{'Hắn chăm chỉ tu luyện trên núi. ' * 25}</TRANSLATION>",
            ]
        )
        with patch("app.translator._call_gemini", side_effect=lambda **kw: next(responses)), patch(
            "app.translator.time.sleep", return_value=None
        ):
            res = translate_chunk_with_retry(
                provider="gemini",
                model="gemini-2.5-flash",
                base_url="",
                api_key="fake-key",
                genre="auto",
                include_footnotes=False,
                title="Chương 1",
                source_chunk=source_long,
                glossary={},
            )
            self.assertEqual(res.retries_used, 1)
            self.assertIn("Hắn chăm chỉ tu luyện trên núi.", res.translated_text)

    def test_audit_and_auto_retranslate_in_between_gaps(self):
        import gc
        import time

        client = TestClient(app)
        chapters_txt = "\n\n".join(
            f"Chương {i}: Thử thách thứ {i}\n\n" + (f"Nội dung gốc chương {i} rất dài và chi tiết. " * 20)
            for i in range(1, 6)
        ).encode("utf-8")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            temp_storage = JobStorage(db_path=Path(tmp) / "gap_test.db")
            temp_worker = TranslationWorkerManager(temp_storage)
            with patch("app.main.storage", temp_storage), patch("app.main.worker_manager", temp_worker):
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

                with patch("app.worker.translate_chunk_with_retry", side_effect=_fill_gap_translate):
                    r_start = client.post(
                        f"/api/jobs/{job_id}/start",
                        json={"provider": "gemini", "model": "gemini-2.5-flash", "api_key": "fake-key", "target_units": 5},
                    )
                    self.assertEqual(r_start.status_code, 200)
                    for _ in range(40):
                        st = client.get(f"/api/jobs/{job_id}").json()
                        if st["job"]["status"] in {"completed", "failed"}:
                            break
                        time.sleep(0.05)

                st = client.get(f"/api/jobs/{job_id}").json()
                self.assertEqual(len(translated_calls), 2)
                self.assertEqual(translated_calls, ["Chương 2: Thử thách thứ 2", "Chương 4: Thử thách thứ 4"])
                self.assertEqual(st["job"]["status"], "completed")
                self.assertEqual(st["job"]["completed_units"], 5)
                self.assertEqual(st["audit"]["missing_in_between"], [])

                for t in list(temp_worker._threads.values()):
                    t.join(timeout=2.0)
            del temp_worker, temp_storage
            gc.collect()

    def test_backend_only_ai_config_start_payload(self):
        import gc
        import time

        client = TestClient(app)
        novel_txt = (
            "Chương 1: Khởi hành\n\n"
            + ("Hắn cầm kiếm rời khỏi sơn trang dưới ánh bình minh. " * 15)
        ).encode("utf-8")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            temp_storage = JobStorage(db_path=Path(tmp) / "backend_cfg.db")
            temp_worker = TranslationWorkerManager(temp_storage)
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
                patch("app.main.storage", temp_storage),
                patch("app.main.worker_manager", temp_worker),
                patch("app.main.get_env_ai_config", return_value=("openai_compatible", "custom-model", "http://localhost:11434/v1")),
                patch("app.main.get_env_api_key", return_value="backend-secret-key"),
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
                for _ in range(30):
                    st = client.get(f"/api/jobs/{job_id}").json()
                    if st["job"]["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.05)

                st = client.get(f"/api/jobs/{job_id}").json()
                self.assertEqual(st["job"]["status"], "completed")
                self.assertEqual(captured["provider"], "openai_compatible")
                self.assertEqual(captured["model"], "custom-model")
                self.assertEqual(captured["base_url"], "http://localhost:11434/v1")
                self.assertEqual(captured["api_key"], "backend-secret-key")

                for t in list(temp_worker._threads.values()):
                    t.join(timeout=2.0)
            del temp_worker, temp_storage
            gc.collect()

    def test_clear_recent_history_preserves_db_and_resumes(self):
        import gc

        client = TestClient(app)
        novel_1 = (
            "Chương 1: Khởi đầu\n\n"
            + ("Ánh trăng chiếu xuống mặt hồ tĩnh lặng giữa rừng sâu. " * 15)
        ).encode("utf-8")
        novel_2 = (
            "Chương 1: Ngoại truyện\n\n"
            + ("Gió nhẹ thổi qua triền đồi xanh rì bóng trúc. " * 15)
        ).encode("utf-8")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            temp_storage = JobStorage(db_path=Path(tmp) / "history_clear.db")

            with patch("app.main.storage", temp_storage):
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

            del temp_storage
            gc.collect()


if __name__ == "__main__":
    unittest.main(verbosity=2)
