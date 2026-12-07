from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient

from tests.helpers import SAMPLE_CHAPTERS, SAMPLE_JOB, temp_job_env

from app.exporters import export_novel
from app.main import app
from app.models import ParsedDocument, RawChapter
from app.parsers import parse_novel_file
from app.splitter import split_long_chapter_for_llm, split_novel
from app.storage import count_words_and_tokens


class ParserExporterTests(unittest.TestCase):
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

    def test_word_and_approx_token_counts_and_lazy_backfill(self):
        # Unit check on count_words_and_tokens: empty, Latin/Vietnamese, CJK, mixed
        self.assertEqual(count_words_and_tokens(["", "   \n\t "]), (0, 0))
        vi_words, vi_tokens = count_words_and_tokens(["Chương 1: Khởi đầu", "Ánh trăng chiếu xuống mặt hồ."])
        self.assertEqual(vi_words, 10)
        self.assertGreater(vi_tokens, vi_words)

        cjk_words, cjk_tokens = count_words_and_tokens(["第一章", "天地玄黄宇宙洪荒"])
        self.assertEqual(cjk_words, 11)
        self.assertEqual(cjk_tokens, 11)

        client = TestClient(app)
        novel_txt = (
            "Chương 1: Khởi đầu\n\n"
            + ("Ánh trăng chiếu xuống mặt hồ tĩnh lặng giữa rừng sâu. " * 20)
        ).encode("utf-8")

        with temp_job_env("stats.db", with_worker=False) as (temp_storage, _):
            r_ins = client.post(
                "/api/inspect",
                files={"file": ("stats_novel.txt", io.BytesIO(novel_txt), "text/plain")},
            )
            self.assertEqual(r_ins.status_code, 200)
            body = r_ins.json()
            job_id = body["job_id"]
            self.assertGreater(body["word_count"], 200)
            self.assertGreater(body["approx_token_count"], body["word_count"])

            # Re-upload returns the same cached counts
            r_resume = client.post(
                "/api/inspect",
                files={"file": ("stats_novel.txt", io.BytesIO(novel_txt), "text/plain")},
            )
            self.assertEqual(r_resume.status_code, 200)
            self.assertEqual(r_resume.json()["word_count"], body["word_count"])
            self.assertEqual(r_resume.json()["approx_token_count"], body["approx_token_count"])

            # Simulate legacy DB row with uncomputed stats (-1, -1) -> lazy backfill populates it once
            with temp_storage._lock, temp_storage._connect() as conn:
                conn.execute(
                    "UPDATE jobs SET word_count = -1, approx_token_count = -1 WHERE id = ?",
                    (job_id,),
                )

            r_get = client.get(f"/api/jobs/{job_id}")
            self.assertEqual(r_get.status_code, 200)
            job_obj = r_get.json()["job"]
            self.assertEqual(job_obj["word_count"], body["word_count"])
            self.assertEqual(job_obj["approx_token_count"], body["approx_token_count"])
