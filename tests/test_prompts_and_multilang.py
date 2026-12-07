from __future__ import annotations

import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import unquote

from fastapi.testclient import TestClient
from google.genai import types as genai_types

from tests.helpers import temp_job_env, wait_for_job_done

from app.config import MAX_CHUNK_CHARS, MAX_CHUNK_CHARS_ZH, get_gemini_thinking_level, get_max_chunk_chars
from app.main import app
from app.models import ParsedDocument
from app.parsers.txt_parser import decode_bytes
from app.prompt_profiles import (
    CompactLocalLLMProfile,
    LiteraryLLMProfile,
    filter_custom_notes_for_text,
)
from app.splitter import split_novel
from app.translator import (
    TranslationChunkResult,
    _build_gemini_thinking_config,
    _build_system_prompt,
    _call_gemini,
    _format_glossary,
    _parse_llm_response,
    detect_source_language,
    merge_glossary,
    translate_book_metadata,
    translate_chunk_with_retry,
    translate_text,
    validate_chunk_translation,
)
from app.worker import _should_translate_chapter_title


class PromptAndMultilangTests(unittest.TestCase):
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
        with (
            patch("app.translator._call_gemini", side_effect=lambda **kw: next(responses)),
            patch("app.translator.time.sleep", return_value=None),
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

    def test_chinese_and_english_novels_detection_splitting_prompts_and_pipeline(self):
        # 1. Language detection (zh simplified/traditional, en with loanwords, vi_convert with stray Hanzi)
        self.assertEqual(
            detect_source_language(["第一章 风起云涌\n\n少年站在山巅，望着远方的云海翻腾不已。"]),
            "zh",
        )
        self.assertEqual(
            detect_source_language(["第一章 風起雲湧\n\n少年站在山巔，望著遠方的雲海翻騰不已。"]),
            "zh",
        )
        self.assertEqual(
            detect_source_language(["Chapter One: The Café\n\nArthur walked briskly past the fiancé's carriage in the rain."]),
            "en",
        )
        self.assertEqual(
            detect_source_language(["Chương 1: Phong ba\n\nHắn tại trên núi tu luyện thập phần chăm chỉ. Đôi khi có vài chữ 剑 còn sót."]),
            "vi_convert",
        )

        # 2. GB18030 TXT decoding (no UTF-16 mojibake)
        gb_sample = "第一章 初入江湖\n\n清风徐来，水波不兴。少年握紧长剑踏上山路。" * 4
        decoded = decode_bytes(gb_sample.encode("gb18030"))
        self.assertIn("第一章 初入江湖", decoded)
        self.assertIn("少年握紧长剑踏上山路", decoded)

        # 3. Chinese & English chapter splitting + chunk limit helper
        self.assertEqual(get_max_chunk_chars("zh"), MAX_CHUNK_CHARS_ZH)
        self.assertEqual(get_max_chunk_chars("en"), MAX_CHUNK_CHARS)

        zh_doc = ParsedDocument(
            title="zh_book",
            author="",
            toc_chapters=[],
            full_text=(
                "第一章 初入山门\n\n"
                + ("少年沿着青石台阶缓缓而上，山间云雾缭绕，松涛阵阵作响。" * 6)
                + "\n\n第二章 藏经阁\n\n"
                + ("老者抚须微笑，递出一卷泛黄的古籍，神色颇为欣慰。" * 6)
            ),
            source_format="txt",
        )
        zh_split = split_novel(zh_doc, max_chunk_chars=get_max_chunk_chars("zh"))
        self.assertEqual(zh_split.split_mode, "regex")
        self.assertTrue(zh_split.has_chapters)
        self.assertEqual(len(zh_split.chapters), 2)

        en_doc = ParsedDocument(
            title="en_book",
            author="",
            toc_chapters=[],
            full_text=(
                "Prologue: Before the Storm\n\n"
                + ("Cold rain swept across the cobblestones of the northern harbor all night long. " * 5)
                + "\n\nChapter One: The Letter\n\n"
                + ("Evelyn broke the wax seal carefully and read the unfamiliar handwriting twice. " * 5)
                + "\n\nChapter 2: Departure\n\n"
                + ("By dawn the ship had already cleared the breakwater and turned toward open sea. " * 5)
            ),
            source_format="txt",
        )
        en_split = split_novel(en_doc, max_chunk_chars=get_max_chunk_chars("en"))
        self.assertEqual(en_split.split_mode, "regex")
        self.assertTrue(en_split.has_chapters)
        self.assertEqual(len(en_split.chapters), 3)

        # 4. System prompts and validation for zh & en
        zh_prompt = _build_system_prompt("tien_hiep", True, source_lang="zh")
        self.assertIn("TIẾNG TRUNG GỐC", zh_prompt)
        en_prompt = _build_system_prompt("fantasy", True, source_lang="en")
        self.assertIn("TIẾNG ANH", en_prompt)

        zh_src = "少年沿着青石台阶缓缓而上。" * 30
        self.assertIsNotNone(validate_chunk_translation(zh_src, "Thiếu niên bước lên.", source_lang="zh"))
        self.assertIsNotNone(
            validate_chunk_translation(
                zh_src,
                "Thiếu niên bước lên từng bậc đá xanh " + ("少年沿着青石台阶" * 10),
                source_lang="zh",
            )
        )
        self.assertIsNone(
            validate_chunk_translation(
                zh_src,
                "Thiếu niên chậm rãi bước dọc theo những bậc thang đá xanh phủ rêu. " * 25,
                source_lang="zh",
            )
        )
        zh_spaced = ("　　「喂……12345」\n\n" + "少年看着眼前的光幕微微皱眉。\n\n") * 8
        self.assertIsNone(
            validate_chunk_translation(
                zh_spaced,
                ("«Này... 12345»\nThiếu niên nhìn màn sáng trước mắt khẽ nhíu mày.\n") * 4,
                source_lang="zh",
            )
        )
        self.assertIsNone(
            validate_chunk_translation(
                "Evelyn walked quietly down the corridor. " * 15,
                "Evelyn lặng lẽ bước dọc theo hành lang dài tối om. " * 12,
                source_lang="en",
            )
        )

        # 5. End-to-end /api/inspect + /api/jobs/{id}/start for zh & en + UI override
        client = TestClient(app)
        zh_bytes = (
            "第一章 云起\n\n"
            + ("山间云雾缭绕，少年握紧手中长剑，目光坚定地望向远方天际。" * 10)
        ).encode("gb18030")
        en_bytes = (
            "Chapter 1: Dawn\n\n"
            + ("The morning fog drifted slowly over the harbor as Arthur checked his compass. " * 10)
        ).encode("utf-8")

        with temp_job_env("multilang.db") as (temp_storage, _):
            seen_langs = []

            def _fake_translate(**kwargs):
                seen_langs.append((kwargs["title"], kwargs.get("source_lang")))
                return TranslationChunkResult(
                    translated_title=f"Đã dịch: {kwargs['title']}",
                    translated_text="Bản dịch tiếng Việt mượt mà, đầy đủ tình tiết nguyên tác. " * 25,
                    footnotes_text="",
                    glossary_updates={"characters": {}, "terms": {}},
                    retries_used=0,
                )

            with (
                patch("app.main.get_env_api_key", return_value="fake-key"),
                patch("app.worker.translate_book_metadata", side_effect=lambda **kw: (kw["title"], kw.get("author", ""))),
                patch("app.worker.translate_chunk_with_retry", side_effect=_fake_translate),
            ):
                r_def = client.get("/api/defaults")
                self.assertEqual(r_def.status_code, 200)
                self.assertEqual(
                    [x["id"] for x in r_def.json()["source_languages"]],
                    ["auto", "vi_convert", "zh", "en"],
                )

                r_zh = client.post(
                    "/api/inspect",
                    files={"file": ("zh_raw.txt", io.BytesIO(zh_bytes), "text/plain")},
                )
                self.assertEqual(r_zh.status_code, 200)
                zh_info = r_zh.json()
                self.assertEqual(zh_info["source_lang"], "zh")

                r_en = client.post(
                    "/api/inspect",
                    files={"file": ("en_raw.txt", io.BytesIO(en_bytes), "text/plain")},
                )
                self.assertEqual(r_en.status_code, 200)
                en_info = r_en.json()
                self.assertEqual(en_info["source_lang"], "en")

                # Start Chinese job keeping detected 'zh' and English job keeping detected 'en'
                self.assertEqual(
                    client.post(
                        f"/api/jobs/{zh_info['job_id']}/start",
                        json={"source_lang": "zh", "genre": "tien_hiep", "include_footnotes": True, "target_units": 1},
                    ).status_code,
                    200,
                )
                self.assertEqual(
                    client.post(
                        f"/api/jobs/{en_info['job_id']}/start",
                        json={"source_lang": "en", "genre": "fantasy", "include_footnotes": False, "target_units": 1},
                    ).status_code,
                    200,
                )

                for jid in (zh_info["job_id"], en_info["job_id"]):
                    st = wait_for_job_done(client, jid, max_polls=40, interval=0.05)
                    self.assertEqual(st["job"]["status"], "completed")

                self.assertIn(("第一章 云起", "zh"), seen_langs)
                self.assertIn(("Chapter 1: Dawn", "en"), seen_langs)

                # Verify UI override updates persisted source_lang
                self.assertEqual(
                    client.post(
                        f"/api/jobs/{en_info['job_id']}/start",
                        json={"source_lang": "vi_convert", "genre": "fantasy", "include_footnotes": False, "target_units": 1},
                    ).status_code,
                    200,
                )
                wait_for_job_done(client, en_info["job_id"], max_polls=40, interval=0.05)
                self.assertEqual(temp_storage.get_job(en_info["job_id"])["source_lang"], "vi_convert")

    def test_gemini_thinking_level_default_and_override(self):
        # Config helper reads env / .env dynamically and defaults to minimal
        with patch("app.config._read_env_var", return_value="minimal"):
            self.assertEqual(get_gemini_thinking_level(), "minimal")
        with patch("app.config._read_env_var", return_value="LOW"):
            self.assertEqual(get_gemini_thinking_level(), "low")
        with patch("app.config._read_env_var", return_value="invalid_val"):
            self.assertEqual(get_gemini_thinking_level(), "minimal")

        # Gemini 3+ uses thinking_level; legacy 2.5 maps to thinking_budget
        cfg_35 = _build_gemini_thinking_config("gemini-3.5-flash-lite", "minimal")
        self.assertEqual(cfg_35.thinking_level, genai_types.ThinkingLevel.MINIMAL)
        cfg_25 = _build_gemini_thinking_config("gemini-2.5-flash", "minimal")
        self.assertEqual(cfg_25.thinking_budget, 0)

        captured_configs = []

        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                captured_configs.append((model, config))
                return SimpleNamespace(text="<TITLE>T</TITLE><TRANSLATION>OK</TRANSLATION>")

        class _FakeClient:
            def __init__(self, **kwargs):
                self.models = _FakeModels()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with (
            patch("app.translator.genai.Client", _FakeClient),
            patch("app.translator.get_gemini_thinking_level", return_value="minimal"),
        ):
            out = _call_gemini(
                api_key="fake-key",
                model="gemini-3.5-flash-lite",
                system_prompt="sys",
                user_prompt="usr",
            )
        self.assertIn("<TRANSLATION>OK</TRANSLATION>", out)
        self.assertEqual(len(captured_configs), 1)
        self.assertEqual(
            captured_configs[0][1].thinking_config.thinking_level,
            genai_types.ThinkingLevel.MINIMAL,
        )

    def test_text_translation_endpoint_limits_chunking_and_ui(self):
        client = TestClient(app)

        # /api/defaults includes configurable text_max_words
        defaults_res = client.get("/api/defaults")
        self.assertEqual(defaults_res.status_code, 200)
        self.assertGreater(defaults_res.json()["text_max_words"], 0)

        # Served HTML contains both tabs and text translation controls
        html_res = client.get("/")
        self.assertEqual(html_res.status_code, 200)
        for token in (
            "tabBtnFile",
            "tabBtnText",
            "textSourceInput",
            "textLiveCounter",
            "textCopyBtn",
            "textDownloadBtn",
            "elapsedTime",
            "textElapsedTime",
        ):
            self.assertIn(token, html_res.text)

        # Empty text rejected
        empty_res = client.post("/api/translate-text", json={"text": "   \n "})
        self.assertEqual(empty_res.status_code, 400)

        # Exceeding configurable max word / CJK limit rejected cleanly
        with patch("app.main.get_text_translation_max_words", return_value=10):
            too_long_en = client.post(
                "/api/translate-text",
                json={"text": "One two three four five six seven eight nine ten eleven twelve."},
            )
            self.assertEqual(too_long_en.status_code, 400)
            self.assertIn("Dịch File Truyện", too_long_en.json()["detail"])

            too_long_zh = client.post(
                "/api/translate-text",
                json={"text": "林风站在古刹门前望着天边晚霞沉思许久"},
            )
            self.assertEqual(too_long_zh.status_code, 400)

        # Valid translation auto-detects zh, chunks if needed, preserves glossary across chunks, and skips DB
        chunk_calls = []

        def _fake_translate_chunk(**kwargs):
            chunk_calls.append(kwargs)
            idx = len(chunk_calls)
            return TranslationChunkResult(
                translated_title=kwargs["title"],
                translated_text=f"Bản dịch đoạn {idx} mượt mà chuẩn văn học.",
                footnotes_text=f"- Thuật ngữ {idx}: giải thích",
                glossary_updates={"characters": {f"Char{idx}": f"Nhân vật {idx}"}},
                retries_used=0,
            )

        with temp_job_env("no_db_write.db", with_worker=False) as (temp_storage, _):
            long_zh_para_1 = "林风站在山门前望着远方。" * 10
            long_zh_para_2 = "云雾缭绕着古老的仙山。" * 10
            zh_text = f"{long_zh_para_1}\n\n{long_zh_para_2}"

            with (
                patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-3.5-flash-lite", "")),
                patch("app.main.get_env_api_key", return_value="fake-key"),
                patch("app.translator.get_max_chunk_chars", return_value=150),
                patch("app.translator.translate_chunk_with_retry", side_effect=_fake_translate_chunk),
            ):
                res = client.post(
                    "/api/translate-text",
                    json={
                        "text": zh_text,
                        "source_lang": "auto",
                        "genre": "tien_hiep",
                        "include_footnotes": True,
                    },
                )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["detected_source_lang"], "zh")
            self.assertGreaterEqual(body["chunks_used"], 2)
            self.assertIsInstance(body["elapsed_seconds"], (int, float))
            self.assertGreaterEqual(body["elapsed_seconds"], 0)
            self.assertIn("Bản dịch đoạn 1", body["translated_text"])
            self.assertIn("Bản dịch đoạn 2", body["translated_text"])
            self.assertIn("Thuật ngữ 1", body["footnotes_text"])
            self.assertIn("Char1", chunk_calls[1]["glossary"]["characters"])
            self.assertEqual(temp_storage.list_jobs(), [])

    def test_custom_notes_persistence_reset_and_glossary_locking(self):
        # 1. merge_glossary never evicts (>60 entries) and never overwrites first-seen canonical keys
        glossary = {"characters": {}, "terms": {}}
        glossary = merge_glossary(glossary, {"characters": {"Ch1Char": "Nhân Vật Chương 1"}, "terms": {"灵气": "Linh khí"}})
        for i in range(1, 85):
            glossary = merge_glossary(glossary, {"characters": {f"ExtraChar{i}": f"Nhân Vật {i}"}})
        # Attempt conflicting overwrites (same key and different case)
        glossary = merge_glossary(
            glossary,
            {"characters": {"ch1char": "Tên Khác Bị Đổi", "Ch1Char": "Tên Sai"}, "terms": {"灵气": "Khí Linh Sai"}},
        )
        self.assertEqual(len(glossary["characters"]), 85)
        self.assertEqual(glossary["characters"]["Ch1Char"], "Nhân Vật Chương 1")
        self.assertNotIn("ch1char", glossary["characters"])
        self.assertEqual(glossary["terms"]["灵气"], "Linh khí")

        # 2. _format_glossary retrieves Ch1Char when it reappears in source_chunk even after 84 newer entries
        formatted = _format_glossary(glossary, source_chunk="Tại chương 800, Ch1Char bất ngờ tái xuất.")
        self.assertIn("Ch1Char: Nhân Vật Chương 1", formatted)

        # 3. End-to-end UI + File job persistence (including reset preservation) + Text tab prompt injection
        client = TestClient(app)
        html_res = client.get("/")
        self.assertEqual(html_res.status_code, 200)
        for elem_id in ("fileNotesDetails", "fileCustomNotesInput", "textNotesDetails", "textCustomNotesInput"):
            self.assertIn(elem_id, html_res.text)

        novel_txt = (
            "Chương 1: Khởi đầu\n\n"
            + ("Lâm Phong cùng Arthur bước vào thành cổ dưới ánh trăng bạc. " * 12)
        ).encode("utf-8")
        notes_val = "Arthur = Arthur (giữ nguyên tên)\nGọi sư phụ là Sư tôn."

        with temp_job_env("notes.db") as (temp_storage, _):
            captured_prompts = []

            def _fake_call_gemini(**kwargs):
                captured_prompts.append(kwargs["user_prompt"])
                return (
                    "<TITLE>Chương 1: Khởi đầu</TITLE>"
                    "<TRANSLATION>" + ("Bản dịch chuẩn tên Arthur theo quy tắc Sư tôn. " * 15) + "</TRANSLATION>"
                    "<FOOTNOTES></FOOTNOTES>"
                    '<GLOSSARY_JSON>{"characters": {"Arthur": "Arthur"}}</GLOSSARY_JSON>'
                )

            with (
                patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-3.5-flash-lite", "")),
                patch("app.main.get_env_api_key", return_value="fake-key"),
                patch("app.translator._call_gemini", side_effect=_fake_call_gemini),
            ):
                r_ins = client.post(
                    "/api/inspect",
                    files={"file": ("notes_novel.txt", io.BytesIO(novel_txt), "text/plain")},
                )
                job_id = r_ins.json()["job_id"]

                r_start = client.post(
                    f"/api/jobs/{job_id}/start",
                    json={"genre": "kiem_hiep", "include_footnotes": True, "target_units": 1, "custom_notes": notes_val},
                )
                self.assertEqual(r_start.status_code, 200)

                st = wait_for_job_done(client, job_id, max_polls=40, interval=0.05)
                self.assertEqual(st["job"]["status"], "completed")
                self.assertEqual(st["job"]["custom_notes"], notes_val)
                self.assertTrue(captured_prompts and notes_val in captured_prompts[0])

                # Re-upload returns saved custom_notes
                r_resume = client.post(
                    "/api/inspect",
                    files={"file": ("notes_novel.txt", io.BytesIO(novel_txt), "text/plain")},
                )
                self.assertEqual(r_resume.json()["custom_notes"], notes_val)

                # Reset clears AI auto-glossary & progress, but preserves user custom_notes
                r_reset = client.post(f"/api/jobs/{job_id}/reset")
                self.assertEqual(r_reset.status_code, 200)
                after_reset = temp_storage.get_job(job_id)
                self.assertEqual(after_reset["glossary"], {"characters": {}, "terms": {}} if after_reset["glossary"] != {} else {})
                self.assertEqual(after_reset["custom_notes"], notes_val)

                # Text translation tab also injects custom_notes
                r_text = client.post(
                    "/api/translate-text",
                    json={"text": "Arthur enters the hall.", "source_lang": "en", "custom_notes": notes_val},
                )
                self.assertEqual(r_text.status_code, 200)
                self.assertIn(notes_val, captured_prompts[-1])

    def test_book_title_and_author_translation_and_reset(self):
        # 1. Direct unit test of translate_book_metadata (including zh CJK validation)
        with patch(
            "app.translator._call_gemini",
            side_effect=[
                "<BOOK_TITLE>Quỷ Bí Chi Chủ</BOOK_TITLE>\n<AUTHOR>Ái Tiềm Thủy Đích Ô Tặc</AUTHOR>",
                "<BOOK_TITLE>Chúa Tể Những Chiếc Nhẫn</BOOK_TITLE>\n<AUTHOR>J.R.R. Tolkien</AUTHOR>",
            ],
        ):
            t_zh, a_zh = translate_book_metadata(
                provider="gemini",
                model="gemini-3.5-flash-lite",
                base_url="",
                api_key="fake-key",
                title="诡秘之主",
                author="爱潜水的乌贼",
                source_lang="zh",
                genre="huyen_huyen",
            )
            self.assertEqual(t_zh, "Quỷ Bí Chi Chủ")
            self.assertEqual(a_zh, "Ái Tiềm Thủy Đích Ô Tặc")

            t_en, a_en = translate_book_metadata(
                provider="gemini",
                model="gemini-3.5-flash-lite",
                base_url="",
                api_key="fake-key",
                title="The Lord of the Rings",
                author="J.R.R. Tolkien",
                source_lang="en",
                genre="fantasy",
            )
            self.assertEqual(t_en, "Chúa Tể Những Chiếc Nhẫn")
            self.assertEqual(a_en, "J.R.R. Tolkien")

        # 2. End-to-end worker flow: book title & author translated once, used in exports/history, restored on reset
        client = TestClient(app)
        with temp_job_env("book_title.db") as (temp_storage, _):
            doc = ParsedDocument(
                title="诡秘之主",
                author="爱潜水的乌贼",
                toc_chapters=[],
                full_text=(
                    "第一章 绯红\n\n"
                    + ("克莱恩睁开眼睛，看着房间里朦胧的绯红月光。" * 8)
                    + "\n\n第二章 情况\n\n"
                    + ("周明瑞摸了摸额头，感到一阵剧烈的头痛。" * 8)
                ),
                source_format="epub",
            )
            split_res = split_novel(doc, max_chunk_chars=5000)
            temp_storage.create_job(
                job_id="zhbook1",
                filename="guimi.epub",
                parsed=doc,
                split_result=split_res,
                target_units=1,
                provider="gemini",
                model="gemini-3.5-flash-lite",
                base_url="",
                genre="huyen_huyen",
                include_footnotes=False,
                source_lang="zh",
            )

            meta_calls = []

            def _fake_meta(**kwargs):
                meta_calls.append(kwargs["title"])
                return "Quỷ Bí Chi Chủ", "Ái Tiềm Thủy Đích Ô Tặc"

            def _fake_chunk(**kwargs):
                return TranslationChunkResult(
                    translated_title="Chương 1: Phi Hồng" if "第一章" in kwargs["title"] else "Chương 2: Tình Huống",
                    translated_text="Klein mở mắt nhìn ánh trăng đỏ thẫm ngoài cửa sổ. " * 12,
                    footnotes_text="",
                    glossary_updates={"characters": {}, "terms": {}},
                    retries_used=0,
                )

            with (
                patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-3.5-flash-lite", "")),
                patch("app.main.get_env_api_key", return_value="fake-key"),
                patch("app.worker.translate_book_metadata", side_effect=_fake_meta),
                patch("app.worker.translate_chunk_with_retry", side_effect=_fake_chunk),
            ):
                r1 = client.post(
                    "/api/jobs/zhbook1/start",
                    json={"source_lang": "zh", "genre": "tien_hiep", "include_footnotes": False, "target_units": 1},
                )
                self.assertEqual(r1.status_code, 200)
                st = wait_for_job_done(client, "zhbook1", max_polls=40, interval=0.05)
                self.assertEqual(st["job"]["status"], "completed")
                self.assertEqual(st["job"]["title"], "Quỷ Bí Chi Chủ")
                self.assertEqual(st["job"]["original_title"], "诡秘之主")
                self.assertEqual(st["job"]["author"], "Ái Tiềm Thủy Đích Ô Tặc")
                self.assertTrue(st["job"]["title_translated"])
                self.assertEqual(len(meta_calls), 1)

                # Recent list and exported TXT use the translated book title
                history = client.get("/api/jobs").json()["jobs"]
                self.assertEqual(history[0]["title"], "Quỷ Bí Chi Chủ")
                exp = client.get("/api/jobs/zhbook1/export/txt")
                self.assertEqual(exp.status_code, 200)
                self.assertIn("Quỷ Bí Chi Chủ", exp.text)
                self.assertIn("Ái Tiềm Thủy Đích Ô Tặc", exp.text)
                self.assertIn("Quỷ Bí Chi Chủ.txt", unquote(exp.headers.get("content-disposition", "")))

                # Resuming target_units=2 must NOT re-translate metadata since title_translated=True
                r2 = client.post(
                    "/api/jobs/zhbook1/start",
                    json={"source_lang": "zh", "genre": "tien_hiep", "include_footnotes": False, "target_units": 2},
                )
                self.assertEqual(r2.status_code, 200)
                wait_for_job_done(
                    client,
                    "zhbook1",
                    max_polls=40,
                    interval=0.05,
                    extra_stop=lambda s: s["job"]["completed_units"] == 2 and s["job"]["status"] == "completed",
                )
                self.assertEqual(len(meta_calls), 1)

                # Reset restores original_title & title_translated=False so next run re-translates it
                client.post("/api/jobs/zhbook1/reset")
                after_reset = temp_storage.get_job("zhbook1")
                self.assertEqual(after_reset["title"], "诡秘之主")
                self.assertFalse(after_reset["title_translated"])

    def test_prompt_token_optimization_and_conditional_schemas(self):
        lit = LiteraryLLMProfile()
        # 1. System prompts are concise & deduplicated across all 3 source languages
        for lang in ("vi_convert", "zh", "en"):
            sys_p = lit.build_system_prompt("tien_hiep", True, source_lang=lang)
            self.assertLess(len(sys_p), 1400)
        self.assertIn("TIẾNG TRUNG GỐC", lit.build_system_prompt("auto", True, source_lang="zh"))
        self.assertIn("TIẾNG ANH", lit.build_system_prompt("auto", True, source_lang="en"))

        # 2. Plain-text output mode when neither title, footnotes, nor glossary is needed
        plain_payload = lit.build_chunk_prompt(
            genre="auto",
            include_footnotes=False,
            title="Văn bản",
            source_chunk="Hắn đích thực là một cao thủ.",
            glossary_text="",
            source_lang="vi_convert",
            include_title=False,
            include_glossary=False,
        )
        self.assertIsNotNone(plain_payload.system_prompt)
        for tag in ("<TITLE>", "<TRANSLATION>", "<FOOTNOTES>", "<GLOSSARY_JSON>"):
            self.assertNotIn(tag, plain_payload.system_prompt)
        self.assertNotIn("Chưa có thuật ngữ", plain_payload.user_prompt)

        # Title-only vs chapter+author title prompts omit <AUTHOR> when empty
        title_no_author = lit.build_title_prompt(title="第一章", author="", source_lang="zh", genre="auto")
        self.assertNotIn("<AUTHOR>", title_no_author.system_prompt)
        title_with_author = lit.build_title_prompt(title="诡秘之主", author="爱潜水的乌贼", source_lang="zh", genre="huyen_huyen")
        self.assertIn("<AUTHOR>", title_with_author.system_prompt)

        # 3. _format_glossary returns empty string when empty & caps unmatched recent entries while keeping matches
        self.assertEqual(_format_glossary({"characters": {}, "terms": {}}, "abc"), "")
        big_glossary = {
            "characters": {"MatchedHero": "Anh Hùng", **{f"Other{i}": f"Khác {i}" for i in range(1, 30)}},
            "terms": {"MatchedTerm": "Thuật Ngữ", **{f"Term{i}": f"T{i}" for i in range(1, 20)}},
        }
        formatted = _format_glossary(big_glossary, source_chunk="MatchedHero dùng MatchedTerm.")
        self.assertIn("MatchedHero: Anh Hùng", formatted)
        self.assertIn("MatchedTerm: Thuật Ngữ", formatted)
        # Only 6 unmatched chars + 4 unmatched terms added
        self.assertNotIn("Other10:", formatted)
        self.assertNotIn("Term5:", formatted)

        # 4. CompactLocalLLMProfile filters Key=Value notes per chunk & keeps freeform rules
        notes = "林风 = Lâm Phong\n无关人物 = Vô Quan\nGiữ văn phong cổ trang."
        filtered = filter_custom_notes_for_text(notes, "林风 bước vào điện.", "zh")
        self.assertIn("林风 = Lâm Phong", filtered)
        self.assertNotIn("无关人物", filtered)
        self.assertIn("Giữ văn phong cổ trang.", filtered)
        comp = CompactLocalLLMProfile()
        comp_payload = comp.build_chunk_prompt(
            genre="auto",
            include_footnotes=False,
            title="Ch1",
            source_chunk="林风 bước vào.",
            glossary_text="",
            source_lang="zh",
            custom_notes=notes,
            previous_tail="X" * 500,
        )
        self.assertNotIn("无关人物", comp_payload.user_prompt)
        self.assertIn("X" * 180, comp_payload.user_prompt)
        self.assertNotIn("X" * 200, comp_payload.user_prompt)

        # 5. translate_text disables TITLE on all chunks & GLOSSARY_JSON on single-chunk/final-chunk
        captured_system_prompts = []

        def _fake_gemini(**kwargs):
            captured_system_prompts.append(kwargs["system_prompt"])
            if "<TRANSLATION>" in kwargs["system_prompt"]:
                return (
                    "<TRANSLATION>"
                    + ("Đây là bản dịch mượt mà đầy đủ ngữ nghĩa. " * 10)
                    + '</TRANSLATION><GLOSSARY_JSON>{"characters": {"A": "A"}, "terms": {}}</GLOSSARY_JSON>'
                )
            return "Đây là bản dịch mượt mà đầy đủ ngữ nghĩa. " * 10

        with patch("app.translator._call_gemini", side_effect=_fake_gemini):
            res_single = translate_text(
                text="Hắn đích thực là cao thủ đệ nhất thiên hạ trong chốn giang hồ.",
                provider="gemini",
                model="gemini-2.5-flash",
                base_url="",
                api_key="fake-key",
                source_lang="vi_convert",
                include_footnotes=False,
                prompt_profile="literary_llm",
            )
            self.assertIn("Đây là bản dịch mượt mà", res_single["translated_text"])
            self.assertNotIn("<TITLE>", captured_system_prompts[-1])
            self.assertNotIn("<GLOSSARY_JSON>", captured_system_prompts[-1])
            self.assertNotIn("<TRANSLATION>", captured_system_prompts[-1])

        # 6. _should_translate_chapter_title skips bare numbering headers & preserves real chapter titles
        self.assertFalse(_should_translate_chapter_title("Chương 12", "vi_convert"))
        self.assertFalse(_should_translate_chapter_title("Chapter 3", "en"))
        self.assertFalse(_should_translate_chapter_title("Chương 1", "zh"))
        self.assertTrue(_should_translate_chapter_title("Chương 1: Phong ba", "vi_convert"))
        self.assertTrue(_should_translate_chapter_title("第一章 初入山门", "zh"))
        self.assertTrue(_should_translate_chapter_title("Chapter 1: Dawn", "en"))
