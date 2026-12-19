from __future__ import annotations

import json
import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from tests.helpers import (
    FakeOllamaClient,
    FakeOllamaStreamResponse,
    make_ndjson_lines,
    temp_job_env,
    wait_for_job_done,
)

from app.config import get_max_chunk_chars, get_model_presets
from app.main import app
from app.models import ParsedDocument
from app.prompt_profiles import (
    CompactLocalLLMProfile,
    HunyuanMTProfile,
    LiteraryLLMProfile,
    ParsedChunk,
    PromptPayload,
    PromptProfile,
    filter_custom_notes_for_text,
    get_prompt_profile,
    parse_terminology_pairs,
    register_prompt_profile,
)
from app.splitter import split_long_chapter_for_llm, split_novel
from app.translator import (
    OllamaTimeoutError,
    SpeedTracker,
    _call_gemini,
    _call_ollama_native,
    _call_openai_compatible,
    _is_non_retryable_error,
    _reset_ollama_sticky_ctx,
    detect_source_language,
    track_translation_speed,
    translate_chunk_with_retry,
    validate_chunk_translation,
)
from app.worker import (
    _should_translate_chapter_title,
    _translate_bare_structural_title,
    _zh_numeral_to_int,
)


class OllamaAndPresetsTests(unittest.TestCase):
    def test_model_presets_and_prompt_profiles_scalability(self):
        # 0. Short Chinese & English snippets detect accurately (not misclassified as vi_convert)
        self.assertEqual(detect_source_language(["隗辛看到這兩段信息訝異地挑起眉毛。"]), "zh")
        self.assertEqual(detect_source_language(["Hello world!"]), "en")
        self.assertEqual(
            parse_terminology_pairs("隗辛 = Ngỗi Tân\n林风＝Lâm Phong\n叶青：Diệp Thanh\nnhân vật chính là Ngỗi Tân"),
            [("隗辛", "Ngỗi Tân"), ("林风", "Lâm Phong"), ("叶青", "Diệp Thanh")],
        )

        # 1. Verify HunyuanMTProfile strict user-only templates + terminology filtering
        hy_profile = HunyuanMTProfile()
        notes = "林风 = Lâm Phong (nam chính, xưng Ta - Ngươi)\n无关角色 = Nhân Vật Khác\nGiữ văn phong cổ trang"
        p_zh_no_match = hy_profile.build_chunk_prompt(
            genre="tien_hiep",
            include_footnotes=True,
            title="Ch1",
            source_chunk="云雾缭绕着山谷。",
            glossary_text="",
            source_lang="zh",
            custom_notes=notes,
        )
        self.assertIsNone(p_zh_no_match.system_prompt)
        self.assertTrue(p_zh_no_match.user_prompt.startswith("将以下文本翻译为越南语"))
        self.assertNotIn("参考下面的翻译", p_zh_no_match.user_prompt)

        p_zh_match = hy_profile.build_chunk_prompt(
            genre="tien_hiep",
            include_footnotes=True,
            title="Ch1",
            source_chunk="林风缓缓走入山门。",
            glossary_text="",
            source_lang="zh",
            custom_notes=notes,
        )
        self.assertIsNone(p_zh_match.system_prompt)
        self.assertIn("参考下面的翻译：\n林风 翻译成 Lâm Phong\n将以下文本翻译为越南语", p_zh_match.user_prompt)
        self.assertNotIn("无关角色", p_zh_match.user_prompt)
        self.assertNotIn("Giữ văn phong", p_zh_match.user_prompt)

        p_en = hy_profile.build_chunk_prompt(
            genre="auto",
            include_footnotes=False,
            title="Ch1",
            source_chunk="Arthur stepped into the courtyard.",
            glossary_text="",
            source_lang="en",
        )
        self.assertIsNone(p_en.system_prompt)
        self.assertTrue(p_en.user_prompt.startswith("Translate the following segment into Vietnamese"))

        # 2. Verify CompactLocalLLMProfile (gemma3:4b) & LiteraryLLMProfile + custom profile registration
        compact_profile = CompactLocalLLMProfile()
        p_compact = compact_profile.build_chunk_prompt(
            genre="kiem_hiep",
            include_footnotes=False,
            title="Ch1",
            source_chunk="Hắn đích thực là một vị cao nhân.",
            glossary_text="",
            source_lang="vi_convert",
            custom_notes="nhân vật chính là Ngỗi Tân",
        )
        self.assertIsNotNone(p_compact.system_prompt)
        self.assertLess(len(p_compact.system_prompt), 450)
        self.assertIn("Quy tắc tên riêng", p_compact.system_prompt)
        self.assertIn("BẮT BUỘC giữ đúng", p_compact.user_prompt)
        self.assertIn("Văn bản cần dịch:", p_compact.user_prompt)
        self.assertNotIn("<TRANSLATION>", p_compact.system_prompt)
        self.assertNotIn("<GLOSSARY_JSON>", p_compact.system_prompt)
        self.assertIn("nhân vật chính là Ngỗi Tân", p_compact.user_prompt)

        lit_profile = LiteraryLLMProfile()
        parsed_qwen = lit_profile.parse_chunk_response(
            "<think>internal reasoning</think>\n<TITLE>Chương 1</TITLE><TRANSLATION>Nội dung chuẩn.</TRANSLATION>",
            fallback_title="Fallback",
            include_footnotes=True,
        )
        self.assertEqual(parsed_qwen.translated_title, "Chương 1")
        self.assertEqual(parsed_qwen.translated_text, "Nội dung chuẩn.")

        class _DummyCustomProfile(PromptProfile):
            name = "dummy_test_profile"

            def build_chunk_prompt(self, **kwargs):
                return PromptPayload(system_prompt=None, user_prompt=kwargs["source_chunk"])

            def parse_chunk_response(self, raw, *, fallback_title, include_footnotes):
                return ParsedChunk(fallback_title, raw, "", {"characters": {}, "terms": {}})

            def build_title_prompt(self, **kwargs):
                return PromptPayload(system_prompt=None, user_prompt=kwargs["title"])

            def parse_title_response(self, raw, *, fallback_title, fallback_author):
                return raw, fallback_author

        register_prompt_profile(_DummyCustomProfile())
        self.assertIsInstance(get_prompt_profile("dummy_test_profile"), _DummyCustomProfile)

        # 3. API defaults & HTML UI expose models cleanly without leaking keys/URLs
        client = TestClient(app)
        defaults_res = client.get("/api/defaults")
        self.assertEqual(defaults_res.status_code, 200)
        models = defaults_res.json()["models"]
        self.assertEqual(
            [m["id"] for m in models],
            ["default", "gemma4_e2b", "gemma4_e4b", "gemma4_e4b_llamacpp", "hy_mt_1_5"],
        )
        for m in models:
            self.assertNotIn("base_url", m)
            self.assertNotIn("api_key", m)
        html_res = client.get("/")
        self.assertIn("modelPresetSelect", html_res.text)
        self.assertIn("textModelPresetSelect", html_res.text)
        self.assertIn("fileNotesFormatWarning", html_res.text)
        self.assertIn("textNotesFormatWarning", html_res.text)

        # 4. Block vi_convert on hy_mt_1_5 while allowing gemma4_e2b on vi_convert
        blocked_text = client.post(
            "/api/translate-text",
            json={
                "model_preset": "hy_mt_1_5",
                "source_lang": "vi_convert",
                "text": "Hắn đích thực là một vị cao nhân từ Trung Nguyên tới.",
            },
        )
        self.assertEqual(blocked_text.status_code, 400)
        self.assertIn("Gemma 4", blocked_text.json()["detail"])

        # 5. Gemma 4 & Hunyuan MT 1.5 (1.8B) use native Ollama /api/chat streaming with options & prompts
        captured_calls = []

        def _ollama_handler(method, url, body, client_obj, **kwargs):
            captured_calls.append({"method": method, "url": url, "timeout": client_obj.timeout, **body})
            model_name = body["model"]
            user_msg = body["messages"][-1]["content"]
            if "HY-MT" in model_name:
                if "林风缓缓" in user_msg:
                    out = "Lâm Phong chậm rãi bước vào sơn môn. " * 6
                elif "隗辛看到" in user_msg:
                    out = "Ngỗi Tân thấy hai đoạn tin tức này bèn kinh ngạc nhướng mày."
                else:
                    out = "Thần Đạo Chí Tôn"
            elif "gemma" in model_name.lower():
                out = "Bản dịch: " + ("Hắn quả thực là bậc cao nhân Trung Nguyên. " * 4)
            else:
                out = (
                    "<think>thinking...</think>"
                    "<TITLE>Chương 1: Khởi Đầu</TITLE>"
                    "<TRANSLATION>" + ("Hắn quả thực là bậc cao nhân Trung Nguyên. " * 6) + "</TRANSLATION>"
                    "<FOOTNOTES></FOOTNOTES>"
                    '<GLOSSARY_JSON>{"characters": {}, "terms": {}}</GLOSSARY_JSON>'
                )
            return FakeOllamaStreamResponse(make_ndjson_lines(out))

        with patch("app.translator.httpx.Client", lambda **kw: FakeOllamaClient(_ollama_handler, **kw)):
            gemma_res = client.post(
                "/api/translate-text",
                json={
                    "model_preset": "gemma4_e2b",
                    "source_lang": "vi_convert",
                    "text": "Hắn đích thực là một vị cao nhân từ Trung Nguyên tới.",
                },
            )
            self.assertEqual(gemma_res.status_code, 200)
            self.assertIn("Hắn quả thực", gemma_res.json()["translated_text"])
            self.assertNotIn("Bản dịch:", gemma_res.json()["translated_text"])
            gemma_call = captured_calls[-1]
            self.assertEqual(gemma_call["url"], "http://localhost:11434/api/chat")
            self.assertTrue(gemma_call["stream"])
            self.assertEqual(gemma_call["keep_alive"], "10m")
            self.assertEqual(gemma_call["model"], "gemma4:e2b")
            self.assertIs(gemma_call.get("think"), False)
            self.assertEqual(gemma_call["options"]["temperature"], 0.15)
            self.assertEqual(gemma_call["options"]["top_p"], 0.6)
            self.assertEqual(gemma_call["options"]["top_k"], 20)
            self.assertEqual(gemma_call["options"]["repeat_penalty"], 1.08)
            self.assertEqual(gemma_call["options"]["seed"], 42)
            self.assertGreaterEqual(gemma_call["options"]["num_ctx"], 2048)
            self.assertGreaterEqual(gemma_call["options"]["num_predict"], 256)
            self.assertNotIn("num_thread", gemma_call["options"])
            self.assertEqual(len(gemma_call["messages"]), 2)
            self.assertNotIn("<GLOSSARY_JSON>", gemma_call["messages"][0]["content"])
            self.assertLess(len(gemma_call["messages"][0]["content"]), 450)

            with patch.dict(
                os.environ,
                {
                    "OLLAMA_NUM_THREADS": "6",
                    "OLLAMA_TEMPERATURE": "0.0",
                    "OLLAMA_TOP_K": "10",
                    "OLLAMA_SEED": "99",
                },
            ):
                hy_env_res = client.post(
                    "/api/translate-text",
                    json={
                        "model_preset": "hy_mt_1_5",
                        "source_lang": "zh",
                        "text": "林风缓缓走入山门。",
                        "custom_notes": "林风 = Lâm Phong (nam chính)",
                    },
                )
            self.assertEqual(hy_env_res.status_code, 200)
            self.assertIn("Lâm Phong", hy_env_res.json()["translated_text"])
            hy_env_call = captured_calls[-1]
            self.assertEqual(hy_env_call["model"], "demonbyron/HY-MT1.5-1.8B")
            self.assertEqual(len(hy_env_call["messages"]), 1)
            self.assertEqual(hy_env_call["options"]["temperature"], 0.0)
            self.assertEqual(hy_env_call["options"]["top_p"], 0.6)
            self.assertEqual(hy_env_call["options"]["top_k"], 10)
            self.assertEqual(hy_env_call["options"]["seed"], 99)
            self.assertEqual(hy_env_call["options"]["num_thread"], 6)

            with patch.dict(os.environ, {"OLLAMA_SEED": "-1"}):
                hy_text_res = client.post(
                    "/api/translate-text",
                    json={
                        "model_preset": "hy_mt_1_5",
                        "source_lang": "zh",
                        "text": "林风缓缓走入山门。",
                        "custom_notes": "林风 = Lâm Phong (nam chính)",
                    },
                )
            self.assertEqual(hy_text_res.status_code, 200)
            self.assertIn("Lâm Phong", hy_text_res.json()["translated_text"])
            hy_call = captured_calls[-1]
            self.assertEqual(len(hy_call["messages"]), 1)
            self.assertEqual(hy_call["messages"][0]["role"], "user")
            self.assertIn("林风 翻译成 Lâm Phong", hy_call["messages"][0]["content"])
            self.assertEqual(hy_call["options"]["temperature"], 0.15)
            self.assertEqual(hy_call["options"]["top_p"], 0.6)
            self.assertEqual(hy_call["options"]["repeat_penalty"], 1.08)
            self.assertNotIn("seed", hy_call["options"])

            # Short Chinese snippet with source_lang="auto" and Hunyuan terminology pair succeeds cleanly
            short_zh_res = client.post(
                "/api/translate-text",
                json={
                    "model_preset": "hy_mt_1_5",
                    "source_lang": "auto",
                    "text": "隗辛看到這兩段信息訝異地挑起眉毛。",
                    "custom_notes": "隗辛 = Ngỗi Tân",
                },
            )
            self.assertEqual(short_zh_res.status_code, 200)
            self.assertEqual(short_zh_res.json()["detected_source_lang"], "zh")
            self.assertIn("Ngỗi Tân", short_zh_res.json()["translated_text"])
            self.assertIn("隗辛 翻译成 Ngỗi Tân", captured_calls[-1]["messages"][0]["content"])

        # 6. File job with Hunyuan MT 1.5 blocks convert on start, succeeds on zh translating book title + chapter title + body
        with temp_job_env("hy_file.db") as (temp_storage, _):
            doc = ParsedDocument(
                title="神道至尊",
                author="风轻扬",
                toc_chapters=[],
                full_text="第一章 初入山门\n\n" + ("林风缓缓走入山门，心中感慨万千。" * 6),
                source_format="txt",
            )
            split_res = split_novel(doc, max_chunk_chars=1000)
            temp_storage.create_job(
                job_id="hybook1",
                filename="hy.txt",
                parsed=doc,
                split_result=split_res,
                target_units=1,
                provider="gemini",
                model="gemini-3.5-flash-lite",
                base_url="",
                genre="auto",
                include_footnotes=False,
                source_lang="vi_convert",
            )

            with patch("app.translator.httpx.Client", lambda **kw: FakeOllamaClient(_ollama_handler, **kw)):
                bad_start = client.post(
                    "/api/jobs/hybook1/start",
                    json={"model_preset": "hy_mt_1_5", "source_lang": "vi_convert", "target_units": 1},
                )
                self.assertEqual(bad_start.status_code, 400)

                ok_start = client.post(
                    "/api/jobs/hybook1/start",
                    json={
                        "model_preset": "hy_mt_1_5",
                        "source_lang": "zh",
                        "target_units": 1,
                        "custom_notes": "林风 = Lâm Phong",
                    },
                )
                self.assertEqual(ok_start.status_code, 200)
                st = wait_for_job_done(client, "hybook1", max_polls=40, interval=0.05)

                self.assertEqual(st["job"]["status"], "completed")
                self.assertEqual(st["job"]["model_preset"], "hy_mt_1_5")
                self.assertTrue(st["job"]["title_translated"])
                self.assertNotIn("神道至尊", st["job"]["title"])

        # 7. Ollama connection refused & timeout errors are non-retryable and friendly
        self.assertTrue(_is_non_retryable_error(RuntimeError("Không kết nối được tới Ollama tại http://localhost:11434/v1")))
        self.assertTrue(_is_non_retryable_error(RuntimeError("Ollama mất quá nhiều thời gian cho 'hy-mt1.5-7b'")))

    def test_ollama_native_timeout_streaming_and_cancelation(self):
        # 1. Verify CPU-friendly default chunk sizes and OLLAMA_CHUNK_SCALE=2.0 for GPU users
        presets_default = {p["id"]: p for p in get_model_presets(("gemini", "gemini-2.5-flash", ""))}
        self.assertNotIn("hy_mt_1_5_7b", presets_default)
        self.assertEqual(get_max_chunk_chars("zh", presets_default["hy_mt_1_5"]), 800)
        self.assertEqual(get_max_chunk_chars("en", presets_default["hy_mt_1_5"]), 1000)
        self.assertEqual(get_max_chunk_chars("zh", presets_default["gemma4_e2b"]), 1000)
        self.assertEqual(get_max_chunk_chars("vi_convert", presets_default["gemma4_e2b"]), 1500)

        with patch.dict(os.environ, {"OLLAMA_CHUNK_SCALE": "2.0"}):
            presets_gpu = {p["id"]: p for p in get_model_presets(("gemini", "gemini-2.5-flash", ""))}
            self.assertEqual(get_max_chunk_chars("zh", presets_gpu["hy_mt_1_5"]), 1600)
            self.assertEqual(get_max_chunk_chars("en", presets_gpu["hy_mt_1_5"]), 2000)
            self.assertEqual(get_max_chunk_chars("zh", presets_gpu["gemma4_e2b"]), 2000)
            self.assertEqual(get_max_chunk_chars("vi_convert", presets_gpu["gemma4_e2b"]), 3000)

        # 2. httpx.ReadTimeout fails fast with 0 retries (1 call only, never 6)
        timeout_attempts = 0

        def _timeout_stream(method, url, body, client_obj, **kwargs):
            nonlocal timeout_attempts
            timeout_attempts += 1
            raise httpx.ReadTimeout("timed out")

        with patch("app.translator.httpx.Client", lambda **kw: FakeOllamaClient(_timeout_stream, **kw)):
            with self.assertRaises(OllamaTimeoutError):
                _call_ollama_native(
                    base_url="http://localhost:11434/v1",
                    model="demonbyron/HY-MT1.5-7B:latest",
                    system_prompt=None,
                    user_prompt="将以下文本翻译为越南语：\n测试",
                    source_chunk="测试",
                    source_lang="zh",
                )

            timeout_attempts = 0
            with self.assertRaises(RuntimeError) as ctx:
                translate_chunk_with_retry(
                    provider="openai_compatible",
                    model="demonbyron/HY-MT1.5-7B:latest",
                    base_url="http://localhost:11434/v1",
                    api_key="ollama",
                    genre="auto",
                    include_footnotes=False,
                    title="Ch1",
                    source_chunk="林风缓缓走入山门。",
                    glossary={},
                    source_lang="zh",
                    prompt_profile="hunyuan_mt",
                )
            self.assertEqual(timeout_attempts, 1)
            self.assertIn("OllamaTimeoutError", str(ctx.exception))

        # 3. stop_event immediately aborts in-flight Ollama stream and raises InterruptedError
        cancel_ev = threading.Event()
        closed_flag = threading.Event()

        def _slow_lines():
            yield json.dumps({"message": {"role": "assistant", "content": "Lâm "}, "done": False})
            cancel_ev.set()
            closed_flag.wait(timeout=1.5)
            yield json.dumps({"message": {"role": "assistant", "content": "Phong"}, "done": False})

        with patch(
            "app.translator.httpx.Client",
            lambda **kw: FakeOllamaClient(
                lambda *a, **k: FakeOllamaStreamResponse(_slow_lines()),
                on_close=closed_flag.set,
                **kw,
            ),
        ):
            with self.assertRaises(InterruptedError):
                _call_ollama_native(
                    base_url="http://localhost:11434/v1",
                    model="demonbyron/HY-MT1.5-7B:latest",
                    system_prompt=None,
                    user_prompt="将以下文本翻译为越南语：\n林风",
                    source_chunk="林风",
                    source_lang="zh",
                    stop_event=cancel_ev,
                )
        self.assertTrue(closed_flag.is_set())

        # 4. POST /api/translate-text/stream streams NDJSON events and validates bad input with HTTP 400
        client = TestClient(app)
        bad_stream = client.post(
            "/api/translate-text/stream",
            json={
                "model_preset": "hy_mt_1_5",
                "source_lang": "vi_convert",
                "text": "Hắn đích thực là cao nhân.",
            },
        )
        self.assertEqual(bad_stream.status_code, 400)

        live_lines = [
            json.dumps({"message": {"role": "assistant", "content": "Lâm Phong "}, "done": False}, ensure_ascii=False),
            json.dumps({"message": {"role": "assistant", "content": "bước vào sơn môn."}, "done": False}, ensure_ascii=False),
            json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}, ensure_ascii=False),
        ]

        with patch(
            "app.translator.httpx.Client",
            lambda **kw: FakeOllamaClient(lambda *a, **k: FakeOllamaStreamResponse(live_lines), **kw),
        ):
            with client.stream(
                "POST",
                "/api/translate-text/stream",
                json={
                    "model_preset": "hy_mt_1_5",
                    "source_lang": "zh",
                    "text": "林风步入山门。",
                    "custom_notes": "林风 = Lâm Phong",
                },
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                events = [json.loads(line) for line in resp.iter_lines() if line.strip()]

        event_types = [ev["type"] for ev in events]
        self.assertEqual(event_types[0], "start")
        self.assertIn("chunk_start", event_types)
        self.assertEqual(event_types.count("delta"), 2)
        self.assertIn("chunk_done", event_types)
        self.assertEqual(event_types[-1], "done")
        done_ev = events[-1]
        self.assertEqual(done_ev["translated_text"], "Lâm Phong bước vào sơn môn.")
        self.assertEqual(done_ev["detected_source_lang"], "zh")
        self.assertGreaterEqual(done_ev["elapsed_seconds"], 0.0)

    def test_truncation_diagnostics_seed_bump_and_split_recovery(self):
        # 1. Diagnostic lengths included in truncation message
        src_long_zh = "少年看着眼前的光幕微微皱眉。" * 25
        diag = validate_chunk_translation(src_long_zh, "Quá ngắn.", source_lang="zh")
        self.assertIsNotNone(diag)
        self.assertIn("Bản dịch quá ngắn hoặc bị cắt cụt so với bản gốc", diag)
        self.assertIn("chữ Hán", diag)
        self.assertIn("dịch:", diag)

        # 2. Single-newline Chinese text splits cleanly at newline/sentence boundaries instead of mid-sentence
        single_nl_zh = "\n".join(f"第{i}句：少年沿着青石台阶缓缓而上，山间云雾缭绕。" for i in range(1, 21))
        parts = split_long_chapter_for_llm(single_nl_zh, max_chars=120)
        self.assertGreater(len(parts), 3)
        for p in parts:
            self.assertLessEqual(len(p), 120)
            self.assertTrue(p.endswith("。"))

        # Single long Chinese paragraph with no newlines splits at Chinese sentence punctuation
        long_zh_para = "".join(f"第{i}句：剑光闪烁，风云骤变。" for i in range(1, 18))
        sent_parts = split_long_chapter_for_llm(long_zh_para, max_chars=90)
        self.assertGreater(len(sent_parts), 2)
        for sp in sent_parts:
            self.assertLessEqual(len(sp), 90)
            self.assertTrue(sp.endswith("。"))

        # 3. Local Ollama retry bumps seed (seed=42 -> 43) and falls back to automatic half-split recovery
        recorded = []

        def _fake_ollama_invoke(**kwargs):
            opts = kwargs.get("sampling_options") or {}
            source_chunk = kwargs["source_chunk"]
            recorded.append({"seed": opts.get("seed"), "chunk_len": len(source_chunk)})
            # Full-length chunk (2 attempts: attempt 0 seed 42, attempt 1 seed 43) simulates model stopping early
            if len(source_chunk) > 250:
                return "Đoạn đầu bị cắt cụt sớm."
            # Half-chunks succeed cleanly with proportional Vietnamese translation
            return "Thiếu niên chậm rãi bước dọc theo bậc đá xanh phủ sương mù trắng xóa. " * 6

        resets = []
        with (
            patch("app.translator._invoke_llm", side_effect=_fake_ollama_invoke),
            patch("app.translator.time.sleep", return_value=None),
        ):
            res = translate_chunk_with_retry(
                provider="openai_compatible",
                model="demonbyron/HY-MT1.5-1.8B",
                base_url="http://localhost:11434/v1",
                api_key="ollama",
                genre="auto",
                include_footnotes=False,
                title="Ch1",
                source_chunk=single_nl_zh,
                glossary={},
                source_lang="zh",
                prompt_profile="hunyuan_mt",
                sampling_options={"temperature": 0.15, "seed": 42},
                on_attempt_start=lambda a: resets.append(a),
            )

        # First 2 calls were full-chunk attempts with seed=42 then seed=43; next calls were split sub-chunks
        self.assertGreaterEqual(len(recorded), 4)
        self.assertEqual(recorded[0]["seed"], 42)
        self.assertEqual(recorded[1]["seed"], 43)
        self.assertGreater(recorded[0]["chunk_len"], 250)
        self.assertLessEqual(recorded[2]["chunk_len"], 250)
        self.assertIn("Thiếu niên chậm rãi", res.translated_text)
        self.assertIn("\n\n", res.translated_text)
        self.assertIn(1, resets)

        # 4. Inline comma/semicolon terminology pairs parse cleanly without leaking Chinese into dst
        inline_notes = "隗辛=Ngỗi Tân, 深紅之土=Thâm hồng chi thổ"
        self.assertEqual(
            parse_terminology_pairs(inline_notes),
            [("隗辛", "Ngỗi Tân"), ("深紅之土", "Thâm hồng chi thổ")],
        )
        paren_and_inline = "林风 = Lâm Phong (nam chính, xưng Ta - Ngươi), 叶青 = Diệp Thanh; 无关 = Vô Quan"
        self.assertEqual(
            parse_terminology_pairs(paren_and_inline),
            [("林风", "Lâm Phong"), ("叶青", "Diệp Thanh"), ("无关", "Vô Quan")],
        )
        filtered_inline = filter_custom_notes_for_text(
            "隗辛=Ngỗi Tân, 深紅之土=Thâm hồng chi thổ\nGiữ văn phong cổ trang, không lược ý.",
            "隗辛打开门。",
            "zh",
        )
        self.assertIn("隗辛=Ngỗi Tân", filtered_inline)
        self.assertNotIn("深紅之土", filtered_inline)
        self.assertIn("Giữ văn phong cổ trang, không lược ý.", filtered_inline)

        # 5. Leftover-CJK validation includes count, retry nudges temperature >= 0.35, and auto-splits
        cjk_err = validate_chunk_translation(
            src_long_zh,
            ("Thiếu niên nhìn màn sáng trước mắt khẽ nhíu mày. " * 6) + ("少年看着眼前的光幕微微皱眉。" * 10),
            source_lang="zh",
        )
        self.assertIsNotNone(cjk_err)
        self.assertIn("sót nhiều chữ Hán", cjk_err)
        self.assertIn("còn ", cjk_err)

        cjk_calls = []

        def _fake_cjk_echo_invoke(**kwargs):
            opts = kwargs.get("sampling_options") or {}
            chunk = kwargs["source_chunk"]
            cjk_calls.append({"temp": opts.get("temperature"), "chunk_len": len(chunk)})
            if len(chunk) > 250:
                return ("Ngỗi Tân mở cửa bước ra ngoài hành lang. " * 6) + ("少年沿着青石台阶缓缓而上，山间云雾缭绕。" * 12)
            return "Ngỗi Tân chậm rãi bước dọc theo bậc đá xanh giữa làn sương mù. " * 6

        with (
            patch("app.translator._invoke_llm", side_effect=_fake_cjk_echo_invoke),
            patch("app.translator.time.sleep", return_value=None),
        ):
            res_cjk = translate_chunk_with_retry(
                provider="openai_compatible",
                model="demonbyron/HY-MT1.5-1.8B",
                base_url="http://localhost:11434/v1",
                api_key="ollama",
                genre="auto",
                include_footnotes=False,
                title="Ch1",
                source_chunk=single_nl_zh,
                glossary={},
                source_lang="zh",
                prompt_profile="hunyuan_mt",
                sampling_options={"temperature": 0.15, "seed": 42},
            )
        self.assertGreaterEqual(len(cjk_calls), 4)
        self.assertEqual(cjk_calls[0]["temp"], 0.15)
        self.assertGreaterEqual(cjk_calls[1]["temp"], 0.35)
        self.assertLessEqual(cjk_calls[2]["chunk_len"], 250)
        self.assertIn("Ngỗi Tân chậm rãi", res_cjk.translated_text)

    def test_ollama_thinking_disabled_for_gemma4_and_compat_fallback(self):
        seen_payloads = []

        def _compat_handler(method, url, body, client_obj, **kwargs):
            seen_payloads.append(dict(body))
            if len(seen_payloads) == 1:
                return FakeOllamaStreamResponse(
                    status_code=400,
                    body=b'{"error":"\\"gemma4:custom\\" does not support thinking"}',
                )
            return FakeOllamaStreamResponse(
                lines=[
                    json.dumps({"message": {"content": "Kết quả hợp lệ"}, "done": False}, ensure_ascii=False),
                    json.dumps({"message": {"content": ""}, "done": True}, ensure_ascii=False),
                ],
                status_code=200,
            )

        with patch("app.translator.httpx.Client", lambda **kw: FakeOllamaClient(_compat_handler, **kw)):
            out = _call_ollama_native(
                base_url="http://localhost:11434/v1",
                model="gemma4:e2b",
                system_prompt="Editor",
                user_prompt="Hello",
                sampling_options={"think": False},
            )
        self.assertEqual(out, "Kết quả hợp lệ")
        self.assertEqual(len(seen_payloads), 2)
        self.assertIs(seen_payloads[0].get("think"), False)
        self.assertNotIn("think", seen_payloads[1])

        thinking_only_lines = [
            json.dumps({"message": {"thinking": "Analyzing step 1..."}, "done": False}, ensure_ascii=False),
            json.dumps({"message": {"content": ""}, "done": True}, ensure_ascii=False),
        ]

        with patch(
            "app.translator.httpx.Client",
            lambda **kw: FakeOllamaClient(lambda *a, **k: FakeOllamaStreamResponse(thinking_only_lines), **kw),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                _call_ollama_native(
                    base_url="http://localhost:11434/v1",
                    model="some-thinking-model",
                    system_prompt="Editor",
                    user_prompt="Hello",
                )
        self.assertIn("thinking", str(ctx.exception).lower())

    def test_sticky_num_ctx_and_bare_chinese_title_fastpath(self):
        # 1. Sticky num_ctx preserves KV cache size (<= 4096) across long -> title -> short -> giant calls
        _reset_ollama_sticky_ctx()
        seen_ctx = []

        def _ctx_handler(method, url, body, client_obj, **kwargs):
            seen_ctx.append(body.get("options", {}).get("num_ctx"))
            return FakeOllamaStreamResponse(
                [
                    json.dumps({"message": {"content": "OK"}, "done": False}, ensure_ascii=False),
                    json.dumps({"message": {"content": ""}, "done": True}, ensure_ascii=False),
                ]
            )

        with patch("app.translator.httpx.Client", lambda **kw: FakeOllamaClient(_ctx_handler, **kw)):
            # Call 0: 800-char Chinese chunk expands num_ctx above 2048 (to 3584)
            _call_ollama_native(
                base_url="http://localhost:11434/v1",
                model="gemma4:e2b",
                system_prompt="Editor",
                user_prompt="文" * 800,
                source_chunk="文" * 800,
                source_lang="zh",
            )
            # Call 1: Title call should stay at sticky 3584 instead of shrinking to 2048
            _call_ollama_native(
                base_url="http://localhost:11434/v1",
                model="gemma4:e2b",
                system_prompt="Editor",
                user_prompt="第一章",
                source_chunk="第一章",
                source_lang="zh",
                is_title=True,
            )
            # Call 2: Rare huge 1600-char chunk expands past sticky cap (> 4096) temporarily
            _call_ollama_native(
                base_url="http://localhost:11434/v1",
                model="gemma4:e2b",
                system_prompt="Editor",
                user_prompt="文" * 1600,
                source_chunk="文" * 1600,
                source_lang="zh",
            )
            # Call 3: Next short chunk stays at sticky 3584 (not bloated 6656 and not shrunk to 2048)
            _call_ollama_native(
                base_url="http://localhost:11434/v1",
                model="gemma4:e2b",
                system_prompt="Editor",
                user_prompt="短句",
                source_chunk="短句",
                source_lang="zh",
            )

        self.assertGreater(seen_ctx[0], 2048)
        self.assertLessEqual(seen_ctx[0], 4096)
        self.assertEqual(seen_ctx[1], seen_ctx[0])
        self.assertGreater(seen_ctx[2], 4096)
        self.assertEqual(seen_ctx[3], seen_ctx[0])
        _reset_ollama_sticky_ctx()

        # 2. Chinese numeral & bare chapter title fast-path
        self.assertEqual(_zh_numeral_to_int("一"), 1)
        self.assertEqual(_zh_numeral_to_int("十二"), 12)
        self.assertEqual(_zh_numeral_to_int("一百零五"), 105)
        self.assertEqual(_zh_numeral_to_int("两千零三"), 2003)
        self.assertEqual(_zh_numeral_to_int("一二三"), 123)
        self.assertEqual(_translate_bare_structural_title("第一章", "zh"), "Chương 1")
        self.assertEqual(_translate_bare_structural_title("第十二回", "zh"), "Hồi 12")
        self.assertEqual(_translate_bare_structural_title("第105章", "zh"), "Chương 105")
        self.assertEqual(_translate_bare_structural_title("序章", "zh"), "Lời mở đầu")
        self.assertEqual(_translate_bare_structural_title("尾聲", "zh"), "Vĩ thanh")
        self.assertIsNone(_translate_bare_structural_title("第一章 初入山门", "zh"))
        self.assertFalse(_should_translate_chapter_title("第一章", "zh"))
        self.assertTrue(_should_translate_chapter_title("第一章 初入山门", "zh"))

        # 3. File worker skips translate_book_metadata LLM call for bare '第一章' but keeps translated 'Chương 1'
        with temp_job_env("bare_title.db", patch_main=False) as (temp_storage, temp_worker):
            doc = ParsedDocument(
                title="Test Novel",
                author="",
                toc_chapters=[],
                full_text="第一章\n\n" + ("林风缓缓走入山门，心中感慨万千。" * 8),
                source_format="txt",
            )
            split_res = split_novel(doc, max_chunk_chars=2000)
            temp_storage.create_job(
                job_id="barech1",
                filename="bare.txt",
                parsed=doc,
                split_result=split_res,
                target_units=1,
                provider="openai_compatible",
                model="gemma4:e2b",
                base_url="http://localhost:11434/v1",
                genre="tien_hiep",
                include_footnotes=False,
                source_lang="zh",
            )
            temp_storage.update_job_status("barech1", title="Test Novel", title_translated=True)

            meta_calls = []

            def _fake_meta(**kwargs):
                meta_calls.append(kwargs["title"])
                return kwargs["title"], ""

            fake_chunk_res = SimpleNamespace(
                translated_title="",
                translated_text="Lâm Phong chậm rãi bước vào sơn môn, trong lòng cảm khái muôn vàn. " * 6,
                footnotes_text="",
                glossary_updates={"characters": {}, "terms": {}},
                retries_used=0,
            )

            with (
                patch("app.worker.translate_book_metadata", side_effect=_fake_meta),
                patch("app.worker.translate_chunk_with_retry", return_value=fake_chunk_res),
            ):
                temp_worker.start_job("barech1", "ollama", model_preset="gemma4_e2b")
                for _ in range(50):
                    j = temp_storage.get_job("barech1")
                    if j["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.03)
                for t in list(temp_worker._threads.values()):
                    t.join(timeout=2.0)

            self.assertEqual(meta_calls, [])
            done_ch = temp_storage.get_chapters("barech1", only_completed=True)
            self.assertEqual(done_ch[0]["title"], "Chương 1")

    def test_speed_tracker_and_provider_metrics(self):
        # 1. SpeedTracker warmup, blending, reset, and multi-pass accumulation
        tracker = SpeedTracker()
        self.assertIsNone(tracker.final_tokens_per_sec())
        self.assertIsNone(tracker.current_tokens_per_sec())
        tracker.record_stream_token()
        self.assertIsNone(tracker.current_tokens_per_sec())
        tracker.reset_stream()
        self.assertIsNone(tracker.current_tokens_per_sec())

        tracker.record_completion(100, 2.0)  # pass 1: 50.0 tok/s
        tracker.record_completion(50, 1.0)   # pass 2: weighted (150 / 3.0) = 50.0 tok/s
        self.assertEqual(tracker.completed_tokens, 150)
        self.assertEqual(tracker.final_tokens_per_sec(), 50.0)
        self.assertEqual(tracker.current_tokens_per_sec(), 50.0)

        # 2. _call_ollama_native reads exact eval_count & eval_duration (ns)
        ollama_lines = [
            json.dumps({"message": {"role": "assistant", "content": "A"}, "done": False}),
            json.dumps({"message": {"role": "assistant", "content": "B"}, "done": False}),
            json.dumps(
                {
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "eval_count": 120,
                    "eval_duration": 2_000_000_000,
                }
            ),
        ]
        t_ollama = SpeedTracker()
        with (
            patch("app.translator.httpx.Client", lambda **kw: FakeOllamaClient(lambda *a, **k: FakeOllamaStreamResponse(ollama_lines), **kw)),
            track_translation_speed(t_ollama),
        ):
            out = _call_ollama_native(
                base_url="http://localhost:11434/v1",
                model="gemma4:e2b",
                system_prompt=None,
                user_prompt="Dịch",
            )
        self.assertEqual(out, "AB")
        self.assertEqual(t_ollama.completed_tokens, 120)
        self.assertEqual(t_ollama.final_tokens_per_sec(), 60.0)

        # 3. _call_gemini uses usage_metadata.candidates_token_count when available, else fallback estimate
        class _FakeGenAIClient:
            def __init__(self, resp):
                self._resp = resp
                self.models = SimpleNamespace(generate_content=lambda **kw: self._resp)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        t_gemini = SpeedTracker()
        gemini_resp = SimpleNamespace(
            text="Bản dịch Gemini chuẩn.",
            usage_metadata=SimpleNamespace(candidates_token_count=45),
        )
        with (
            patch("app.translator.genai.Client", lambda **kw: _FakeGenAIClient(gemini_resp)),
            track_translation_speed(t_gemini),
        ):
            g_text = _call_gemini(api_key="fake", model="gemini-2.5-flash", system_prompt="sys", user_prompt="usr")
        self.assertEqual(g_text, "Bản dịch Gemini chuẩn.")
        self.assertEqual(t_gemini.completed_tokens, 45)
        self.assertGreater(t_gemini.final_tokens_per_sec(), 0.0)

        # 4. _call_openai_compatible uses usage.completion_tokens when available, else fallback estimate
        t_oai = SpeedTracker()
        oai_resp_usage = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Bản dịch OpenAI chuẩn."))],
            usage=SimpleNamespace(completion_tokens=77),
        )
        fake_oai = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: oai_resp_usage)))
        with (
            patch("app.translator.providers.OpenAI", return_value=fake_oai),
            track_translation_speed(t_oai),
        ):
            o_text = _call_openai_compatible(
                api_key="sk-fake",
                base_url="https://api.openai.com/v1",
                model="gpt-4o-mini",
                system_prompt=None,
                user_prompt="usr",
            )
        self.assertEqual(o_text, "Bản dịch OpenAI chuẩn.")
        self.assertEqual(t_oai.completed_tokens, 77)
        self.assertGreater(t_oai.final_tokens_per_sec(), 0.0)

    def test_llama_cpp_routing_streaming_cancel_and_errors(self):
        from app.config import is_local_ollama_url, resolve_model_preset
        from app.translator.metrics import SpeedTracker, track_translation_speed
        from app.translator.providers import _invoke_llm

        # 1. URL routing separates Ollama (:11434) from llama-server (:8080)
        self.assertTrue(is_local_ollama_url("http://localhost:11434/v1"))
        self.assertTrue(is_local_ollama_url("http://127.0.0.1:11434/api/chat"))
        self.assertFalse(is_local_ollama_url("http://127.0.0.1:8080/v1"))
        self.assertFalse(is_local_ollama_url("http://localhost:1234/v1"))

        spec = resolve_model_preset("gemma4_e4b_llamacpp")
        self.assertEqual(spec["id"], "gemma4_e4b_llamacpp")
        self.assertEqual(spec["backend"], "llama_cpp")
        self.assertFalse(spec["is_local_ollama"])
        self.assertEqual(spec["sampling_options"]["extra_body"]["chat_template_kwargs"], {"enable_thinking": False})

        # 2. _invoke_llm routes llama-server to OpenAI-compatible streaming with live tokens & SpeedTracker
        captured_req = {}
        streamed = []

        class _FakeStream:
            def __init__(self, chunks):
                self._chunks = list(chunks)
                self.closed = False

            def __iter__(self):
                return iter(self._chunks)

            def close(self):
                self.closed = True

        fake_chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Xin "))], usage=None),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="chào"))], usage=None),
            SimpleNamespace(choices=[], usage=SimpleNamespace(completion_tokens=18)),
        ]
        fake_stream = _FakeStream(fake_chunks)

        def _fake_create(**kw):
            captured_req.update(kw)
            return fake_stream

        fake_oai = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))
        tracker = SpeedTracker()
        with (
            patch("app.translator.providers.OpenAI", return_value=fake_oai),
            track_translation_speed(tracker),
        ):
            out = _invoke_llm(
                provider=spec["provider"],
                model=spec["model"],
                base_url=spec["base_url"],
                api_key="ollama",
                system_prompt="sys",
                user_prompt="usr",
                sampling_options=spec["sampling_options"],
                on_token=streamed.append,
            )
        self.assertEqual(out, "Xin chào")
        self.assertEqual(streamed, ["Xin ", "chào"])
        self.assertTrue(captured_req.get("stream"))
        self.assertEqual(captured_req["extra_body"]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertTrue(fake_stream.closed)
        self.assertEqual(tracker.completed_tokens, 18)

        # 3. Stop event cancels mid-stream cleanly
        stop_ev = threading.Event()
        cancel_chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Một "))], usage=None),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hai"))], usage=None),
        ]

        def _on_tok_cancel(tok):
            stop_ev.set()

        fake_cancel_oai = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _FakeStream(cancel_chunks)))
        )
        with patch("app.translator.providers.OpenAI", return_value=fake_cancel_oai):
            with self.assertRaises(InterruptedError):
                _invoke_llm(
                    provider=spec["provider"],
                    model=spec["model"],
                    base_url=spec["base_url"],
                    api_key="ollama",
                    system_prompt=None,
                    user_prompt="usr",
                    stop_event=stop_ev,
                    on_token=_on_tok_cancel,
                )

        # 4. Connection refused on llama-server gives llama-server error (not Ollama)
        def _fail_conn(**kw):
            raise RuntimeError("Connection refused [WinError 10061]")

        fake_err_oai = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fail_conn)))
        with patch("app.translator.providers.OpenAI", return_value=fake_err_oai):
            with self.assertRaises(RuntimeError) as err_ctx:
                _invoke_llm(
                    provider=spec["provider"],
                    model=spec["model"],
                    base_url="http://127.0.0.1:8080/v1",
                    api_key="ollama",
                    system_prompt=None,
                    user_prompt="usr",
                )
        self.assertIn("llama-server", str(err_ctx.exception))
        self.assertNotIn("Ollama", str(err_ctx.exception))
