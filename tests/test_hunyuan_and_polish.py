from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from tests.helpers import FakeOllamaClient, FakeOllamaStreamResponse, temp_job_env, wait_for_job_done

from app.main import app
from app.models import ParsedDocument
from app.prompt_profiles import HunyuanMTProfile, build_polish_prompt
from app.splitter import split_novel
from app.translator import polish_vietnamese_translation, translate_text, validate_chunk_translation


class HunyuanAndPolishTests(unittest.TestCase):
    def test_hunyuan_genre_pronouns_context_template_and_pass2_polish(self):
        # 1. HunyuanMTProfile genre pronoun anchors + user override priority + official Context template
        hy = HunyuanMTProfile()
        p_tien_hiep = hy.build_chunk_prompt(
            genre="tien_hiep",
            include_footnotes=False,
            title="Ch1",
            source_chunk="我看向他，笑道：“你来了。”",
            glossary_text="",
            source_lang="zh",
            custom_notes="林风 = Lâm Phong",
            previous_tail="",
        )
        self.assertIsNone(p_tien_hiep.system_prompt)
        self.assertIn("我 翻译成 ta", p_tien_hiep.user_prompt)
        self.assertIn("他 翻译成 hắn", p_tien_hiep.user_prompt)
        self.assertIn("你 翻译成 ngươi", p_tien_hiep.user_prompt)
        # Unused pronouns (e.g. 她) are filtered out when absent from source_chunk
        self.assertNotIn("她 翻译成 nàng", p_tien_hiep.user_prompt)

        # User custom_notes overrides genre pronoun mapping cleanly
        p_override = hy.build_chunk_prompt(
            genre="tien_hiep",
            include_footnotes=False,
            title="Ch1",
            source_chunk="她望向我。",
            glossary_text="",
            source_lang="zh",
            custom_notes="她 = cô",
            previous_tail="Lâm Phong bước ra ngoài sân.",
        )
        self.assertIn("她 翻译成 cô", p_override.user_prompt)
        self.assertNotIn("她 翻译成 nàng", p_override.user_prompt)
        self.assertIn("我 翻译成 ta", p_override.user_prompt)
        # Official Tencent Contextual Translation template used when previous_tail exists
        self.assertTrue(p_override.user_prompt.startswith("Lâm Phong bước ra ngoài sân.\n参考下面的翻译："))
        self.assertIn("参考上面的信息，把下面的文本翻译为越南语，注意不需要翻译上文", p_override.user_prompt)

        # Context-only template without matched pairs
        p_ctx_only = hy.build_chunk_prompt(
            genre="do_thi",
            include_footnotes=False,
            title="Ch1",
            source_chunk="我看向门外。",
            glossary_text="",
            source_lang="zh",
            previous_tail="Ngỗi Tân đứng bên cửa sổ.",
        )
        self.assertNotIn("我 翻译成 ta", p_ctx_only.user_prompt)
        self.assertTrue(p_ctx_only.user_prompt.startswith("Ngỗi Tân đứng bên cửa sổ.\n参考上面的信息，把下面的文本翻译为越南语"))

        # 2. UI exposes Pass 2 polish dropdowns on both tabs and enables supports_genre on HY-MT1.5
        client = TestClient(app)
        html_res = client.get("/")
        self.assertIn("filePolishSelect", html_res.text)
        self.assertIn("textPolishSelect", html_res.text)
        self.assertIn('value="gemma4_e2b"', html_res.text)
        self.assertIn('value="gemma4_e4b"', html_res.text)
        defaults_res = client.get("/api/defaults").json()["models"]
        hy_meta = next(m for m in defaults_res if m["id"] == "hy_mt_1_5")
        self.assertTrue(hy_meta["supports_genre"])

        # 3. Text tab (regular + streaming) with hy_mt_1_5 + polish_mode="gemma4_e2b" runs Pass 1 then Pass 2
        ollama_calls = []

        def _two_pass_stream(method, url, body, client_obj, **kwargs):
            ollama_calls.append({"model": body["model"], "messages": body["messages"], "think": body.get("think", "__ABSENT__")})
            if "HY-MT" in body["model"]:
                txt = 'Ngỗi Tân nhìn bác Trương: "Tôi vừa xuống lầu mua đồ."'
            else:
                txt = 'Ngỗi Tân nhìn bác Trương, lễ phép đáp: "Cháu vừa xuống lầu mua đồ ạ."'
            return FakeOllamaStreamResponse(
                [
                    json.dumps({"message": {"role": "assistant", "content": txt}, "done": False}, ensure_ascii=False),
                    json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}, ensure_ascii=False),
                ]
            )

        with patch("app.translator.httpx.Client", lambda **kw: FakeOllamaClient(_two_pass_stream, **kw)):
            ollama_calls.clear()
            gemma4_direct = client.post(
                "/api/translate-text",
                json={
                    "model_preset": "gemma4_e2b",
                    "source_lang": "vi_convert",
                    "text": "Hắn đích thực là một vị cao nhân.",
                },
            )
            self.assertEqual(gemma4_direct.status_code, 200)
            self.assertEqual(ollama_calls[0]["model"], "gemma4:e2b")
            self.assertIs(ollama_calls[0]["think"], False)

            ollama_calls.clear()
            gemma4_pass2 = client.post(
                "/api/translate-text",
                json={
                    "model_preset": "hy_mt_1_5",
                    "polish_mode": "gemma4_e2b",
                    "source_lang": "zh",
                    "genre": "do_thi",
                    "text": "隗辛看着张妈：“我刚刚下楼买东西。”",
                    "custom_notes": "隗辛 = Ngỗi Tân\nNgỗi Tân gọi Trương Mẹ là bác, tự xưng cháu.",
                },
            )
            self.assertEqual(gemma4_pass2.status_code, 200)
            self.assertIn("Cháu vừa xuống lầu", gemma4_pass2.json()["translated_text"])
            self.assertEqual(len(ollama_calls), 2)
            self.assertIn("HY-MT", ollama_calls[0]["model"])
            self.assertEqual(ollama_calls[0]["think"], "__ABSENT__")
            self.assertEqual(ollama_calls[1]["model"], "gemma4:e2b")
            self.assertIs(ollama_calls[1]["think"], False)
            self.assertIn("Ngỗi Tân gọi Trương Mẹ là bác, tự xưng cháu.", ollama_calls[1]["messages"][-1]["content"])

            ollama_calls.clear()
            gemma4_e4b_direct = client.post(
                "/api/translate-text",
                json={
                    "model_preset": "gemma4_e4b",
                    "source_lang": "vi_convert",
                    "text": "Hắn đích thực là một vị cao nhân.",
                },
            )
            self.assertEqual(gemma4_e4b_direct.status_code, 200)
            self.assertEqual(ollama_calls[0]["model"], "gemma4:e4b")
            self.assertIs(ollama_calls[0]["think"], False)

            ollama_calls.clear()
            gemma4_e4b_pass2 = client.post(
                "/api/translate-text",
                json={
                    "model_preset": "hy_mt_1_5",
                    "polish_mode": "gemma4_e4b",
                    "source_lang": "zh",
                    "genre": "do_thi",
                    "text": "隗辛看着张妈：“我刚刚下楼买东西。”",
                    "custom_notes": "隗辛 = Ngỗi Tân\nNgỗi Tân gọi Trương Mẹ là bác, tự xưng cháu.",
                },
            )
            self.assertEqual(gemma4_e4b_pass2.status_code, 200)
            self.assertIn("Cháu vừa xuống lầu", gemma4_e4b_pass2.json()["translated_text"])
            self.assertEqual(len(ollama_calls), 2)
            self.assertEqual(ollama_calls[1]["model"], "gemma4:e4b")
            self.assertIs(ollama_calls[1]["think"], False)

            with client.stream(
                "POST",
                "/api/translate-text/stream",
                json={
                    "model_preset": "hy_mt_1_5",
                    "polish_mode": "gemma4_e2b",
                    "source_lang": "zh",
                    "genre": "do_thi",
                    "text": "隗辛看着张妈：“我刚刚下楼买东西。”",
                    "custom_notes": "隗辛 = Ngỗi Tân\nNgỗi Tân gọi Trương Mẹ là bác, tự xưng cháu.",
                },
            ) as stream_resp:
                self.assertEqual(stream_resp.status_code, 200)
                stream_events = [json.loads(line) for line in stream_resp.iter_lines() if line.strip()]

        event_types = [ev["type"] for ev in stream_events]
        self.assertIn("polish_start", event_types)
        self.assertEqual(event_types[-1], "done")
        self.assertIn("Cháu vừa xuống lầu", stream_events[-1]["translated_text"])

        # 4. File job with hy_mt_1_5 + polish_mode="default" (Gemini) persists polish_mode and runs Pass 2
        with temp_job_env("hy_polish.db") as (temp_storage, _):
            doc = ParsedDocument(
                title="深红之土",
                author="",
                toc_chapters=[],
                full_text="第一章 初临\n\n" + ("隗辛看着张妈笑着说：“我这就下去。”" * 8),
                source_format="txt",
            )
            split_res = split_novel(doc, max_chunk_chars=800)
            temp_storage.create_job(
                job_id="hypolish1",
                filename="hy_p.txt",
                parsed=doc,
                split_result=split_res,
                target_units=1,
                provider="gemini",
                model="gemini-2.5-flash",
                base_url="",
                genre="do_thi",
                include_footnotes=False,
                source_lang="zh",
            )

            gemini_polish_calls = []

            def _file_pass1_stream(method, url, body, client_obj, **kwargs):
                txt = 'Ngỗi Tân nhìn bác Trương cười nói: "Tôi xuống ngay đây." ' * 4
                return FakeOllamaStreamResponse(
                    [
                        json.dumps({"message": {"role": "assistant", "content": txt}, "done": False}, ensure_ascii=False),
                        json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}, ensure_ascii=False),
                    ]
                )

            def _fake_gemini_polish(**kwargs):
                gemini_polish_calls.append(kwargs["user_prompt"])
                return 'Ngỗi Tân nhìn bác Trương cười đáp: "Cháu xuống ngay đây ạ." ' * 4

            with (
                patch("app.main.get_env_ai_config", return_value=("gemini", "gemini-2.5-flash", "")),
                patch("app.main.get_env_api_key", return_value="fake-gemini-key"),
                patch("app.worker.get_env_ai_config", return_value=("gemini", "gemini-2.5-flash", "")),
                patch("app.worker.get_env_api_key", return_value="fake-gemini-key"),
                patch("app.translator.httpx.Client", lambda **kw: FakeOllamaClient(_file_pass1_stream, **kw)),
                patch("app.translator._call_gemini", side_effect=_fake_gemini_polish),
                patch("app.worker.translate_book_metadata", return_value=("Thâm Hồng Chi Thổ", "")),
            ):
                r_start = client.post(
                    "/api/jobs/hypolish1/start",
                    json={
                        "model_preset": "hy_mt_1_5",
                        "polish_mode": "default",
                        "source_lang": "zh",
                        "genre": "do_thi",
                        "target_units": 1,
                        "custom_notes": "Ngỗi Tân gọi Trương Mẹ là bác, tự xưng cháu.",
                    },
                )
                self.assertEqual(r_start.status_code, 200)
                st = wait_for_job_done(client, "hypolish1", max_polls=50, interval=0.04)

                self.assertEqual(st["job"]["status"], "completed")
                self.assertEqual(st["job"]["polish_mode"], "default")
                self.assertTrue(len(gemini_polish_calls) >= 1)
                chapters_done = temp_storage.get_chapters("hypolish1", only_completed=True)
                self.assertIn("Cháu xuống ngay đây ạ.", chapters_done[0]["translated_text"])

    def test_hunyuan_common_terms_and_bilingual_polish_prompt(self):
        hy = HunyuanMTProfile()

        # 1. Built-in webnovel Hán Việt term anchors inject only when present in source text
        src_with_terms = "“隊長，方位已發送。”她的超能力很強。"
        p_terms = hy.build_chunk_prompt(
            genre="do_thi",
            include_footnotes=False,
            title="Ch1",
            source_chunk=src_with_terms,
            glossary_text="",
            source_lang="zh",
        )
        self.assertIn("隊長 翻译成 Đội trưởng", p_terms.user_prompt)
        self.assertIn("超能力 翻译成 siêu năng lực", p_terms.user_prompt)
        self.assertNotIn("副隊長 翻译成 Phó đội trưởng", p_terms.user_prompt)

        p_no_terms = hy.build_chunk_prompt(
            genre="do_thi",
            include_footnotes=False,
            title="Ch1",
            source_chunk="他推開門走出去。",
            glossary_text="",
            source_lang="zh",
        )
        self.assertNotIn("隊長 翻译成 Đội trưởng", p_no_terms.user_prompt)
        self.assertNotIn("超能力 翻译成 siêu năng lực", p_no_terms.user_prompt)

        # User custom_notes overrides built-in common terms
        p_override = hy.build_chunk_prompt(
            genre="do_thi",
            include_footnotes=False,
            title="Ch1",
            source_chunk="隊長點頭。",
            glossary_text="",
            source_lang="zh",
            custom_notes="隊長 = Thủ lĩnh",
        )
        self.assertIn("隊長 翻译成 Thủ lĩnh", p_override.user_prompt)
        self.assertNotIn("隊長 翻译成 Đội trưởng", p_override.user_prompt)

        # 2. Pass 2 build_polish_prompt is source-aware, filters unused custom_notes pairs, and guards against pronoun->name hallucination
        src_sample = "“隊長，方位已發送。”\n“罪犯柴劍...”\n“收到。”舒旭堯說。"
        draft_sample = "“Trưởng đội ơi, vị trí đã được gửi.” “Kẻ phạm tội Chai Jian...” “Đã nhận được.” Shu Xu Yao nói."
        polish_payload = build_polish_prompt(
            draft_text=draft_sample,
            source_text=src_sample,
            source_lang="zh",
            genre="do_thi",
            custom_notes="深紅之土 = Thâm Hồng Chi Thổ\n隗辛 = Ngỗi Tân\n柴劍 = Sài Kiếm",
        )
        self.assertIn("Văn bản gốc tiếng Trung", polish_payload.user_prompt)
        self.assertIn(src_sample, polish_payload.user_prompt)
        self.assertIn(draft_sample, polish_payload.user_prompt)
        self.assertIn("柴劍 = Sài Kiếm", polish_payload.user_prompt)
        self.assertNotIn("Thâm Hồng Chi Thổ", polish_payload.user_prompt)
        self.assertNotIn("Ngỗi Tân", polish_payload.user_prompt)
        self.assertIn("Hán Việt", polish_payload.system_prompt)
        self.assertIn("Pinyin", polish_payload.system_prompt)
        self.assertIn("danh xưng/xưng hô", polish_payload.system_prompt)
        self.assertIn("TUYỆT ĐỐI KHÔNG tự ý thay thế đại từ", polish_payload.system_prompt)
        self.assertNotIn("tên riêng đã dịch", polish_payload.system_prompt)

        # 3. translate_text passes source_text and source_lang to polish_vietnamese_translation
        captured_polish_kwargs = []

        class _FakePass1Resp:
            translated_title = ""
            translated_text = draft_sample
            footnotes_text = ""
            glossary_updates = {"characters": {}, "terms": {}}
            retries_used = 0

        def _fake_polish(**kwargs):
            captured_polish_kwargs.append(kwargs)
            return "“Đội trưởng, đã gửi tọa độ.” “Tên tội phạm Sài Kiếm...” “Đã rõ.” Thư Húc Nghiêu đáp."

        with (
            patch("app.translator.translate_chunk_with_retry", return_value=_FakePass1Resp()),
            patch("app.translator.polish_vietnamese_translation", side_effect=_fake_polish),
        ):
            out = translate_text(
                text=src_sample,
                provider="openai_compatible",
                model="demonbyron/HY-MT1.5-1.8B",
                base_url="http://localhost:11434/v1",
                api_key="ollama",
                source_lang="zh",
                genre="do_thi",
                prompt_profile="hunyuan_mt",
                polish_spec={
                    "provider": "openai_compatible",
                    "model": "gemma3:4b",
                    "base_url": "http://localhost:11434/v1",
                },
                polish_api_key="ollama",
            )

        self.assertEqual(len(captured_polish_kwargs), 1)
        self.assertEqual(captured_polish_kwargs[0]["source_text"], src_sample)
        self.assertEqual(captured_polish_kwargs[0]["source_lang"], "zh")
        self.assertIn("Sài Kiếm", out["translated_text"])

    def test_pass1_and_pass2_truncation_detection_batching_and_half_split(self):
        # 1. Pass 1 catches a 12-paragraph Chinese chunk when the translation drops the last 2 paragraphs
        zh_12_paras = "\n\n".join(
            [f"第{i}段：蘭藍看着監控器上的紅點，舒旭堯带着隊員繼續向信號塔方向追擊罪犯柴劍。" for i in range(1, 13)]
        )
        tr_10_paras = "\n\n".join(
            [f"Đoạn {i}: Lan Lam nhìn điểm đỏ trên máy giám sát, Thư Húc Nghiêu dẫn đội tiếp tục truy đuổi Sài Kiếm." for i in range(1, 11)]
        )
        err = validate_chunk_translation(zh_12_paras, tr_10_paras, source_lang="zh")
        self.assertIsNotNone(err)
        self.assertIn("12 đoạn", err)
        self.assertIn("10 đoạn", err)

        # Long merged multi-subchunk chapter (78 -> 75 paras, ~96% preserved) must NOT false-fail,
        # while genuine truncation (78 -> 65 paras) is still caught
        zh_78_paras = "\n\n".join(
            [f"第{i}段：蘭藍看着監控器上的紅點，舒旭堯带着隊員繼續向信號塔方向追擊罪犯柴劍。" for i in range(1, 79)]
        )
        tr_75_paras = "\n\n".join(
            [f"Đoạn {i}: Lan Lam nhìn điểm đỏ trên máy giám sát, Thư Húc Nghiêu dẫn đội tiếp tục truy đuổi Sài Kiếm." for i in range(1, 76)]
        )
        tr_65_paras = "\n\n".join(
            [f"Đoạn {i}: Lan Lam nhìn điểm đỏ trên máy giám sát, Thư Húc Nghiêu dẫn đội tiếp tục truy đuổi Sài Kiếm." for i in range(1, 66)]
        )
        self.assertIsNone(validate_chunk_translation(zh_78_paras, tr_75_paras, source_lang="zh"))
        err_78 = validate_chunk_translation(zh_78_paras, tr_65_paras, source_lang="zh")
        self.assertIsNotNone(err_78)
        self.assertIn("78 đoạn", err_78)
        self.assertIn("65 đoạn", err_78)

        # 2. Local Ollama Pass 2 proactively batches long multi-paragraph drafts (> 850 chars, >= 4 paras)
        # with aligned Chinese source paragraphs and preserves all paragraphs
        src_8_paras = "\n\n".join([f"第{i}句：柴劍和舒旭堯繼續在雨夜的巷弄裡追逐。" for i in range(1, 9)])
        draft_8_paras = "\n\n".join(
            [f"Đoạn {i}: Sài Kiếm và Thư Húc Nghiêu vẫn đang rượt đuổi nhau xuyên qua con hẻm lầy lội trong màn đêm mù sương dài dằng dặc." for i in range(1, 9)]
        )
        batch_calls = []

        def _mock_invoke_batch(**kwargs):
            batch_calls.append(kwargs["user_prompt"])
            # Extract the draft block after "Bản dịch nháp cần biên tập:\n" and return it polished at matching length
            draft_block = kwargs["user_prompt"].split("Bản dịch nháp cần biên tập:\n", 1)[1]
            return draft_block.replace("Đoạn ", "Nhuận ")

        with patch("app.translator._invoke_llm", side_effect=_mock_invoke_batch):
            batched_out = polish_vietnamese_translation(
                draft_text=draft_8_paras,
                source_text=src_8_paras,
                source_lang="zh",
                provider="openai_compatible",
                model="gemma3:4b",
                base_url="http://localhost:11434/v1",
                api_key="ollama",
            )

        self.assertGreaterEqual(len(batch_calls), 2)
        self.assertIn("第1句", batch_calls[0])
        self.assertNotIn("第8句", batch_calls[0])
        self.assertIn("第8句", batch_calls[-1])
        self.assertIn("Nhuận 1:", batched_out)
        self.assertIn("Nhuận 8:", batched_out)

        # 3. Pass 2 catches 2 dropped paragraphs (~65% len on a 6-para draft), bumps seed on retry,
        # and recovers via automatic half-split when retries stay truncated
        src_6 = "\n\n".join([f"第{i}段：蘭藍看着畫面。" for i in range(1, 7)])
        draft_6 = "\n\n".join(
            [f"Đoạn {i}: Lan Lam lặng lẽ quan sát chấm đỏ trên màn hình máy giám sát rồi lên tiếng cảnh báo đồng đội." for i in range(1, 7)]
        )
        split_calls = []

        def _mock_invoke_trunc_then_split(**kwargs):
            split_calls.append(dict(kwargs.get("sampling_options") or {}))
            draft_block = kwargs["user_prompt"].split("Bản dịch nháp cần biên tập:\n", 1)[1]
            paras = [p for p in draft_block.split("\n\n") if p.strip()]
            if len(paras) >= 5:
                # Simulate truncation dropping last 2 paragraphs on initial + retry
                return "\n\n".join(paras[:4])
            return "\n\n".join(p.replace("Đoạn ", "Sửa ") for p in paras)

        with (
            patch("app.translator._invoke_llm", side_effect=_mock_invoke_trunc_then_split),
            patch("app.translator.time.sleep"),
        ):
            recovered = polish_vietnamese_translation(
                draft_text=draft_6,
                source_text=src_6,
                source_lang="zh",
                provider="openai_compatible",
                model="gemma3:4b",
                base_url="http://localhost:11434/v1",
                api_key="ollama",
                sampling_options={"seed": 42, "temperature": 0.15},
            )

        # Call 0 (seed 42) truncated -> Call 1 retry (seed 43) truncated -> Half-split Calls 2 & 3 succeed
        self.assertEqual(len(split_calls), 4)
        self.assertEqual(split_calls[0].get("seed"), 42)
        self.assertEqual(split_calls[1].get("seed"), 43)
        self.assertGreaterEqual(split_calls[1].get("temperature", 0), 0.35)
        self.assertIn("Sửa 1:", recovered)
        self.assertIn("Sửa 6:", recovered)
