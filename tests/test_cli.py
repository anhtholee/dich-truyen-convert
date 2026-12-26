from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.cli.chat import ChatSettings, _WaitIndicator, handle_slash_command, run_chat_loop, run_startup_menu
from app.cli.main import main as cli_main
from app.cli.service import (
    AmbiguousPresetError,
    CliError,
    build_chapter_selection,
    load_cli_prefs,
    resolve_preset_by_name_or_id,
    save_cli_prefs,
)
from app.storage import JobStorage
from app.translator import TranslationChunkResult


def _sample_novel_text() -> str:
    return (
        "Chương 1: Khởi đầu\n\n"
        + ("Hắn tại trên núi tu luyện thập phần chăm chỉ. " * 6)
        + "\n\nChương 2: Lên đường\n\n"
        + ("Một thiếu niên bước xuống núi vào thành trì cổ kính. " * 6)
        + "\n\nChương 3: Tương ngộ\n\n"
        + ("Trong tửu lâu gặp được cố nhân năm xưa. " * 6)
    )


def _fake_translate_chunk(**kwargs):
    title = kwargs["title"]
    on_token = kwargs.get("on_token")
    text = f"Bản dịch mượt của {title}."
    if on_token:
        for tok in ("Bản dịch ", "mượt ", f"của {title}."):
            on_token(tok)
    return TranslationChunkResult(
        translated_title=title,
        translated_text=text,
        footnotes_text="Cố nhân: bạn cũ." if kwargs.get("include_footnotes") else "",
        glossary_updates={"characters": {}, "terms": {}},
    )


def _fake_book_meta(**kwargs):
    return (f"[VI] {kwargs['title']}", kwargs.get("author") or "")


class CliTests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            code = cli_main(argv)
        return code, out_buf.getvalue(), err_buf.getvalue()

    def test_resolve_preset_by_id_and_model_name(self):
        env_cfg = ("gemini", "gemini-2.5-flash", "")
        p_id = resolve_preset_by_name_or_id("gemma4_e4b", env_ai_config=env_cfg)
        self.assertEqual(p_id["id"], "gemma4_e4b")

        p_model = resolve_preset_by_name_or_id("GEMMA4:E4B", env_ai_config=env_cfg)
        self.assertEqual(p_model["id"], "gemma4_e4b")

        p_tail = resolve_preset_by_name_or_id("hy-mt1.5-1.8b", env_ai_config=env_cfg)
        self.assertEqual(p_tail["id"], "hy_mt_1_5")

        with self.assertRaises(CliError) as ctx:
            resolve_preset_by_name_or_id("nonexistent:99b", env_ai_config=env_cfg)
        self.assertIn("gemma4_e4b", ctx.exception.message)

        p_llama_id = resolve_preset_by_name_or_id("gemma4_e4b_llamacpp", env_ai_config=env_cfg)
        self.assertEqual(p_llama_id["id"], "gemma4_e4b_llamacpp")

        p_llama_model = resolve_preset_by_name_or_id("gemma-4-E4B-it", env_ai_config=env_cfg)
        self.assertEqual(p_llama_model["id"], "gemma4_e4b_llamacpp")

    def test_duplicate_model_name_disambiguation_in_cli_and_chat(self):
        env_cfg = ("gemini", "gemini-2.5-flash", "")

        def _dup_env(name: str, default: str = "") -> str:
            if name in {"GEMMA4_E4B_MODEL", "LLAMA_CPP_GEMMA4_E4B_MODEL"}:
                return "gemma4:e4b"
            return default

        with patch("app.config._read_env_var", side_effect=_dup_env):
            # 1. Exact preset IDs still resolve unambiguously
            self.assertEqual(resolve_preset_by_name_or_id("gemma4_e4b", env_ai_config=env_cfg)["id"], "gemma4_e4b")
            self.assertEqual(
                resolve_preset_by_name_or_id("gemma4_e4b_llamacpp", env_ai_config=env_cfg)["id"],
                "gemma4_e4b_llamacpp",
            )

            # 2. Shared model name raises AmbiguousPresetError with both backends
            with self.assertRaises(AmbiguousPresetError) as ctx:
                resolve_preset_by_name_or_id("gemma4:e4b", env_ai_config=env_cfg)
            match_ids = [m["id"] for m in ctx.exception.matches]
            self.assertEqual(match_ids, ["gemma4_e4b", "gemma4_e4b_llamacpp"])

            # 3. Interactive chat `/setmodel gemma4:e4b` opens filtered menu for only those 2 backends
            with tempfile.TemporaryDirectory() as tmp:
                prefs_path = Path(tmp) / "cli_prefs.json"
                settings = ChatSettings(model_preset="default")
                seen_choices: list[str] = []

                def _pick_llamacpp(title, options, current_value=None, input_fn=None):
                    seen_choices.extend(val for val, _ in options)
                    return "gemma4_e4b_llamacpp"

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    handle_slash_command(
                        "/setmodel gemma4:e4b",
                        settings,
                        {"last_output": ""},
                        prefs_path,
                        pick_fn=_pick_llamacpp,
                    )
                self.assertEqual(seen_choices, ["gemma4_e4b", "gemma4_e4b_llamacpp"])
                self.assertEqual(settings.model_preset, "gemma4_e4b_llamacpp")

                # 4. Non-interactive `translate --preset gemma4:e4b` exits cleanly with code 2 & lists IDs
                book = Path(tmp) / "dup_test.txt"
                book.write_text(_sample_novel_text(), encoding="utf-8")
                code, _, err = self._run_cli(
                    ["--db", str(Path(tmp) / "jobs.db"), "translate", str(book), "--preset", "gemma4:e4b"]
                )
                self.assertEqual(code, 2)
                self.assertIn("gemma4_e4b", err)
                self.assertIn("gemma4_e4b_llamacpp", err)

    def test_build_chapter_selection_validation(self):
        sel, skip = build_chapter_selection(10, from_chapter=2, to_chapter=4, skip_expr="3")
        self.assertEqual(sel, [2, 3, 4])
        self.assertEqual(skip, [3])

        sel2, skip2 = build_chapter_selection(10, chapters_expr="1,5-7")
        self.assertEqual(sel2, [1, 5, 6, 7])
        self.assertIsNone(skip2)

        with self.assertRaises(CliError):
            build_chapter_selection(10, from_chapter=1, chapters_expr="1-2")
        with self.assertRaises(CliError):
            build_chapter_selection(10, from_chapter=5, to_chapter=2)
        with self.assertRaises(CliError):
            build_chapter_selection(10, from_chapter=1, to_chapter=99)

    def test_presets_command_text_and_json(self):
        code, out, err = self._run_cli(["presets"])
        self.assertEqual(code, 0, err)
        self.assertIn("gemma4_e2b", out)
        self.assertIn("gemma4_e4b", out)
        self.assertIn("hy_mt_1_5", out)

        code_j, out_j, _ = self._run_cli(["presets", "--json"])
        self.assertEqual(code_j, 0)
        data = json.loads(out_j)
        ids = [p["id"] for p in data["presets"]]
        self.assertIn("default", ids)
        self.assertIn("gemma4_e4b", ids)

    def test_file_cli_inspect_translate_export_jobs_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "jobs.db"
            book_path = root / "truyen_test.txt"
            notes_path = root / "notes.txt"
            book_path.write_text(_sample_novel_text(), encoding="utf-8")
            notes_path.write_text("Lâm Phong = Lâm Phong", encoding="utf-8")

            # 1. Inspect new file (does not create DB job)
            code, out, err = self._run_cli(["--db", str(db_path), "inspect", str(book_path), "--json"])
            self.assertEqual(code, 0, err)
            info = json.loads(out)
            self.assertFalse(info["resumed"])
            self.assertEqual(info["total_units"], 3)
            self.assertEqual(info["completed_units"], 0)

            # 2. Translate chapters 1-2 with auto-export (--no-export first? No, test default auto-export)
            with (
                patch("app.worker.translate_chunk_with_retry", side_effect=_fake_translate_chunk),
                patch("app.worker.translate_book_metadata", side_effect=_fake_book_meta),
            ):
                code, out, err = self._run_cli(
                    [
                        "--db", str(db_path),
                        "translate", str(book_path),
                        "--preset", "gemma4:e2b",
                        "--lang", "vi_convert",
                        "--genre", "tien_hiep",
                        "--from-chapter", "1",
                        "--to-chapter", "2",
                        "--notes-file", str(notes_path),
                        "--json",
                    ]
                )
            self.assertEqual(code, 0, err)
            res = json.loads(out)
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["completed_units"], 2)
            self.assertEqual(res["selected_units"], [1, 2])
            self.assertIsNotNone(res["export"])
            auto_export_path = root / "truyen_test_vi.txt"
            self.assertTrue(auto_export_path.exists())
            exported_text = auto_export_path.read_text(encoding="utf-8")
            self.assertIn("Bản dịch mượt của Chương 1", exported_text)
            self.assertIn("Bản dịch mượt của Chương 2", exported_text)

            job_id = res["job_id"]

            # 3. Inspect same file again -> shows resumed progress (2/3)
            code, out, err = self._run_cli(["--db", str(db_path), "inspect", str(book_path), "--json"])
            self.assertEqual(code, 0, err)
            resumed_info = json.loads(out)
            self.assertTrue(resumed_info["resumed"])
            self.assertEqual(resumed_info["completed_units"], 2)
            self.assertEqual(resumed_info["next_unit"], 3)

            # 4. Hide from history and check `jobs` vs `jobs --all`
            storage = JobStorage(db_path=db_path)
            storage.hide_job_from_history(job_id)

            code, out, _ = self._run_cli(["--db", str(db_path), "jobs", "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["jobs"], [])

            code, out, _ = self._run_cli(["--db", str(db_path), "jobs", "--all", "--json"])
            self.assertEqual(code, 0)
            all_jobs = json.loads(out)["jobs"]
            self.assertEqual(len(all_jobs), 1)
            self.assertTrue(all_jobs[0]["hidden_in_history"])

            # 5. Export by job_id to explicit path
            custom_out = root / "out" / "manual.txt"
            code, out, err = self._run_cli(
                ["--db", str(db_path), "export", job_id, "-o", str(custom_out), "-f", "txt", "--json"]
            )
            self.assertEqual(code, 0, err)
            self.assertTrue(custom_out.exists())
            self.assertEqual(json.loads(out)["exported_chapters"], 2)

            # 6. Running-job guard blocks translate without --force
            storage.update_job_status(job_id, status="running")
            code, out, err = self._run_cli(
                ["--db", str(db_path), "translate", str(book_path), "--preset", "gemma4_e2b", "--no-export"]
            )
            self.assertNotEqual(code, 0)
            self.assertIn("--force", err + out)

            # 7. --force bypasses guard and --no-export skips writing file
            with (
                patch("app.worker.translate_chunk_with_retry", side_effect=_fake_translate_chunk),
                patch("app.worker.translate_book_metadata", side_effect=_fake_book_meta),
            ):
                code, out, err = self._run_cli(
                    [
                        "--db", str(db_path),
                        "translate", str(book_path),
                        "--preset", "gemma4_e2b",
                        "--force",
                        "--no-export",
                        "--json",
                    ]
                )
            self.assertEqual(code, 0, err)
            res_full = json.loads(out)
            self.assertEqual(res_full["completed_units"], 3)
            self.assertIsNone(res_full["export"])

            # 8. Reset -y clears progress
            code, out, err = self._run_cli(["--db", str(db_path), "reset", job_id, "-y", "--json"])
            self.assertEqual(code, 0, err)
            self.assertTrue(json.loads(out)["ok"])
            self.assertEqual(storage.get_job(job_id)["completed_units"], 0)

    def test_file_cli_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "jobs.db"
            bad_ext = root / "malware.exe"
            bad_ext.write_bytes(b"MZ1234")

            code, _, err = self._run_cli(["--db", str(db_path), "inspect", str(bad_ext)])
            self.assertEqual(code, 2)
            self.assertIn("chưa được hỗ trợ", err)

            code, _, err = self._run_cli(["--db", str(db_path), "inspect", str(root / "missing.txt")])
            self.assertEqual(code, 2)
            self.assertIn("Không tìm thấy file", err)

            txt = root / "valid.txt"
            txt.write_text(_sample_novel_text(), encoding="utf-8")
            code, _, err = self._run_cli(
                ["--db", str(db_path), "translate", str(txt), "--preset", "invalid_model"]
            )
            self.assertEqual(code, 2)
            self.assertIn("Không tìm thấy mô hình", err)

    def test_chat_slash_commands_and_prefs_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefs_path = root / "cli_prefs.json"
            save_path = root / "saved_translation.txt"
            settings = ChatSettings(model_preset="default", source_lang="auto", genre="auto", max_words=5000)
            state = {"last_output": ""}

            def _fake_pick(title, options, current_value=None, input_fn=None):
                # Pick gemma4_e4b when /setmodel menu opens
                for val, _ in options:
                    if val == "gemma4_e4b":
                        return val
                return options[0][0]

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                # /setmodel by model name
                self.assertTrue(
                    handle_slash_command("/setmodel gemma4:e2b", settings, state, prefs_path, pick_fn=_fake_pick)
                )
                self.assertEqual(settings.model_preset, "gemma4_e2b")

                # /setmodel without arg opens menu -> selects gemma4_e4b
                self.assertTrue(
                    handle_slash_command("/setmodel", settings, state, prefs_path, pick_fn=_fake_pick)
                )
                self.assertEqual(settings.model_preset, "gemma4_e4b")

                handle_slash_command("/setlang zh", settings, state, prefs_path, pick_fn=_fake_pick)
                handle_slash_command("/setgenre tien_hiep", settings, state, prefs_path, pick_fn=_fake_pick)
                handle_slash_command("/setfootnotes off", settings, state, prefs_path, pick_fn=_fake_pick)
                handle_slash_command("/setlimit 5", settings, state, prefs_path, pick_fn=_fake_pick)
                handle_slash_command("/setnotes 隗辛 = Ngỗi Tân", settings, state, prefs_path, pick_fn=_fake_pick)
                handle_slash_command("/settings", settings, state, prefs_path, pick_fn=_fake_pick)
                handle_slash_command("/help", settings, state, prefs_path, pick_fn=_fake_pick)

                state["last_output"] = "Xin chào thế giới"
                handle_slash_command(f"/save {save_path}", settings, state, prefs_path, pick_fn=_fake_pick)
                self.assertFalse(
                    handle_slash_command("/exit", settings, state, prefs_path, pick_fn=_fake_pick)
                )

            self.assertEqual(save_path.read_text(encoding="utf-8"), "Xin chào thế giới")
            loaded = load_cli_prefs(prefs_path)
            self.assertEqual(loaded["model_preset"], "gemma4_e4b")
            self.assertEqual(loaded["source_lang"], "zh")
            self.assertEqual(loaded["genre"], "tien_hiep")
            self.assertFalse(loaded["include_footnotes"])
            self.assertEqual(loaded["max_words"], 5)
            self.assertEqual(loaded["custom_notes"], "隗辛 = Ngỗi Tân")

    def test_chat_loop_limit_streaming_and_startup_menu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefs_path = root / "cli_prefs.json"
            save_cli_prefs(
                {
                    "model_preset": "gemma4_e2b",
                    "source_lang": "vi_convert",
                    "genre": "auto",
                    "polish_mode": "",
                    "include_footnotes": True,
                    "max_words": 4,
                    "custom_notes": "",
                },
                prefs_path,
            )

            # Startup menu: pick "lang" -> "zh", then pick "start"
            menu_choices = iter(["lang", "zh", "start"])

            def _menu_pick(title, options, current_value=None, input_fn=None):
                return next(menu_choices)

            settings = ChatSettings.from_dict(load_cli_prefs(prefs_path))
            buf_menu = io.StringIO()
            with contextlib.redirect_stdout(buf_menu):
                started = run_startup_menu(settings, prefs_path, pick_fn=_menu_pick)
            self.assertTrue(started)
            self.assertEqual(settings.source_lang, "zh")

            # Chat loop with --quick semantics:
            # 1) Text over limit (4 words) -> rejected cleanly
            # 2) /setlimit unlimited -> disables limit
            # 3) Translates text with streaming delta + footer
            # 4) /exit
            inputs = iter(
                [
                    "mot hai ba bon nam sau bay tam",
                    "/setlimit unlimited",
                    "mot hai ba bon nam sau bay tam",
                    "/exit",
                ]
            )
            buf = io.StringIO()
            with (
                contextlib.redirect_stdout(buf),
                patch("app.translator.translate_chunk_with_retry", side_effect=_fake_translate_chunk),
            ):
                code = run_chat_loop(
                    prefs_path=prefs_path,
                    skip_startup_menu=True,
                    initial_overrides={"source_lang": "vi_convert"},
                    input_fn=lambda _prompt: next(inputs),
                )
            self.assertEqual(code, 0)
            output = buf.getvalue()
            self.assertIn("vượt giới hạn 4", output)
            self.assertIn("Không giới hạn", output)
            self.assertIn("Bản dịch mượt của Văn bản.", output)
            self.assertIn("Hoàn tất", output)

    def test_wait_indicator_animation_and_clear(self):
        import time

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            spinner = _WaitIndicator(enabled=True, start_time=time.perf_counter())
            spinner.render()
            spinner.render()
            spinner.render()
            spinner.set_label("Đang chờ mô hình Pass 2")
            spinner.clear()
        raw = buf.getvalue()
        self.assertIn("Đang chờ mô hình phản hồi", raw)
        self.assertIn("Đang chờ mô hình Pass 2", raw)
        self.assertIn("\r", raw)
        self.assertTrue(raw.endswith("\r"))

    def test_chat_save_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefs_path = Path(tmp) / "cli_prefs.json"
            out_path = Path(tmp) / "out.txt"
            out_path.write_text("OLD", encoding="utf-8")
            settings = ChatSettings(model_preset="default")
            state = {"last_output": "NEW"}

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                # Reject overwrite when user answers 'n'
                handle_slash_command(
                    f"/save {out_path}",
                    settings,
                    state,
                    prefs_path,
                    input_fn=lambda _p: "n",
                )
                self.assertEqual(out_path.read_text(encoding="utf-8"), "OLD")

                # Allow overwrite with -f
                handle_slash_command(
                    f"/save -f {out_path}",
                    settings,
                    state,
                    prefs_path,
                    input_fn=lambda _p: "n",
                )
                self.assertEqual(out_path.read_text(encoding="utf-8"), "NEW")


if __name__ == "__main__":
    unittest.main()
