from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from app.cli.chat import run_chat_loop
from app.cli.display import (
    ProgressReporter,
    configure_stdio,
    emit_json,
    render_inspect,
    render_jobs,
    render_presets,
)
from app.cli.service import (
    CLI_PREFS_PATH,
    CliError,
    build_chapter_selection,
    export_job_to_file,
    inspect_or_load_file,
    prepare_file_job_start,
    resolve_export_target,
    resolve_job_target,
    resolve_notes_arg,
)
from app.config import DB_PATH, get_env_ai_config, get_model_presets
from app.storage import JobStorage
from app.worker import TranslationWorkerManager

SUBCOMMANDS = {"chat", "translate", "inspect", "export", "jobs", "reset", "presets"}


def _add_global_args(parser: argparse.ArgumentParser, *, is_subparser: bool = False) -> None:
    db_default = argparse.SUPPRESS if is_subparser else str(DB_PATH)
    prefs_default = argparse.SUPPRESS if is_subparser else str(CLI_PREFS_PATH)
    parser.add_argument(
        "--db",
        default=db_default,
        help="Đường dẫn file SQLite jobs.db (mặc định: data/jobs.db).",
    )
    parser.add_argument(
        "--prefs",
        default=prefs_default,
        help="Đường dẫn file lưu cấu hình CLI chat (mặc định: data/cli_prefs.json).",
    )


def _add_chat_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--quick", action="store_true", help="Bỏ qua menu cấu hình ban đầu, vào thẳng chat.")
    parser.add_argument("--preset", "--model", dest="preset", default=None, help="Chọn mô hình (preset ID hoặc tên model).")
    parser.add_argument("--lang", default=None, help="Ngôn ngữ gốc: auto, vi_convert, zh, en.")
    parser.add_argument("--genre", default=None, help="Thể loại truyện (mặc định từ cấu hình đã lưu).")
    parser.add_argument("--polish", default=None, help="Pass 2 nhuận sắc: none, gemma4_e2b, gemma4_e4b, default.")
    parser.add_argument("--no-footnotes", action="store_true", help="Tắt chú giải thuật ngữ.")
    parser.add_argument("--notes", default=None, help="Ghi chú nhân vật & quy tắc.")
    parser.add_argument("--notes-file", default=None, help="Đọc ghi chú nhân vật từ file UTF-8.")
    parser.add_argument("--max-words", type=int, default=None, help="Giới hạn từ/ký tự Hán mỗi lượt (0 = không giới hạn).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dichtruyen",
        description="Dịch Truyện Convert — CLI dịch file truyện & chat dịch văn bản (mặc định mở chat tương tác).",
    )
    _add_global_args(parser)
    sub = parser.add_subparsers(dest="command")

    # chat
    p_chat = sub.add_parser("chat", help="Mở giao diện chat dịch văn bản tương tác (mặc định).")
    _add_global_args(p_chat, is_subparser=True)
    _add_chat_args(p_chat)

    # translate
    p_tr = sub.add_parser("translate", help="Dịch file truyện (.pdf/.epub/.prc/.mobi/.doc/.docx/.txt).")
    _add_global_args(p_tr, is_subparser=True)
    p_tr.add_argument("file", help="Đường dẫn file truyện.")
    p_tr.add_argument("--preset", "--model", dest="preset", default=None, help="Preset ID hoặc tên model.")
    p_tr.add_argument("--lang", default="auto", help="Ngôn ngữ gốc: auto, vi_convert, zh, en.")
    p_tr.add_argument("--genre", default="auto", help="Thể loại truyện.")
    p_tr.add_argument("--polish", default=None, help="Pass 2 nhuận sắc: none, gemma4_e2b, gemma4_e4b, default.")
    p_tr.add_argument("--no-footnotes", action="store_true", help="Tắt chú giải.")
    p_tr.add_argument("--notes", default=None, help="Ghi chú nhân vật & quy tắc.")
    p_tr.add_argument("--notes-file", default=None, help="Đọc ghi chú nhân vật từ file UTF-8.")
    p_tr.add_argument("--from-chapter", type=int, default=None, help="Bắt đầu từ chương/mục số N (1-based).")
    p_tr.add_argument("--to-chapter", type=int, default=None, help="Dịch đến chương/mục số M (1-based).")
    p_tr.add_argument("--chapters", default=None, help="Biểu thức chọn chương (VD: 1-5,10,12-15).")
    p_tr.add_argument("--skip-chapters", default=None, help="Biểu thức bỏ qua chương (VD: 2,4-6).")
    p_tr.add_argument("--reset", action="store_true", help="Xóa tiến độ cũ và dịch lại từ đầu.")
    p_tr.add_argument("--force", action="store_true", help="Bỏ qua cảnh báo nếu tác vụ đang ở trạng thái running.")
    p_tr.add_argument("-o", "--output", default=None, help="Đường dẫn file xuất.")
    p_tr.add_argument("-f", "--format", dest="fmt", default=None, help="Định dạng xuất: pdf, epub, html, docx, prc, txt.")
    p_tr.add_argument("--no-export", action="store_true", help="Không tự xuất file sau khi dịch xong.")
    p_tr.add_argument("-q", "--quiet", action="store_true", help="Ẩn tiến độ chi tiết.")
    p_tr.add_argument("--json", dest="json_mode", action="store_true", help="Xuất kết quả dạng JSON.")

    # inspect
    p_in = sub.add_parser("inspect", help="Kiểm tra thông tin truyện & tiến độ đã dịch.")
    _add_global_args(p_in, is_subparser=True)
    p_in.add_argument("file", help="Đường dẫn file truyện.")
    p_in.add_argument("--json", dest="json_mode", action="store_true", help="Xuất kết quả dạng JSON.")

    # export
    p_ex = sub.add_parser("export", help="Xuất các chương đã dịch ra file.")
    _add_global_args(p_ex, is_subparser=True)
    p_ex.add_argument("target", help="Đường dẫn file truyện hoặc job_id.")
    p_ex.add_argument("-o", "--output", default=None, help="Đường dẫn file xuất.")
    p_ex.add_argument("-f", "--format", dest="fmt", default=None, help="Định dạng xuất: pdf, epub, html, docx, prc, txt.")
    p_ex.add_argument("--json", dest="json_mode", action="store_true", help="Xuất kết quả dạng JSON.")

    # jobs
    p_jobs = sub.add_parser("jobs", help="Liệt kê các tác vụ dịch trong SQLite.")
    _add_global_args(p_jobs, is_subparser=True)
    p_jobs.add_argument("--limit", type=int, default=20, help="Số lượng tác vụ tối đa (mặc định: 20).")
    p_jobs.add_argument("--all", dest="show_all", action="store_true", help="Hiển thị cả tác vụ đã ẩn khỏi lịch sử Web UI.")
    p_jobs.add_argument("--json", dest="json_mode", action="store_true", help="Xuất kết quả dạng JSON.")

    # reset
    p_rs = sub.add_parser("reset", help="Đặt lại toàn bộ tiến độ dịch của một truyện.")
    _add_global_args(p_rs, is_subparser=True)
    p_rs.add_argument("target", help="Đường dẫn file truyện hoặc job_id.")
    p_rs.add_argument("-y", "--yes", action="store_true", help="Xác nhận không cần hỏi lại.")
    p_rs.add_argument("--force", action="store_true", help="Bỏ qua cảnh báo nếu tác vụ đang ở trạng thái running.")
    p_rs.add_argument("--json", dest="json_mode", action="store_true", help="Xuất kết quả dạng JSON.")

    # presets
    p_pr = sub.add_parser("presets", help="Hiển thị các mô hình dịch đã cấu hình.")
    _add_global_args(p_pr, is_subparser=True)
    p_pr.add_argument("--json", dest="json_mode", action="store_true", help="Xuất kết quả dạng JSON.")

    return parser


def _normalize_argv(argv: list[str]) -> list[str]:
    """If no subcommand is passed, default to `chat` while keeping root --help intact."""
    if not argv:
        return ["chat"]
    if "-h" in argv or "--help" in argv:
        # Allow subcommand help (e.g. `translate --help`) to pass through untouched.
        return argv

    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok in {"--db", "--prefs"}:
            idx += 2
            continue
        if tok.startswith("--db=") or tok.startswith("--prefs="):
            idx += 1
            continue
        if tok in SUBCOMMANDS:
            return argv
        return [*argv[:idx], "chat", *argv[idx:]]

    return [*argv, "chat"]


def _get_storage(db_path: str) -> JobStorage:
    path = Path(db_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return JobStorage(db_path=path)


def _cmd_presets(args: argparse.Namespace) -> int:
    presets = get_model_presets(env_ai_config=get_env_ai_config())
    if args.json_mode:
        emit_json(
            {
                "presets": [
                    {
                        "id": p["id"],
                        "label": p["label"],
                        "provider": p["provider"],
                        "model": p["model"],
                        "prompt_profile": p["prompt_profile"],
                        "supported_source_langs": p["supported_source_langs"],
                        "supports_genre": p["supports_genre"],
                        "supports_footnotes": p["supports_footnotes"],
                        "hint": p["hint"],
                    }
                    for p in presets
                ]
            }
        )
    else:
        print(render_presets(presets))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    storage = _get_storage(args.db)
    info = inspect_or_load_file(
        storage,
        Path(args.file),
        create_if_missing=False,
        mutate_db=False,
    )
    if args.json_mode:
        emit_json(info)
    else:
        print(render_inspect(info))
    return 0


def _cmd_jobs(args: argparse.Namespace) -> int:
    storage = _get_storage(args.db)
    limit = max(1, int(args.limit))
    jobs = storage.list_jobs(limit=limit, include_hidden=bool(args.show_all))
    if args.json_mode:
        emit_json({"jobs": jobs})
    else:
        print(render_jobs(jobs))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    storage = _get_storage(args.db)
    job, input_path = resolve_job_target(storage, args.target)
    out_path, fmt = resolve_export_target(
        job,
        input_path=input_path,
        output_path=args.output,
        fmt=args.fmt,
    )
    result = export_job_to_file(storage, job, output_path=out_path, fmt=fmt)
    if args.json_mode:
        emit_json(result)
    else:
        print(
            f"✓ Đã xuất {result['exported_chapters']} chương ({result['format'].upper()}, "
            f"{result['bytes_written']:,} bytes) ra: {result['output_path']}"
        )
    return 0


def _cmd_reset(args: argparse.Namespace) -> int:
    storage = _get_storage(args.db)
    job, _ = resolve_job_target(storage, args.target)
    if job.get("status") == "running" and not args.force:
        raise CliError(
            "Tác vụ này đang ở trạng thái running. Dừng tác vụ trước hoặc thêm --force.",
            exit_code=2,
        )
    if not args.yes:
        if args.json_mode:
            raise CliError("Dùng -y/--yes khi chạy reset kèm --json.", exit_code=2)
        try:
            confirm = input(f"Đặt lại toàn bộ tiến độ của '{job.get('title')}' (job_id={job['id']})? [y/N]: ")
        except (EOFError, KeyboardInterrupt):
            print("\nĐã hủy.")
            return 0
        if confirm.strip().lower() not in {"y", "yes"}:
            print("Đã hủy.")
            return 0

    storage.reset_job(job["id"])
    payload = {"ok": True, "job_id": job["id"], "title": job.get("title") or ""}
    if args.json_mode:
        emit_json(payload)
    else:
        print(f"✓ Đã đặt lại tiến độ của '{payload['title']}' ({payload['job_id']}).")
    return 0


def _cmd_translate(args: argparse.Namespace) -> int:
    storage = _get_storage(args.db)
    input_path = Path(args.file).expanduser()
    notes_arg = resolve_notes_arg(args.notes, args.notes_file)

    info = inspect_or_load_file(storage, input_path, create_if_missing=True, mutate_db=True)
    job_id = info["job_id"]
    job = storage.get_job(job_id)
    if not job:
        raise CliError(f"Không thể tải tác vụ '{job_id}'.", exit_code=1)

    if job.get("status") == "running" and not args.force:
        raise CliError(
            "Tác vụ này đang chạy ở tiến trình khác (hoặc Web UI). "
            "Vui lòng tạm dừng ở đó hoặc thêm --force để chạy lại.",
            exit_code=2,
        )

    total_units = int(job["total_units"])
    selected_units, skipped_units = build_chapter_selection(
        total_units,
        from_chapter=args.from_chapter,
        to_chapter=args.to_chapter,
        chapters_expr=args.chapters,
        skip_expr=args.skip_chapters,
    )

    prep = prepare_file_job_start(
        job,
        model_preset=args.preset,
        source_lang=args.lang,
        genre=args.genre,
        polish_mode=args.polish,
        include_footnotes=False if args.no_footnotes else None,
        custom_notes=notes_arg,
    )

    out_path: Optional[Path] = None
    out_fmt: Optional[str] = None
    if not args.no_export:
        out_path, out_fmt = resolve_export_target(
            job,
            input_path=input_path,
            output_path=args.output,
            fmt=args.fmt,
        )

    if args.reset:
        storage.reset_job(job_id)

    storage.update_job_settings(
        job_id,
        source_lang=prep["effective_lang"],
        genre=prep["genre"],
        include_footnotes=prep["include_footnotes"],
        custom_notes=prep["custom_notes"],
        model_preset=prep["model_spec"]["id"],
        polish_mode=prep["effective_polish_mode"],
    )
    if skipped_units is not None:
        storage.update_job_status(job_id, skipped_units=skipped_units)

    storage.requeue_problem_chapters(job_id, include_translating=True)

    target_count = len(selected_units) if selected_units else total_units
    worker_manager = TranslationWorkerManager(storage)
    reporter = ProgressReporter(quiet=args.quiet, json_mode=args.json_mode)

    if info.get("resumed") and not args.reset:
        reporter.info(
            f"Tiếp tục phiên dịch cũ ({job_id}): đã dịch {info['completed_units']}/{total_units} mục."
        )
    else:
        reporter.info(
            f"Bắt đầu dịch '{job.get('title')}' ({job_id}) • {total_units} mục • "
            f"model={prep['model_spec']['model']}"
        )

    interrupt_state = {"count": 0}
    prev_handler = signal.getsignal(signal.SIGINT)

    def _on_sigint(signum, frame) -> None:
        interrupt_state["count"] += 1
        if interrupt_state["count"] == 1:
            reporter.info("\nĐang tạm dừng và lưu tiến độ... (nhấn Ctrl+C lần nữa để thoát ngay)")
            worker_manager.pause_job(job_id)
        else:
            signal.signal(signal.SIGINT, prev_handler)
            raise KeyboardInterrupt

    t0 = time.perf_counter()
    signal.signal(signal.SIGINT, _on_sigint)
    try:
        worker_manager.start_job(
            job_id,
            prep["resolved_key"],
            new_target_units=target_count,
            selected_units=selected_units,
            skipped_units=skipped_units,
            provider=prep["model_spec"]["provider"],
            model=prep["model_spec"]["model"],
            base_url=prep["model_spec"]["base_url"],
            model_preset=prep["model_spec"]["id"],
            polish_mode=prep["effective_polish_mode"],
            polish_api_key=prep["polish_api_key"],
        )

        while worker_manager.is_running(job_id):
            cur = storage.get_job(job_id) or {}
            sel = cur.get("selected_units") or []
            if sel:
                done_val = int(cur.get("selected_completed_units") or 0)
                total_val = len(sel)
            else:
                done_val = int(cur.get("completed_units") or 0)
                total_val = int(cur.get("target_units") or total_units)
            speed = worker_manager.get_live_speed(job_id)
            if speed is None:
                speed = cur.get("last_tokens_per_sec")
            reporter.update(
                done=done_val,
                total=total_val,
                elapsed_seconds=time.perf_counter() - t0,
                tokens_per_sec=speed,
                message=cur.get("status_message") or "Đang dịch...",
            )
            time.sleep(0.25)

        worker_manager.wait_job(job_id, timeout=5.0)
    except KeyboardInterrupt:
        reporter.finish("Đã buộc thoát. Tiến độ các chương đã hoàn tất vẫn được giữ trong SQLite.")
        return 130
    finally:
        signal.signal(signal.SIGINT, prev_handler)

    final_job = storage.get_job(job_id) or {}
    final_status = final_job.get("status") or "unknown"
    elapsed = round(time.perf_counter() - t0, 2)
    final_tps = final_job.get("last_tokens_per_sec")

    sel = final_job.get("selected_units") or []
    done_final = int(final_job.get("selected_completed_units") or 0) if sel else int(final_job.get("completed_units") or 0)
    total_final = len(sel) if sel else int(final_job.get("target_units") or total_units)
    reporter.update(
        done=done_final,
        total=total_final,
        elapsed_seconds=elapsed,
        tokens_per_sec=final_tps,
        message=final_job.get("status_message") or final_status,
    )

    export_result: Optional[dict[str, Any]] = None
    if final_status == "completed" and out_path is not None and out_fmt is not None:
        export_result = export_job_to_file(storage, final_job, output_path=out_path, fmt=out_fmt)
        reporter.finish(
            f"✓ Hoàn tất! Đã xuất {export_result['exported_chapters']} chương ra: {export_result['output_path']}"
        )
    elif final_status == "completed":
        reporter.finish(f"✓ Hoàn tất! ({done_final}/{total_final} mục, bỏ qua xuất file theo --no-export)")
    elif final_status == "paused" or interrupt_state["count"] > 0:
        reporter.finish(f"⏸ Đã tạm dừng ({done_final}/{total_final} mục). Chạy lại lệnh để tiếp tục.")
    else:
        err = final_job.get("error_message") or final_job.get("status_message") or "Lỗi không xác định."
        reporter.finish(f"✗ Thất bại: {err}")

    if args.json_mode:
        emit_json(
            {
                "job_id": job_id,
                "status": final_status,
                "title": final_job.get("title") or "",
                "completed_units": int(final_job.get("completed_units") or 0),
                "total_units": int(final_job.get("total_units") or total_units),
                "selected_units": sel,
                "selected_completed_units": int(final_job.get("selected_completed_units") or 0),
                "elapsed_seconds": elapsed,
                "tokens_per_sec": final_tps,
                "error_message": final_job.get("error_message") or "",
                "export": export_result,
            }
        )

    if final_status == "completed":
        return 0
    if final_status == "paused" or interrupt_state["count"] > 0:
        return 130
    return 1


def _cmd_chat(args: argparse.Namespace) -> int:
    notes_arg = resolve_notes_arg(args.notes, args.notes_file)
    overrides: dict[str, Any] = {}
    if args.preset is not None:
        overrides["model_preset"] = args.preset
    if args.lang is not None:
        overrides["source_lang"] = args.lang
    if args.genre is not None:
        overrides["genre"] = args.genre
    if args.polish is not None:
        overrides["polish_mode"] = args.polish
    if args.no_footnotes:
        overrides["include_footnotes"] = False
    if args.max_words is not None:
        overrides["max_words"] = args.max_words
    if notes_arg is not None:
        overrides["custom_notes"] = notes_arg

    return run_chat_loop(
        prefs_path=Path(args.prefs).expanduser(),
        skip_startup_menu=bool(args.quick),
        initial_overrides=overrides if overrides else None,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized = _normalize_argv(raw_argv)
    parser = build_parser()
    args = parser.parse_args(normalized)

    try:
        cmd = args.command or "chat"
        if cmd == "presets":
            return _cmd_presets(args)
        if cmd == "inspect":
            return _cmd_inspect(args)
        if cmd == "jobs":
            return _cmd_jobs(args)
        if cmd == "export":
            return _cmd_export(args)
        if cmd == "reset":
            return _cmd_reset(args)
        if cmd == "translate":
            return _cmd_translate(args)
        return _cmd_chat(args)
    except CliError as exc:
        if getattr(args, "json_mode", False):
            emit_json({"ok": False, "error": exc.message})
        else:
            print(f"Lỗi: {exc.message}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
