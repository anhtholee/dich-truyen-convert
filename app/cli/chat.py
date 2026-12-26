from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from app.cli.display import format_duration, format_int, format_speed, render_settings_lines
from app.cli.service import (
    CLI_PREFS_PATH,
    AmbiguousPresetError,
    CliError,
    load_cli_prefs,
    prepare_text_translation,
    resolve_notes_arg,
    resolve_preset_by_name_or_id,
    save_cli_prefs,
)
from app.config import VALID_POLISH_MODES, get_env_ai_config, get_model_presets, get_text_translation_max_words
from app.security import redact_sensitive_error
from app.translator import GENRE_LABELS, SOURCE_LANG_LABELS, translate_text

SLASH_COMMANDS: tuple[str, ...] = (
    "/setmodel",
    "/setlang",
    "/setgenre",
    "/setpolish",
    "/setfootnotes",
    "/setnotes",
    "/setlimit",
    "/settings",
    "/menu",
    "/copy",
    "/save",
    "/clear",
    "/help",
    "/exit",
    "/quit",
)

POLISH_LABELS: dict[str, str] = {
    "": "Không (Tắt)",
    "gemma4_e2b": "Gemma 4 E2B (Ollama Local)",
    "gemma4_e4b": "Gemma 4 E4B (Ollama Local)",
    "gemma4_e4b_llamacpp": "Gemma 4 E4B (llama.cpp Local)",
    "default": "Mô hình mặc định (.env)",
}


@dataclass
class ChatSettings:
    model_preset: str = "default"
    source_lang: str = "auto"
    genre: str = "auto"
    polish_mode: str = ""
    include_footnotes: bool = True
    max_words: int = 5000
    custom_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_preset": self.model_preset,
            "source_lang": self.source_lang,
            "genre": self.genre,
            "polish_mode": self.polish_mode,
            "include_footnotes": bool(self.include_footnotes),
            "max_words": int(self.max_words),
            "custom_notes": self.custom_notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChatSettings":
        return cls(
            model_preset=str(data.get("model_preset") or "default"),
            source_lang=str(data.get("source_lang") or "auto"),
            genre=str(data.get("genre") or "auto"),
            polish_mode=str(data.get("polish_mode") or ""),
            include_footnotes=bool(data.get("include_footnotes", True)),
            max_words=int(data.get("max_words", get_text_translation_max_words())),
            custom_notes=str(data.get("custom_notes") or ""),
        )


def _has_prompt_toolkit() -> bool:
    try:
        import prompt_toolkit  # noqa: F401
        return True
    except Exception:
        return False


def _is_interactive_tty() -> bool:
    return bool(
        getattr(sys.stdin, "isatty", lambda: False)()
        and getattr(sys.stdout, "isatty", lambda: False)()
    )


def _pick_with_prompt_toolkit(
    title: str,
    options: list[tuple[str, str]],
    *,
    current_value: Optional[str] = None,
) -> Optional[str]:
    from prompt_toolkit.application import Application
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.styles import Style

    index = 0
    if current_value is not None:
        for i, (val, _) in enumerate(options):
            if val == current_value:
                index = i
                break

    state = {"idx": index, "result": None}
    kb = KeyBindings()

    @kb.add("up")
    @kb.add("k")
    def _up(event) -> None:
        state["idx"] = (state["idx"] - 1) % len(options)

    @kb.add("down")
    @kb.add("j")
    def _down(event) -> None:
        state["idx"] = (state["idx"] + 1) % len(options)

    @kb.add("enter")
    def _enter(event) -> None:
        state["result"] = options[state["idx"]][0]
        event.app.exit()

    @kb.add("escape")
    @kb.add("c-c")
    def _cancel(event) -> None:
        state["result"] = None
        event.app.exit()

    def _get_text() -> FormattedText:
        frags: list[tuple[str, str]] = [
            ("class:title", f"{title}\n"),
            ("class:hint", "  (↑/↓ di chuyển • Enter chọn • Esc hủy)\n"),
        ]
        for i, (val, label) in enumerate(options):
            is_sel = i == state["idx"]
            mark = " (hiện tại)" if (current_value is not None and val == current_value and val != "start") else ""
            prefix = " ❯ " if is_sel else "   "
            style = "class:selected" if is_sel else "class:item"
            frags.append((style, f"{prefix}{label}{mark}\n"))
        return FormattedText(frags)

    style = Style.from_dict(
        {
            "title": "bold cyan",
            "hint": "fg:#888888",
            "selected": "bold reverse green",
            "item": "",
        }
    )
    app = Application(
        layout=Layout(Window(content=FormattedTextControl(_get_text))),
        key_bindings=kb,
        style=style,
        full_screen=False,
    )
    app.run()
    return state["result"]


def pick_option(
    title: str,
    options: list[tuple[str, str]],
    *,
    current_value: Optional[str] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> Optional[str]:
    """Select an option via arrow keys (prompt_toolkit) or numbered stdin fallback."""
    if not options:
        return None
    if input_fn is None and _is_interactive_tty() and _has_prompt_toolkit():
        return _pick_with_prompt_toolkit(title, options, current_value=current_value)

    reader = input_fn or input
    print(f"\n{title}")
    for i, (val, label) in enumerate(options, start=1):
        mark = " *" if (current_value is not None and val == current_value) else ""
        print(f"  {i}. {label}{mark}")
    try:
        raw = reader("Chọn số (Enter/q để hủy): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not raw or raw.lower() in {"q", "0", "cancel"}:
        return None
    try:
        idx = int(raw)
    except ValueError:
        print("Lựa chọn không hợp lệ.")
        return None
    if 1 <= idx <= len(options):
        return options[idx - 1][0]
    print("Số thứ tự nằm ngoài danh sách.")
    return None


def _get_model_label(preset_id: str) -> str:
    try:
        p = resolve_preset_by_name_or_id(preset_id, env_ai_config=get_env_ai_config())
        return f"{p['label']}"
    except CliError:
        return preset_id


def _prompt_single_line(prompt_text: str, *, input_fn: Optional[Callable[[str], str]] = None) -> Optional[str]:
    reader = input_fn or input
    try:
        return reader(prompt_text)
    except (EOFError, KeyboardInterrupt):
        return None


def _edit_model(
    settings: ChatSettings,
    *,
    pick_fn=pick_option,
    input_fn=None,
    candidates: Optional[list[dict[str, Any]]] = None,
    title: str = "Chọn mô hình dịch:",
) -> bool:
    presets = candidates if candidates is not None else get_model_presets(env_ai_config=get_env_ai_config())
    opts = [(p["id"], f"{p['id']:<20} — {p['label']}") for p in presets]
    chosen = pick_fn(title, opts, current_value=settings.model_preset, input_fn=input_fn)
    if chosen is None:
        return False
    settings.model_preset = chosen
    print(f"✓ Đã chọn mô hình: {chosen} — {_get_model_label(chosen)}")
    return True


def _edit_lang(settings: ChatSettings, *, pick_fn=pick_option, input_fn=None) -> bool:
    opts = [(code, f"{code:<11} — {label}") for code, label in SOURCE_LANG_LABELS.items()]
    chosen = pick_fn("Chọn ngôn ngữ gốc:", opts, current_value=settings.source_lang, input_fn=input_fn)
    if chosen is None:
        return False
    settings.source_lang = chosen
    print(f"✓ Đã chọn ngôn ngữ gốc: {chosen} ({SOURCE_LANG_LABELS[chosen]})")
    return True


def _edit_genre(settings: ChatSettings, *, pick_fn=pick_option, input_fn=None) -> bool:
    opts = [(code, f"{code:<16} — {label}") for code, label in GENRE_LABELS.items()]
    chosen = pick_fn("Chọn thể loại truyện:", opts, current_value=settings.genre, input_fn=input_fn)
    if chosen is None:
        return False
    settings.genre = chosen
    print(f"✓ Đã chọn thể loại: {chosen} ({GENRE_LABELS[chosen]})")
    return True


def _edit_polish(settings: ChatSettings, *, pick_fn=pick_option, input_fn=None) -> bool:
    opts = [("", POLISH_LABELS[""])]
    for mode in sorted(VALID_POLISH_MODES):
        opts.append((mode, POLISH_LABELS.get(mode, mode)))
    chosen = pick_fn(
        "Chọn chế độ Pass 2 nhuận sắc (dùng với HY-MT1.5):",
        opts,
        current_value=settings.polish_mode,
        input_fn=input_fn,
    )
    if chosen is None:
        return False
    settings.polish_mode = chosen
    print(f"✓ Pass 2 nhuận sắc: {POLISH_LABELS.get(chosen, chosen)}")
    if chosen:
        try:
            spec = resolve_preset_by_name_or_id(settings.model_preset, env_ai_config=get_env_ai_config())
            if spec.get("prompt_profile") != "hunyuan_mt":
                print("  Lưu ý: Pass 2 chỉ được kích hoạt khi mô hình chính là Hunyuan MT 1.5 (hy_mt_1_5).")
        except CliError:
            pass
    return True


def _edit_footnotes(settings: ChatSettings, *, pick_fn=pick_option, input_fn=None) -> bool:
    opts = [("on", "Bật chú giải (footnotes)"), ("off", "Tắt chú giải")]
    current = "on" if settings.include_footnotes else "off"
    chosen = pick_fn("Chú giải thuật ngữ:", opts, current_value=current, input_fn=input_fn)
    if chosen is None:
        return False
    settings.include_footnotes = chosen == "on"
    print(f"✓ Chú giải: {'Bật' if settings.include_footnotes else 'Tắt'}")
    return True


def _parse_limit_value(raw: str) -> int:
    clean = (raw or "").strip().lower()
    if clean in {"0", "unlimited", "none", "off", "inf"}:
        return 0
    val = int(clean)
    if val < 0:
        raise ValueError("Giới hạn phải >= 0 (hoặc 'unlimited').")
    return val


def _edit_limit(settings: ChatSettings, *, input_fn=None) -> bool:
    cur = "không giới hạn" if settings.max_words <= 0 else f"{format_int(settings.max_words)} từ/ký tự Hán"
    raw = _prompt_single_line(
        f"Giới hạn từ/ký tự Hán mỗi lượt (hiện tại: {cur}; nhập số, hoặc 0/unlimited): ",
        input_fn=input_fn,
    )
    if raw is None or not raw.strip():
        return False
    try:
        settings.max_words = _parse_limit_value(raw)
    except ValueError:
        print("Giá trị không hợp lệ. Vui lòng nhập số nguyên >= 0 hoặc 'unlimited'.")
        return False
    label = "Không giới hạn" if settings.max_words <= 0 else f"{format_int(settings.max_words)} từ/ký tự Hán"
    print(f"✓ Giới hạn văn bản: {label}")
    return True


def _edit_notes(settings: ChatSettings, *, input_fn=None) -> bool:
    raw = _prompt_single_line(
        "Nhập ghi chú nhân vật/quy tắc (nhập 'clear' để xóa, '@đường_dẫn' để đọc file, Enter để giữ nguyên): ",
        input_fn=input_fn,
    )
    if raw is None or not raw.strip():
        return False
    clean = raw.strip()
    if clean.lower() == "clear":
        settings.custom_notes = ""
        print("✓ Đã xóa ghi chú nhân vật.")
        return True
    try:
        if clean.startswith("@"):
            loaded = resolve_notes_arg(None, clean[1:].strip())
        else:
            loaded = resolve_notes_arg(clean, None)
    except CliError as exc:
        print(f"Lỗi: {exc.message}")
        return False
    settings.custom_notes = loaded or ""
    print(f"✓ Đã cập nhật ghi chú ({len(settings.custom_notes)} ký tự).")
    return True


def run_startup_menu(
    settings: ChatSettings,
    prefs_path: Path = CLI_PREFS_PATH,
    *,
    pick_fn=pick_option,
    input_fn=None,
) -> bool:
    """Display interactive settings menu before entering chat. Returns False if user cancels."""
    while True:
        model_label = _get_model_label(settings.model_preset)
        limit_label = "Không giới hạn" if settings.max_words <= 0 else f"{format_int(settings.max_words)} từ"
        notes_label = f"{len(settings.custom_notes)} ký tự" if settings.custom_notes else "Trống"
        options = [
            ("start", "▶ Bắt đầu dịch (Start chat)"),
            ("model", f"Mô hình        : {settings.model_preset} — {model_label}"),
            ("lang", f"Ngôn ngữ gốc   : {settings.source_lang} ({SOURCE_LANG_LABELS.get(settings.source_lang, settings.source_lang)})"),
            ("genre", f"Thể loại       : {settings.genre} ({GENRE_LABELS.get(settings.genre, settings.genre)})"),
            ("polish", f"Pass 2 nhuận sắc: {POLISH_LABELS.get(settings.polish_mode, settings.polish_mode)}"),
            ("footnotes", f"Chú giải (FN)  : {'Bật' if settings.include_footnotes else 'Tắt'}"),
            ("limit", f"Giới hạn từ    : {limit_label}"),
            ("notes", f"Ghi chú NV     : {notes_label}"),
            ("exit", "Thoát"),
        ]
        choice = pick_fn("═══ Dịch Truyện Convert — Cấu hình phiên chat ═══", options, input_fn=input_fn)
        if choice is None or choice == "exit":
            return False
        if choice == "start":
            save_cli_prefs(settings.to_dict(), prefs_path)
            return True

        changed = False
        if choice == "model":
            changed = _edit_model(settings, pick_fn=pick_fn, input_fn=input_fn)
        elif choice == "lang":
            changed = _edit_lang(settings, pick_fn=pick_fn, input_fn=input_fn)
        elif choice == "genre":
            changed = _edit_genre(settings, pick_fn=pick_fn, input_fn=input_fn)
        elif choice == "polish":
            changed = _edit_polish(settings, pick_fn=pick_fn, input_fn=input_fn)
        elif choice == "footnotes":
            changed = _edit_footnotes(settings, pick_fn=pick_fn, input_fn=input_fn)
        elif choice == "limit":
            changed = _edit_limit(settings, input_fn=input_fn)
        elif choice == "notes":
            changed = _edit_notes(settings, input_fn=input_fn)
        if changed:
            save_cli_prefs(settings.to_dict(), prefs_path)


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    """Copy UTF-8 text to the OS clipboard using platform tools or pywin32."""
    if not text:
        return False, "Chưa có bản dịch nào để sao chép."
    if sys.platform == "win32":
        try:
            import win32clipboard  # type: ignore

            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
            finally:
                win32clipboard.CloseClipboard()
            return True, "Đã sao chép bản dịch vào clipboard."
        except Exception:
            try:
                subprocess.run(
                    ["clip"],
                    input=text.encode("utf-16le"),
                    check=True,
                    timeout=5,
                )
                return True, "Đã sao chép bản dịch vào clipboard."
            except Exception as exc:
                return False, f"Không thể sao chép vào clipboard: {redact_sensitive_error(str(exc))}"
    if sys.platform == "darwin" and shutil.which("pbcopy"):
        try:
            subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True, timeout=5)
            return True, "Đã sao chép bản dịch vào clipboard."
        except Exception as exc:
            return False, f"Không thể sao chép vào clipboard: {redact_sensitive_error(str(exc))}"
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode("utf-8"), check=True, timeout=5)
                return True, "Đã sao chép bản dịch vào clipboard."
            except Exception as exc:
                return False, f"Không thể sao chép vào clipboard: {redact_sensitive_error(str(exc))}"
    return False, "Không tìm thấy công cụ clipboard trên hệ thống. Dùng `/save <file>` để lưu."


def print_chat_help() -> None:
    print(
        "\nLệnh trong phiên chat:\n"
        "  /setmodel [tên|id]       Đổi mô hình dịch (VD: /setmodel gemma4:e4b) hoặc mở menu\n"
        "  /setlang [mã]            Đổi ngôn ngữ gốc (auto, vi_convert, zh, en) hoặc mở menu\n"
        "  /setgenre [mã]           Đổi thể loại hoặc mở menu\n"
        "  /setpolish [chế độ]      Đổi Pass 2 (none, gemma4_e2b, gemma4_e4b, default) hoặc mở menu\n"
        "  /setfootnotes [on|off]   Bật/tắt chú giải\n"
        "  /setnotes [nd|clear|@f]  Đặt/xóa/đọc ghi chú nhân vật từ file\n"
        "  /setlimit [số|unlimited] Đặt giới hạn từ/ký tự Hán (0 hoặc unlimited = không giới hạn)\n"
        "  /settings [edit]         Xem cấu hình hiện tại (hoặc mở lại menu cấu hình)\n"
        "  /menu                    Mở lại menu cấu hình\n"
        "  /copy                    Sao chép bản dịch gần nhất vào clipboard\n"
        "  /save [-f] <đường_dẫn>   Lưu bản dịch gần nhất ra file UTF-8 (-f để ghi đè)\n"
        "  /clear                   Xóa màn hình terminal\n"
        "  /help                    Hiện hướng dẫn này\n"
        "  /exit | /quit            Thoát\n"
        "\nMẹo nhập liệu: Dán nhiều đoạn văn vẫn giữ nguyên 1 lượt; Enter để dịch; Alt+Enter / Ctrl+J để xuống dòng.\n"
    )


def handle_slash_command(
    raw: str,
    settings: ChatSettings,
    state: dict[str, Any],
    prefs_path: Path,
    *,
    pick_fn=pick_option,
    input_fn=None,
) -> bool:
    """Process a slash command. Returns False if chat should exit."""
    stripped = raw.strip()
    parts = stripped.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/exit", "/quit"}:
        return False

    if cmd == "/help":
        print_chat_help()
        return True

    if cmd == "/clear":
        if _is_interactive_tty() and _has_prompt_toolkit():
            try:
                from prompt_toolkit.shortcuts import clear as ptk_clear

                ptk_clear()
                return True
            except Exception:
                pass
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()
        return True

    if cmd == "/menu" or (cmd == "/settings" and arg.lower() == "edit"):
        run_startup_menu(settings, prefs_path, pick_fn=pick_fn, input_fn=input_fn)
        return True

    if cmd == "/settings":
        print("\nCấu hình hiện tại:")
        for line in render_settings_lines(
            model_preset=settings.model_preset,
            model_label=_get_model_label(settings.model_preset),
            source_lang=settings.source_lang,
            genre=settings.genre,
            polish_mode=settings.polish_mode,
            include_footnotes=settings.include_footnotes,
            max_words=settings.max_words,
            custom_notes=settings.custom_notes,
        ):
            print(line)
        print()
        return True

    if cmd == "/setmodel":
        if arg:
            try:
                spec = resolve_preset_by_name_or_id(arg, env_ai_config=get_env_ai_config())
            except AmbiguousPresetError as exc:
                print(f"Có nhiều backend trùng tên '{arg}' — vui lòng chọn:")
                if _edit_model(
                    settings,
                    pick_fn=pick_fn,
                    input_fn=input_fn,
                    candidates=exc.matches,
                    title=f"Chọn backend cho '{arg}':",
                ):
                    save_cli_prefs(settings.to_dict(), prefs_path)
                return True
            except CliError as exc:
                print(f"Lỗi: {exc.message}")
                return True
            settings.model_preset = spec["id"]
            save_cli_prefs(settings.to_dict(), prefs_path)
            print(f"✓ Đã đổi mô hình sang: {spec['id']} — {spec['label']}")
        elif _edit_model(settings, pick_fn=pick_fn, input_fn=input_fn):
            save_cli_prefs(settings.to_dict(), prefs_path)
        return True

    if cmd == "/setlang":
        if arg:
            code = arg.lower()
            if code not in SOURCE_LANG_LABELS:
                print(f"Lỗi: Ngôn ngữ '{arg}' không hợp lệ. Hỗ trợ: {', '.join(SOURCE_LANG_LABELS)}.")
                return True
            settings.source_lang = code
            save_cli_prefs(settings.to_dict(), prefs_path)
            print(f"✓ Đã đổi ngôn ngữ gốc sang: {code} ({SOURCE_LANG_LABELS[code]})")
        elif _edit_lang(settings, pick_fn=pick_fn, input_fn=input_fn):
            save_cli_prefs(settings.to_dict(), prefs_path)
        return True

    if cmd == "/setgenre":
        if arg:
            code = arg.lower()
            if code not in GENRE_LABELS:
                print(f"Lỗi: Thể loại '{arg}' không hợp lệ. Hỗ trợ: {', '.join(GENRE_LABELS)}.")
                return True
            settings.genre = code
            save_cli_prefs(settings.to_dict(), prefs_path)
            print(f"✓ Đã đổi thể loại sang: {code} ({GENRE_LABELS[code]})")
        elif _edit_genre(settings, pick_fn=pick_fn, input_fn=input_fn):
            save_cli_prefs(settings.to_dict(), prefs_path)
        return True

    if cmd == "/setpolish":
        if arg:
            norm = arg.lower()
            if norm in {"none", "off", "tat", "tắt"}:
                settings.polish_mode = ""
            elif norm in VALID_POLISH_MODES:
                settings.polish_mode = norm
            else:
                valid = ", ".join(["none", *sorted(VALID_POLISH_MODES)])
                print(f"Lỗi: Chế độ Pass 2 '{arg}' không hợp lệ. Hỗ trợ: {valid}.")
                return True
            save_cli_prefs(settings.to_dict(), prefs_path)
            print(f"✓ Pass 2 nhuận sắc: {POLISH_LABELS.get(settings.polish_mode, settings.polish_mode)}")
        elif _edit_polish(settings, pick_fn=pick_fn, input_fn=input_fn):
            save_cli_prefs(settings.to_dict(), prefs_path)
        return True

    if cmd == "/setfootnotes":
        if arg:
            norm = arg.lower()
            if norm in {"on", "1", "true", "yes", "bat", "bật"}:
                settings.include_footnotes = True
            elif norm in {"off", "0", "false", "no", "tat", "tắt"}:
                settings.include_footnotes = False
            else:
                print("Lỗi: Dùng `/setfootnotes on` hoặc `/setfootnotes off`.")
                return True
            save_cli_prefs(settings.to_dict(), prefs_path)
            print(f"✓ Chú giải: {'Bật' if settings.include_footnotes else 'Tắt'}")
        elif _edit_footnotes(settings, pick_fn=pick_fn, input_fn=input_fn):
            save_cli_prefs(settings.to_dict(), prefs_path)
        return True

    if cmd == "/setlimit":
        if arg:
            try:
                settings.max_words = _parse_limit_value(arg)
            except ValueError:
                print("Lỗi: Dùng `/setlimit <số>` hoặc `/setlimit unlimited` (hoặc 0).")
                return True
            save_cli_prefs(settings.to_dict(), prefs_path)
            label = "Không giới hạn" if settings.max_words <= 0 else f"{format_int(settings.max_words)} từ/ký tự Hán"
            print(f"✓ Giới hạn văn bản: {label}")
        elif _edit_limit(settings, input_fn=input_fn):
            save_cli_prefs(settings.to_dict(), prefs_path)
        return True

    if cmd == "/setnotes":
        if arg:
            if arg.lower() == "clear":
                settings.custom_notes = ""
                save_cli_prefs(settings.to_dict(), prefs_path)
                print("✓ Đã xóa ghi chú nhân vật.")
                return True
            try:
                if arg.startswith("@"):
                    loaded = resolve_notes_arg(None, arg[1:].strip())
                else:
                    loaded = resolve_notes_arg(arg, None)
            except CliError as exc:
                print(f"Lỗi: {exc.message}")
                return True
            settings.custom_notes = loaded or ""
            save_cli_prefs(settings.to_dict(), prefs_path)
            print(f"✓ Đã cập nhật ghi chú ({len(settings.custom_notes)} ký tự).")
        elif _edit_notes(settings, input_fn=input_fn):
            save_cli_prefs(settings.to_dict(), prefs_path)
        return True

    if cmd == "/copy":
        last_text = state.get("last_output") or ""
        ok, msg = copy_to_clipboard(last_text)
        print(f"{'✓' if ok else 'Lỗi:'} {msg}")
        return True

    if cmd == "/save":
        last_text = state.get("last_output") or ""
        if not last_text:
            print("Lỗi: Chưa có bản dịch nào để lưu.")
            return True
        if not arg:
            print("Lỗi: Vui lòng chỉ định đường dẫn file, VD: `/save ban_dich.txt`.")
            return True
        force_overwrite = False
        path_arg = arg
        if path_arg.startswith(("-f ", "--force ")):
            force_overwrite = True
            path_arg = path_arg.split(None, 1)[1].strip()
        if not path_arg:
            print("Lỗi: Vui lòng chỉ định đường dẫn file, VD: `/save -f ban_dich.txt`.")
            return True
        out_path = Path(path_arg.strip('"').strip("'")).expanduser()
        if out_path.exists() and not force_overwrite:
            confirm = _prompt_single_line(
                f"File '{out_path}' đã tồn tại. Ghi đè? [y/N]: ",
                input_fn=input_fn,
            )
            if not confirm or confirm.strip().lower() not in {"y", "yes"}:
                print("Đã hủy lưu file.")
                return True
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(last_text, encoding="utf-8")
        except OSError as exc:
            print(f"Lỗi: Không thể lưu file '{out_path}': {redact_sensitive_error(str(exc))}")
            return True
        print(f"✓ Đã lưu bản dịch ra: {out_path}")
        return True

    print(f"Không rõ lệnh '{cmd}'. Gõ `/help` để xem danh sách lệnh.")
    return True


class _WaitIndicator:
    """Zero-thread inline spinner with blinking dots shown while waiting for LLM output."""

    _FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    _DOTS = ("", ".", "..", "...")

    def __init__(self, *, enabled: bool, start_time: float, label: str = "Đang chờ mô hình phản hồi") -> None:
        self.enabled = enabled
        self.start_time = start_time
        self.label = label
        self.active = False
        self._tick = 0
        self._width = 0

    def set_label(self, label: str) -> None:
        self.label = label
        if self.enabled:
            self.render()

    def render(self) -> None:
        if not self.enabled:
            return
        frame = self._FRAMES[self._tick % len(self._FRAMES)]
        dots = self._DOTS[(self._tick // 2) % len(self._DOTS)]
        elapsed = time.perf_counter() - self.start_time
        line = f"{frame} {self.label}{dots:<3} ({elapsed:.1f}s)"
        pad = max(0, self._width - len(line))
        sys.stdout.write(f"\r{line}{' ' * pad}")
        sys.stdout.flush()
        self._width = len(line)
        self.active = True
        self._tick += 1

    def clear(self) -> None:
        if not self.enabled or not self.active:
            return
        sys.stdout.write(f"\r{' ' * self._width}\r")
        sys.stdout.flush()
        self._width = 0
        self.active = False


def run_translation_turn(text: str, settings: ChatSettings) -> Optional[dict[str, Any]]:
    """Run one streaming translation turn in a worker thread with Ctrl+C cancellation."""
    prep = prepare_text_translation(
        text,
        model_preset=settings.model_preset,
        source_lang=settings.source_lang,
        genre=settings.genre,
        polish_mode=settings.polish_mode,
        include_footnotes=settings.include_footnotes,
        custom_notes=settings.custom_notes,
        max_words=settings.max_words,
    )
    model_spec = prep["model_spec"]
    lang_label = SOURCE_LANG_LABELS.get(prep["effective_lang"], prep["effective_lang"])
    polish_note = f" + Pass 2: {prep['polish_spec']['model']}" if prep["polish_spec"] else ""
    print(
        f"\n[AI • {model_spec['model']}{polish_note} | {lang_label} | "
        f"{format_int(prep['word_count'])} từ]",
        flush=True,
    )

    stop_event = threading.Event()
    event_q: queue.Queue[Optional[dict[str, Any]]] = queue.Queue()
    t0 = time.perf_counter()
    spinner = _WaitIndicator(
        enabled=bool(getattr(sys.stdout, "isatty", lambda: False)()),
        start_time=t0,
    )
    spinner.render()

    def _worker() -> None:
        try:
            result = translate_text(
                text=prep["clean"],
                provider=prep["provider"],
                model=prep["model"],
                base_url=prep["base_url"],
                api_key=prep["resolved_key"],
                source_lang=prep["effective_lang"],
                genre=prep["genre"],
                include_footnotes=prep["include_footnotes"],
                custom_notes=prep["clean_notes"],
                prompt_profile=model_spec["prompt_profile"],
                sampling_options=model_spec.get("sampling_options"),
                model_spec=model_spec,
                polish_spec=prep["polish_spec"],
                polish_api_key=prep["polish_api_key"],
                stop_event=stop_event,
                on_event=lambda ev: event_q.put(ev),
            )
            event_q.put({"type": "done", "result": result})
        except InterruptedError:
            event_q.put({"type": "cancelled"})
        except Exception as exc:
            event_q.put({"type": "error", "detail": redact_sensitive_error(str(exc))})
        finally:
            event_q.put(None)

    thread = threading.Thread(target=_worker, name="cli-chat-translate", daemon=True)
    thread.start()

    streamed_any = False
    waiting_for_token = True
    last_delta_newline = True
    final_result: Optional[dict[str, Any]] = None
    error_detail: Optional[str] = None
    cancelled = False

    try:
        while True:
            try:
                ev = event_q.get(timeout=0.15)
            except queue.Empty:
                if waiting_for_token:
                    spinner.render()
                continue
            if ev is None:
                break
            ev_type = ev.get("type")
            if ev_type == "chunk_start":
                total_chunks = int(ev.get("total_chunks") or 1)
                idx = int(ev.get("chunk_index") or 1)
                if total_chunks > 1:
                    spinner.set_label(f"Đang chờ mô hình (đoạn {idx}/{total_chunks})")
                    waiting_for_token = True
            elif ev_type == "delta":
                tok = ev.get("text") or ""
                if tok:
                    if waiting_for_token:
                        spinner.clear()
                        waiting_for_token = False
                    sys.stdout.write(tok)
                    sys.stdout.flush()
                    streamed_any = True
                    last_delta_newline = tok.endswith("\n")
            elif ev_type == "chunk_reset":
                spinner.clear()
                attempt = ev.get("attempt", 1)
                idx = ev.get("chunk_index", 1)
                print(f"\n[Thử lại đoạn {idx} (lần {attempt})...]", flush=True)
                last_delta_newline = True
                waiting_for_token = True
                spinner.set_label(f"Đang thử lại đoạn {idx} (lần {attempt})")
            elif ev_type == "polish_start":
                spinner.clear()
                label = ev.get("polisher_label") or "Pass 2"
                print(f"\n[Pass 2 — {label}...]", flush=True)
                last_delta_newline = True
                waiting_for_token = True
                spinner.set_label("Đang chờ mô hình Pass 2")
            elif ev_type == "chunk_done":
                spinner.clear()
                waiting_for_token = False
                if not streamed_any:
                    chunk_text = ev.get("chunk_text") or ""
                    if chunk_text:
                        print(chunk_text, flush=True)
                        last_delta_newline = True
            elif ev_type == "done":
                spinner.clear()
                final_result = ev.get("result")
            elif ev_type == "cancelled":
                spinner.clear()
                cancelled = True
            elif ev_type == "error":
                spinner.clear()
                error_detail = ev.get("detail") or "Lỗi không xác định."
    except KeyboardInterrupt:
        spinner.clear()
        stop_event.set()
        thread.join(timeout=2.0)
        print("\n[Đã hủy lượt dịch hiện tại.]\n", flush=True)
        return None

    spinner.clear()
    thread.join(timeout=1.0)
    elapsed = time.perf_counter() - t0

    if cancelled:
        print("\n[Đã hủy lượt dịch hiện tại.]\n", flush=True)
        return None

    if error_detail is not None:
        if not last_delta_newline:
            print()
        raise CliError(error_detail, exit_code=1)

    if final_result is None:
        return None

    if streamed_any and not last_delta_newline:
        print()
    elif not streamed_any and final_result.get("translated_text"):
        print(final_result["translated_text"])

    footnotes = (final_result.get("footnotes_text") or "").strip()
    if footnotes:
        print("\n— Chú giải —")
        print(footnotes)

    footer_parts = [f"Hoàn tất • {elapsed:.1f}s ({format_duration(elapsed)})"]
    speed = format_speed(final_result.get("tokens_per_sec"))
    if speed:
        footer_parts.append(speed)
    footer_parts.append(f"{final_result.get('chunks_used', 1)} đoạn")
    footer_parts.append(f"{format_int(prep['word_count'])} từ gốc")
    print(f"[{' • '.join(footer_parts)}]\n", flush=True)
    return final_result


def _create_prompt_toolkit_session(settings: ChatSettings):
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.key_binding import KeyBindings

    completer = WordCompleter(list(SLASH_COMMANDS), ignore_case=True, sentence=True)
    kb = KeyBindings()

    @kb.add("enter")
    def _on_enter(event) -> None:
        buf = event.current_buffer
        if buf.complete_state:
            cs = buf.complete_state
            if cs.current_completion is not None:
                buf.apply_completion(cs.current_completion)
                return
            buf.cancel_completion()
        buf.validate_and_handle()

    @kb.add("escape", "enter")
    @kb.add("c-j")
    def _on_newline(event) -> None:
        event.current_buffer.insert_text("\n")

    def _bottom_toolbar():
        limit_str = "∞" if settings.max_words <= 0 else f"{settings.max_words:,}"
        return HTML(
            f" <b>{settings.model_preset}</b> | lang:{settings.source_lang} | "
            f"genre:{settings.genre} | limit:{limit_str} | "
            "Enter: dịch | Alt+Enter/Ctrl+J: xuống dòng | /help: lệnh "
        )

    return PromptSession(
        multiline=True,
        completer=completer,
        complete_while_typing=True,
        key_bindings=kb,
        bottom_toolbar=_bottom_toolbar,
    )


def run_chat_loop(
    *,
    prefs_path: Path = CLI_PREFS_PATH,
    skip_startup_menu: bool = False,
    initial_overrides: Optional[dict[str, Any]] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    pick_fn=pick_option,
) -> int:
    """Launch the interactive text-translation chat REPL."""
    prefs = load_cli_prefs(prefs_path)
    settings = ChatSettings.from_dict(prefs)

    if initial_overrides:
        if initial_overrides.get("model_preset"):
            spec = resolve_preset_by_name_or_id(
                initial_overrides["model_preset"],
                env_ai_config=get_env_ai_config(),
            )
            settings.model_preset = spec["id"]
        if initial_overrides.get("source_lang"):
            if initial_overrides["source_lang"] not in SOURCE_LANG_LABELS:
                raise CliError(f"Ngôn ngữ gốc '{initial_overrides['source_lang']}' không hợp lệ.", exit_code=2)
            settings.source_lang = initial_overrides["source_lang"]
        if initial_overrides.get("genre"):
            if initial_overrides["genre"] not in GENRE_LABELS:
                raise CliError(f"Thể loại '{initial_overrides['genre']}' không hợp lệ.", exit_code=2)
            settings.genre = initial_overrides["genre"]
        if initial_overrides.get("polish_mode") is not None:
            pm = str(initial_overrides["polish_mode"]).strip().lower()
            if pm in {"none", "off"}:
                settings.polish_mode = ""
            elif pm in VALID_POLISH_MODES:
                settings.polish_mode = pm
            elif pm:
                raise CliError(f"Chế độ Pass 2 '{pm}' không hợp lệ.", exit_code=2)
        if initial_overrides.get("include_footnotes") is not None:
            settings.include_footnotes = bool(initial_overrides["include_footnotes"])
        if initial_overrides.get("max_words") is not None:
            settings.max_words = max(0, int(initial_overrides["max_words"]))
        if initial_overrides.get("custom_notes") is not None:
            settings.custom_notes = str(initial_overrides["custom_notes"])
        save_cli_prefs(settings.to_dict(), prefs_path)

    if not skip_startup_menu:
        proceed = run_startup_menu(settings, prefs_path, pick_fn=pick_fn, input_fn=input_fn)
        if not proceed:
            print("Đã thoát.")
            return 0

    print("\n═══ Dịch Truyện Convert — Chế độ Chat ═══")
    print(f"Mô hình: {settings.model_preset} ({_get_model_label(settings.model_preset)})")
    print("Dán/gõ văn bản và nhấn Enter để dịch. Gõ `/help` xem lệnh, `/exit` để thoát.\n")

    use_ptk = input_fn is None and _is_interactive_tty() and _has_prompt_toolkit()
    session = _create_prompt_toolkit_session(settings) if use_ptk else None
    state: dict[str, Any] = {"last_output": ""}

    while True:
        try:
            if session is not None:
                user_text = session.prompt("Bạn › ")
            else:
                reader = input_fn or input
                user_text = reader("Bạn › ")
        except KeyboardInterrupt:
            print("\n(Gõ `/exit` để thoát.)")
            continue
        except EOFError:
            print("\nTạm biệt!")
            return 0

        if user_text is None:
            return 0
        stripped = user_text.strip()
        if not stripped:
            continue

        if stripped.startswith("/"):
            keep_going = handle_slash_command(
                stripped,
                settings,
                state,
                prefs_path,
                pick_fn=pick_fn,
                input_fn=input_fn,
            )
            if not keep_going:
                print("Tạm biệt!")
                return 0
            continue

        try:
            res = run_translation_turn(user_text, settings)
        except CliError as exc:
            print(f"Lỗi: {exc.message}\n", flush=True)
            continue

        if res is not None:
            out = res.get("translated_text") or ""
            footnotes = (res.get("footnotes_text") or "").strip()
            if footnotes:
                out = f"{out}\n\n--- Chú giải ---\n{footnotes}"
            state["last_output"] = out
