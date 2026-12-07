from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from typing import Dict, Optional

from app.config import VALID_POLISH_MODES, get_env_ai_config, get_env_api_key, get_max_chunk_chars, resolve_model_preset
from app.prompt_profiles import get_prompt_profile
from app.splitter import split_long_chapter_for_llm
from app.storage import JobStorage, format_unit_ranges
from app.translator import (
    _CJK_LANG_RE,
    merge_glossary,
    polish_vietnamese_translation,
    translate_book_metadata,
    translate_chunk_with_retry,
    validate_chunk_translation,
)

_BARE_CHAPTER_HEADER_RE = re.compile(
    r"^(?:chương|hồi|phần|đoạn|quyển|chapter|part)\s*\d+$",
    re.IGNORECASE,
)
_BARE_ZH_CHAPTER_RE = re.compile(
    r"^第\s*([0-9零〇一二三四五六七八九十百千万萬两兩]+)\s*([章回节節卷集幕部篇])$"
)
_ZH_UNIT_LABELS = {
    "章": "Chương",
    "回": "Hồi",
    "节": "Tiết",
    "節": "Tiết",
    "卷": "Quyển",
    "集": "Tập",
    "幕": "Màn",
    "部": "Bộ",
    "篇": "Thiên",
}
_BARE_ZH_FIXED_TITLES = {
    "楔子": "Phần mở đầu",
    "序": "Lời mở đầu",
    "序章": "Lời mở đầu",
    "序言": "Lời mở đầu",
    "前言": "Lời mở đầu",
    "引子": "Lời mở đầu",
    "尾声": "Vĩ thanh",
    "尾聲": "Vĩ thanh",
    "后记": "Hậu ký",
    "後記": "Hậu ký",
    "番外": "Ngoại truyện",
    "完本感言": "Lời cảm ơn hoàn truyện",
}


def _zh_numeral_to_int(text: str) -> Optional[int]:
    """Convert standard Chinese or ASCII numerals (e.g. '十二', '一百零五', '12') into an integer."""
    s = (text or "").strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    digits = {
        "零": 0,
        "〇": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "兩": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
    }
    units = {"十": 10, "百": 100, "千": 1000}
    if len(s) >= 2 and all(ch in digits for ch in s):
        return int("".join(str(digits[ch]) for ch in s))
    total = 0
    section = 0
    num = 0
    has_num = False
    for ch in s:
        if ch in digits:
            num = digits[ch]
            has_num = True
        elif ch in units:
            unit = units[ch]
            if unit == 10 and not has_num:
                num = 1
            section += num * unit
            num = 0
            has_num = False
        elif ch in ("万", "萬"):
            section += num
            if section == 0 and not has_num:
                section = 1
            total += section * 10000
            section = 0
            num = 0
            has_num = False
        else:
            return None
    return total + section + num


def _translate_bare_structural_title(title: str, source_lang: str) -> Optional[str]:
    """Deterministically translate subtitleless Chinese chapter markers (e.g. '第一章' -> 'Chương 1') without an LLM call."""
    clean = (title or "").strip()
    if not clean or source_lang != "zh":
        return None
    if clean in _BARE_ZH_FIXED_TITLES:
        return _BARE_ZH_FIXED_TITLES[clean]
    m = _BARE_ZH_CHAPTER_RE.fullmatch(clean)
    if not m:
        return None
    num = _zh_numeral_to_int(m.group(1))
    unit_label = _ZH_UNIT_LABELS.get(m.group(2))
    if num is None or not unit_label:
        return None
    return f"{unit_label} {num}"


def _should_translate_chapter_title(title: str, source_lang: str) -> bool:
    clean = (title or "").strip()
    if not clean or _BARE_CHAPTER_HEADER_RE.fullmatch(clean):
        return False
    if _translate_bare_structural_title(clean, source_lang) is not None:
        return False
    if source_lang == "zh" and not _CJK_LANG_RE.search(clean):
        return False
    return True


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TranslationWorkerManager:
    """Manages per-job background translation threads with pause/resume support."""

    def __init__(self, storage: JobStorage) -> None:
        self.storage = storage
        self._lock = threading.Lock()
        self._threads: Dict[str, threading.Thread] = {}
        self._stop_events: Dict[str, threading.Event] = {}
        self._api_keys: Dict[str, str] = {}
        self._polish_api_keys: Dict[str, str] = {}

    def set_api_key(self, job_id: str, api_key: str) -> None:
        with self._lock:
            if api_key.strip():
                self._api_keys[job_id] = api_key.strip()

    def get_api_key(self, job_id: str) -> str:
        with self._lock:
            return self._api_keys.get(job_id, "")

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            t = self._threads.get(job_id)
            return bool(t and t.is_alive())

    def start_job(
        self,
        job_id: str,
        api_key: str,
        *,
        new_target_units: Optional[int] = None,
        selected_units: Optional[list[int]] = None,
        skipped_units: Optional[list[int]] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        model_preset: Optional[str] = None,
        polish_mode: Optional[str] = None,
        polish_api_key: str = "",
    ) -> None:
        with self._lock:
            if api_key.strip():
                self._api_keys[job_id] = api_key.strip()
            if polish_api_key.strip():
                self._polish_api_keys[job_id] = polish_api_key.strip()

            existing = self._threads.get(job_id)
            ev = self._stop_events.get(job_id)
            if existing and existing.is_alive():
                if ev and ev.is_set():
                    existing.join(timeout=2.0)
                if existing.is_alive():
                    return

            job = self.storage.get_job(job_id)
            if not job:
                raise KeyError(f"Không tìm thấy tác vụ {job_id}")

            updates: dict = {"status": "running", "error_message": "", "status_message": "Đang khởi động luồng dịch...", "started_at": _utc_now(), "finished_at": ""}
            if skipped_units is not None:
                cleaned_skip = sorted({int(u) for u in skipped_units if 1 <= int(u) <= int(job["total_units"])})
                updates["skipped_units"] = cleaned_skip
            if selected_units is not None:
                cleaned_sel = sorted({int(u) for u in selected_units if 1 <= int(u) <= int(job["total_units"])})
                updates["selected_units"] = cleaned_sel
                if cleaned_sel:
                    updates["target_units"] = len(cleaned_sel)
                elif new_target_units is not None:
                    updates["target_units"] = max(1, min(int(new_target_units), int(job["total_units"])))
            elif new_target_units is not None:
                clamped = max(1, min(int(new_target_units), int(job["total_units"])))
                updates["target_units"] = clamped
            if provider:
                updates["provider"] = provider
            if model:
                updates["model"] = model
            if base_url is not None:
                updates["base_url"] = base_url
            if model_preset:
                updates["model_preset"] = model_preset
            if polish_mode is not None:
                updates["polish_mode"] = polish_mode

            self.storage.update_job_status(job_id, **updates)

            stop_event = threading.Event()
            self._stop_events[job_id] = stop_event

            thread = threading.Thread(
                target=self._run_job,
                args=(job_id, stop_event),
                name=f"translator-{job_id[:8]}",
                daemon=True,
            )
            self._threads[job_id] = thread
            thread.start()

    def pause_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._stop_events.get(job_id)
            t = self._threads.get(job_id)
            if ev and t and t.is_alive():
                ev.set()
                self.storage.update_job_status(
                    job_id,
                    status_message="Đang tạm dừng (đang hủy luồng AI hiện tại và lưu tiến độ)...",
                )
                return True
        return False

    def _run_job(self, job_id: str, stop_event: threading.Event) -> None:
        try:
            job = self.storage.get_job(job_id)
            if not job:
                return

            api_key = self.get_api_key(job_id)
            source_lang = job.get("source_lang") or "vi_convert"
            model_spec = resolve_model_preset(
                job.get("model_preset"),
                provider=job["provider"],
                model=job["model"],
                base_url=job["base_url"],
            )
            prompt_profile_name = model_spec["prompt_profile"]
            sampling_options = model_spec.get("sampling_options")
            profile = get_prompt_profile(prompt_profile_name)

            polish_mode = (job.get("polish_mode") or "").strip()
            polish_spec = None
            polish_api_key = ""
            if prompt_profile_name == "hunyuan_mt" and polish_mode in VALID_POLISH_MODES:
                polish_spec = resolve_model_preset(polish_mode, env_ai_config=get_env_ai_config())
                with self._lock:
                    polish_api_key = self._polish_api_keys.get(job_id, "")
                if not polish_api_key:
                    polish_api_key = get_env_api_key(polish_spec["provider"])
                if polish_spec["provider"] == "openai_compatible" and polish_spec["base_url"] and not polish_api_key:
                    polish_api_key = "ollama"
            eff_footnotes = bool(job["include_footnotes"]) and profile.supports_footnotes
            max_chunk_chars = get_max_chunk_chars(source_lang, model_spec)
            glossary = dict(job.get("glossary") or {})
            target_units = int(job["target_units"])
            selected_list = [int(u) for u in (job.get("selected_units") or [])]
            selected_set: Optional[set[int]] = set(selected_list) if selected_list else None
            skipped_list = [int(u) for u in (job.get("skipped_units") or [])]
            skipped_set: set[int] = set(skipped_list)
            range_label = format_unit_ranges(selected_list) if selected_list else ""
            skip_label = format_unit_ranges(skipped_list) if skipped_list else ""
            custom_notes = str(job.get("custom_notes") or "")

            chapters = self.storage.get_chapters(job_id, only_completed=False)
            base_chapters = [
                ch
                for ch in chapters
                if (int(ch["unit_index"]) in selected_set if selected_set is not None else int(ch["unit_index"]) <= target_units)
            ]
            skipped_in_scope = [int(ch["unit_index"]) for ch in base_chapters if int(ch["unit_index"]) in skipped_set]
            target_chapters = [ch for ch in base_chapters if int(ch["unit_index"]) not in skipped_set]
            already_done_indices = [int(ch["unit_index"]) for ch in target_chapters if ch["status"] == "completed"]
            pending_chapters = [ch for ch in target_chapters if ch["status"] != "completed"]
            done_in_target = len(already_done_indices)
            target_total = len(target_chapters)

            if not pending_chapters:
                completed_count = self.storage.recount_completed(job_id)
                if target_total == 0:
                    done_msg = f"Tất cả mục trong phạm vi đều nằm trong danh sách bỏ qua ({skip_label})."
                elif selected_set is not None:
                    done_msg = f"Tất cả {target_total} mục cần dịch ({format_unit_ranges([int(c['unit_index']) for c in target_chapters])}) đều đã được dịch trước đó — không dịch lại."
                elif skipped_in_scope:
                    done_msg = f"Hoàn tất! Đã dịch đủ {done_in_target}/{target_total} mục (bỏ qua: {format_unit_ranges(skipped_in_scope)})."
                else:
                    done_msg = f"Hoàn tất! Tất cả {target_total} mục đã được dịch trước đó."
                self.storage.update_job_status(
                    job_id,
                    status="completed",
                    completed_units=completed_count,
                    finished_at=_utc_now(),
                    status_message=done_msg,
                )
                return

            skip_notes: list[str] = []
            if already_done_indices:
                skip_notes.append(f"đã dịch {len(already_done_indices)} mục ({format_unit_ranges(already_done_indices)})")
            if skipped_in_scope:
                skip_notes.append(f"bỏ qua {len(skipped_in_scope)} mục ({format_unit_ranges(skipped_in_scope)})")
            if skip_notes and (selected_set is not None or skipped_in_scope):
                self.storage.update_job_status(
                    job_id,
                    status="running",
                    status_message=(
                        f"Giữ nguyên {'; '.join(skip_notes)} — chuẩn bị dịch {len(pending_chapters)} mục còn lại..."
                    ),
                )

            if not job.get("title_translated"):
                if stop_event.is_set():
                    completed_count = self.storage.recount_completed(job_id)
                    self.storage.update_job_status(
                        job_id,
                        status="paused",
                        completed_units=completed_count,
                        finished_at=_utc_now(),
                        status_message=(
                            f"Đã tạm dừng ({done_in_target}/{target_total} mục đã chọn hoàn tất)."
                            if selected_set is not None
                            else f"Đã tạm dừng ({completed_count}/{target_units} mục đã dịch)."
                        ),
                    )
                    return

                self.storage.update_job_status(
                    job_id,
                    status="running",
                    status_message=f"Đang dịch tên truyện: {job['title']}...",
                )
                orig_title = str(job.get("original_title") or job["title"])
                orig_author = str(job.get("original_author") or job.get("author") or "")
                tr_book_title, tr_author = translate_book_metadata(
                    provider=job["provider"],
                    model=job["model"],
                    base_url=job["base_url"],
                    api_key=api_key,
                    title=orig_title,
                    author=orig_author,
                    source_lang=source_lang,
                    genre=job["genre"],
                    custom_notes=custom_notes,
                    prompt_profile=prompt_profile_name,
                    sampling_options=sampling_options,
                    stop_event=stop_event,
                )
                self.storage.update_job_status(
                    job_id,
                    title=tr_book_title,
                    original_title=orig_title,
                    author=tr_author,
                    original_author=orig_author,
                    title_translated=True,
                    status_message=f"Đã dịch tên truyện: {tr_book_title}",
                )
                job["title"] = tr_book_title
                job["author"] = tr_author

            for ch in pending_chapters:
                unit_idx = int(ch["unit_index"])

                if stop_event.is_set():
                    completed_count = self.storage.recount_completed(job_id)
                    self.storage.update_job_status(
                        job_id,
                        status="paused",
                        completed_units=completed_count,
                        finished_at=_utc_now(),
                        status_message=(
                            f"Đã tạm dừng ({done_in_target}/{target_total} mục đã chọn hoàn tất)."
                            if selected_set is not None
                            else f"Đã tạm dừng ({completed_count}/{target_units} mục đã dịch)."
                        ),
                    )
                    return

                self.storage.update_chapter(job_id, unit_idx, status="translating", error_message="")
                self.storage.update_job_status(
                    job_id,
                    current_unit=unit_idx,
                    status="running",
                    status_message=(
                        f"Đang dịch mục {unit_idx}: {ch['title']} ({done_in_target + 1}/{target_total} mục đã chọn)..."
                        if selected_set is not None
                        else f"Đang dịch {ch['title']} ({unit_idx}/{target_units})..."
                    ),
                )

                sub_chunks = split_long_chapter_for_llm(ch["source_text"], max_chars=max_chunk_chars)
                translated_parts: list[str] = []
                footnote_parts: list[str] = []
                translated_title = ch["title"]
                total_retries = int(ch.get("retry_count") or 0)
                previous_tail = ""
                done_sub_chunks = 0

                raw_partial = (ch.get("partial_state_json") or "").strip()
                if raw_partial:
                    try:
                        pstate = json.loads(raw_partial)
                        if (
                            isinstance(pstate, dict)
                            and pstate.get("total_sub_chunks") == len(sub_chunks)
                            and 0 < int(pstate.get("done_sub_chunks") or 0) < len(sub_chunks)
                        ):
                            done_sub_chunks = int(pstate["done_sub_chunks"])
                            translated_parts = list(pstate.get("translated_parts") or [])
                            footnote_parts = list(pstate.get("footnote_parts") or [])
                            translated_title = str(pstate.get("translated_title") or ch["title"])
                            previous_tail = str(pstate.get("previous_tail") or "")
                    except Exception:
                        done_sub_chunks = 0

                for sub_i, sub_text in enumerate(sub_chunks, start=1):
                    if sub_i <= done_sub_chunks:
                        continue
                    if stop_event.is_set():
                        self.storage.update_chapter(job_id, unit_idx, status="pending")
                        completed_count = self.storage.recount_completed(job_id)
                        self.storage.update_job_status(
                            job_id,
                            status="paused",
                            completed_units=completed_count,
                            finished_at=_utc_now(),
                            status_message=f"Đã tạm dừng ({completed_count}/{target_units} mục đã dịch).",
                        )
                        return

                    if len(sub_chunks) > 1:
                        self.storage.update_job_status(
                            job_id,
                            status_message=f"Đang dịch {ch['title']} (đoạn {sub_i}/{len(sub_chunks)})...",
                        )

                    def _on_retry(attempt: int, max_attempts: int, delay: float, err_msg: str) -> None:
                        self.storage.update_chapter(
                            job_id,
                            unit_idx,
                            retry_count=total_retries + attempt,
                        )
                        reason = " (hết thời gian chờ AI)" if "timeout" in err_msg.lower() else ""
                        self.storage.update_job_status(
                            job_id,
                            status_message=f"Đang thử lại ({attempt}/{max_attempts}) sau {delay:.0f}s cho {ch['title']}{reason}...",
                        )

                    total_units = int(job["total_units"])
                    fast_title = (
                        _translate_bare_structural_title(ch["title"], source_lang)
                        if (sub_i == 1 and job["has_chapters"])
                        else None
                    )
                    need_inline_title = (
                        sub_i == 1
                        and bool(job["has_chapters"])
                        and not fast_title
                        and not profile.needs_separate_chapter_title_call
                        and _should_translate_chapter_title(ch["title"], source_lang)
                    )
                    need_glossary = (unit_idx < total_units or sub_i < len(sub_chunks))

                    res = translate_chunk_with_retry(
                        provider=job["provider"],
                        model=job["model"],
                        base_url=job["base_url"],
                        api_key=api_key,
                        genre=job["genre"],
                        include_footnotes=eff_footnotes,
                        title=ch["title"],
                        source_chunk=sub_text,
                        glossary=glossary,
                        source_lang=source_lang,
                        custom_notes=custom_notes,
                        previous_tail=previous_tail,
                        prompt_profile=prompt_profile_name,
                        sampling_options=sampling_options,
                        stop_event=stop_event,
                        on_retry=_on_retry,
                        include_title=need_inline_title,
                        include_glossary=need_glossary,
                    )

                    total_retries += res.retries_used
                    if sub_i == 1 and job["has_chapters"]:
                        if fast_title:
                            translated_title = fast_title
                        elif profile.needs_separate_chapter_title_call and _should_translate_chapter_title(ch["title"], source_lang):
                            translated_title, _ = translate_book_metadata(
                                provider=job["provider"],
                                model=job["model"],
                                base_url=job["base_url"],
                                api_key=api_key,
                                title=ch["title"],
                                author="",
                                source_lang=source_lang,
                                genre=job["genre"],
                                custom_notes=custom_notes,
                                prompt_profile=prompt_profile_name,
                                sampling_options=sampling_options,
                                stop_event=stop_event,
                            )
                        elif need_inline_title and res.translated_title:
                            translated_title = res.translated_title

                    translated_sub_text = res.translated_text.strip()
                    if polish_spec and prompt_profile_name == "hunyuan_mt":
                        if stop_event.is_set():
                            raise InterruptedError("Đã tạm dừng trong khi chuẩn bị Pass 2.")
                        self.storage.update_job_status(
                            job_id,
                            status_message=f"Đang nhuận sắc & chỉnh xưng hô (Pass 2) cho {ch['title']}"
                            + (f" (đoạn {sub_i}/{len(sub_chunks)})..." if len(sub_chunks) > 1 else "..."),
                        )
                        translated_sub_text = polish_vietnamese_translation(
                            draft_text=translated_sub_text,
                            provider=polish_spec["provider"],
                            model=polish_spec["model"],
                            base_url=polish_spec["base_url"],
                            api_key=polish_api_key,
                            source_text=sub_text,
                            source_lang=source_lang,
                            genre=job["genre"],
                            custom_notes=custom_notes,
                            previous_tail=previous_tail,
                            sampling_options=polish_spec.get("sampling_options"),
                            stop_event=stop_event,
                        )

                    translated_parts.append(translated_sub_text)
                    if eff_footnotes and res.footnotes_text.strip():
                        footnote_parts.append(res.footnotes_text.strip())

                    if profile.supports_glossary:
                        glossary = merge_glossary(glossary, res.glossary_updates)
                    # Keep last ~300 chars of translated sub-chunk for continuity
                    paras = [p.strip() for p in translated_sub_text.split("\n\n") if p.strip()]
                    previous_tail = "\n\n".join(paras[-2:])[-300:] if paras else ""

                    # Checkpoint multi-chunk chapter progress after each finished sub-chunk
                    if len(sub_chunks) > 1 and sub_i < len(sub_chunks):
                        partial_payload = json.dumps(
                            {
                                "total_sub_chunks": len(sub_chunks),
                                "done_sub_chunks": sub_i,
                                "translated_parts": translated_parts,
                                "footnote_parts": footnote_parts,
                                "translated_title": translated_title,
                                "previous_tail": previous_tail,
                            },
                            ensure_ascii=False,
                        )
                        self.storage.update_chapter(
                            job_id,
                            unit_idx,
                            partial_state_json=partial_payload,
                        )
                        self.storage.update_job_status(job_id, glossary=glossary)

                full_translation = "\n\n".join(p for p in translated_parts if p)
                full_footnotes = "\n".join(f for f in footnote_parts if f)

                invalid_reason = validate_chunk_translation(
                    ch["source_text"],
                    full_translation,
                    source_lang=source_lang,
                )
                if invalid_reason:
                    raise RuntimeError(
                        f"Chương {unit_idx} ({ch['title']}) có bản dịch không hợp lệ: {invalid_reason}"
                    )

                self.storage.update_chapter(
                    job_id,
                    unit_idx,
                    status="completed",
                    translated_text=full_translation,
                    footnotes_text=full_footnotes,
                    partial_state_json="",
                    retry_count=total_retries,
                    error_message="",
                )
                # Update chapter title in DB if translated nicely while keeping original index
                if translated_title and translated_title != ch["title"]:
                    with self.storage._lock, self.storage._connect() as conn:
                        conn.execute(
                            "UPDATE chapters SET title = ? WHERE job_id = ? AND unit_index = ?",
                            (translated_title, job_id, unit_idx),
                        )

                done_in_target += 1
                completed_count = self.storage.recount_completed(job_id)
                self.storage.update_job_status(
                    job_id,
                    completed_units=completed_count,
                    glossary=glossary,
                    status_message=(
                        f"Đã hoàn thành {done_in_target}/{target_total} mục cần dịch ({range_label}): {translated_title}"
                        if selected_set is not None
                        else (
                            f"Đã hoàn thành {done_in_target}/{target_total} mục (bỏ qua {format_unit_ranges(skipped_in_scope)}): {translated_title}"
                            if skipped_in_scope
                            else f"Đã hoàn thành {completed_count}/{target_units}: {translated_title}"
                        )
                    ),
                )

            completed_count = self.storage.recount_completed(job_id)
            self.storage.update_job_status(
                job_id,
                status="completed",
                completed_units=completed_count,
                finished_at=_utc_now(),
                status_message=(
                    f"Hoàn tất! Đã dịch xong {done_in_target}/{target_total} mục đã chọn ({range_label})."
                    if selected_set is not None
                    else (
                        f"Hoàn tất! Đã dịch xong {done_in_target}/{target_total} mục (đã bỏ qua {format_unit_ranges(skipped_in_scope)})."
                        if skipped_in_scope
                        else f"Hoàn tất! Đã dịch xong {completed_count}/{target_units} mục."
                    )
                ),
            )

        except InterruptedError:
            # Paused cleanly
            job = self.storage.get_job(job_id)
            if job:
                # Reset any chapter left in 'translating' back to 'pending'
                for ch in self.storage.get_chapters(job_id):
                    if ch["status"] == "translating":
                        self.storage.update_chapter(job_id, int(ch["unit_index"]), status="pending")
                completed_count = self.storage.recount_completed(job_id)
                sel = job.get("selected_units") or []
                sel_done = int(job.get("selected_completed_units") or 0)
                pause_msg = (
                    f"Đã tạm dừng ({sel_done}/{len(sel)} mục đã chọn hoàn tất)."
                    if sel
                    else f"Đã tạm dừng ({completed_count}/{job['target_units']} mục đã dịch)."
                )
                self.storage.update_job_status(
                    job_id,
                    status="paused",
                    completed_units=completed_count,
                    finished_at=_utc_now(),
                    status_message=pause_msg,
                )
        except Exception as exc:
            for ch in self.storage.get_chapters(job_id):
                if ch["status"] == "translating":
                    self.storage.update_chapter(
                        job_id,
                        int(ch["unit_index"]),
                        status="failed",
                        error_message=str(exc),
                    )
            completed_count = self.storage.recount_completed(job_id)
            self.storage.update_job_status(
                job_id,
                status="failed",
                completed_units=completed_count,
                finished_at=_utc_now(),
                error_message=str(exc),
                status_message=f"Gặp lỗi: {exc}",
            )
