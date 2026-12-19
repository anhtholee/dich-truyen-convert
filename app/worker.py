from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from app.config import VALID_POLISH_MODES, get_env_ai_config, get_env_api_key, get_max_chunk_chars, resolve_model_preset
from app.prompt_profiles import PromptProfile, get_prompt_profile
from app.security import redact_sensitive_error
from app.splitter import split_long_chapter_for_llm
from app.storage import JobStorage, format_unit_ranges
from app.text_utils import utc_now
from app.title_utils import (
    should_translate_chapter_title as _should_translate_chapter_title,
    translate_bare_structural_title as _translate_bare_structural_title,
    zh_numeral_to_int as _zh_numeral_to_int,
)
from app.translator import (
    SpeedTracker,
    TranslationChunkResult,
    merge_glossary,
    polish_vietnamese_translation,
    track_translation_speed,
    translate_book_metadata,
    translate_chunk_with_retry,
    validate_chunk_translation,
)


@dataclass
class _JobRunContext:
    job_id: str
    job: dict[str, Any]
    stop_event: threading.Event
    api_key: str
    source_lang: str
    model_spec: dict[str, Any]
    prompt_profile_name: str
    profile: PromptProfile
    sampling_options: Optional[dict[str, Any]]
    polish_spec: Optional[dict[str, Any]]
    polish_api_key: str
    eff_footnotes: bool
    max_chunk_chars: int
    target_units: int
    selected_set: Optional[set[int]]
    skipped_set: set[int]
    range_label: str
    skip_label: str
    custom_notes: str
    glossary: dict[str, Any] = field(default_factory=dict)
    speed_tracker: Optional[SpeedTracker] = None


class TranslationWorkerManager:
    """Manages per-job background translation threads with pause/resume support."""

    def __init__(self, storage: JobStorage) -> None:
        self.storage = storage
        self._lock = threading.Lock()
        self._threads: Dict[str, threading.Thread] = {}
        self._stop_events: Dict[str, threading.Event] = {}
        self._api_keys: Dict[str, str] = {}
        self._polish_api_keys: Dict[str, str] = {}
        self._speed_trackers: Dict[str, SpeedTracker] = {}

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

    def get_live_speed(self, job_id: str) -> Optional[float]:
        with self._lock:
            tracker = self._speed_trackers.get(job_id)
        return tracker.current_tokens_per_sec() if tracker is not None else None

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

            updates: dict[str, Any] = {
                "status": "running",
                "error_message": "",
                "status_message": "Đang khởi động luồng dịch...",
                "started_at": utc_now(),
                "finished_at": "",
            }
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
                updates["target_units"] = max(1, min(int(new_target_units), int(job["total_units"])))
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

    def wait_job(self, job_id: str, timeout: Optional[float] = None) -> bool:
        """Wait for a running job thread to terminate. Returns True if finished."""
        with self._lock:
            t = self._threads.get(job_id)
        if t is None:
            return True
        t.join(timeout=timeout)
        return not t.is_alive()

    def _resolve_polish_config(
        self,
        job_id: str,
        prompt_profile_name: str,
        polish_mode: str,
    ) -> tuple[Optional[dict[str, Any]], str]:
        if prompt_profile_name != "hunyuan_mt" or polish_mode not in VALID_POLISH_MODES:
            return None, ""
        polish_spec = resolve_model_preset(polish_mode, env_ai_config=get_env_ai_config())
        with self._lock:
            polish_api_key = self._polish_api_keys.get(job_id, "")
        if not polish_api_key:
            polish_api_key = get_env_api_key(polish_spec["provider"])
        if polish_spec["provider"] == "openai_compatible" and polish_spec["base_url"] and not polish_api_key:
            polish_api_key = "ollama"
        return polish_spec, polish_api_key

    def _build_run_context(
        self,
        job_id: str,
        job: dict[str, Any],
        stop_event: threading.Event,
    ) -> _JobRunContext:
        source_lang = job.get("source_lang") or "vi_convert"
        model_spec = resolve_model_preset(
            job.get("model_preset"),
            provider=job["provider"],
            model=job["model"],
            base_url=job["base_url"],
        )
        prompt_profile_name = model_spec["prompt_profile"]
        profile = get_prompt_profile(prompt_profile_name)
        polish_mode = (job.get("polish_mode") or "").strip()
        polish_spec, polish_api_key = self._resolve_polish_config(job_id, prompt_profile_name, polish_mode)
        selected_list = [int(u) for u in (job.get("selected_units") or [])]
        skipped_list = [int(u) for u in (job.get("skipped_units") or [])]
        return _JobRunContext(
            job_id=job_id,
            job=job,
            stop_event=stop_event,
            api_key=self.get_api_key(job_id),
            source_lang=source_lang,
            model_spec=model_spec,
            prompt_profile_name=prompt_profile_name,
            profile=profile,
            sampling_options=model_spec.get("sampling_options"),
            polish_spec=polish_spec,
            polish_api_key=polish_api_key,
            eff_footnotes=bool(job["include_footnotes"]) and profile.supports_footnotes,
            max_chunk_chars=get_max_chunk_chars(source_lang, model_spec),
            target_units=int(job["target_units"]),
            selected_set=set(selected_list) if selected_list else None,
            skipped_set=set(skipped_list),
            range_label=format_unit_ranges(selected_list) if selected_list else "",
            skip_label=format_unit_ranges(skipped_list) if skipped_list else "",
            custom_notes=str(job.get("custom_notes") or ""),
            glossary=dict(job.get("glossary") or {}),
        )

    def _pause_with_counts(
        self,
        ctx: _JobRunContext,
        done_in_target: int,
        target_total: int,
    ) -> None:
        completed_count = self.storage.recount_completed(ctx.job_id)
        tps = ctx.speed_tracker.final_tokens_per_sec() if ctx.speed_tracker is not None else None
        self.storage.update_job_status(
            ctx.job_id,
            status="paused",
            completed_units=completed_count,
            finished_at=utc_now(),
            last_tokens_per_sec=tps,
            status_message=(
                f"Đã tạm dừng ({done_in_target}/{target_total} mục đã chọn hoàn tất)."
                if ctx.selected_set is not None
                else f"Đã tạm dừng ({completed_count}/{ctx.target_units} mục đã dịch)."
            ),
        )

    def _format_completion_message(
        self,
        ctx: _JobRunContext,
        done_in_target: int,
        target_total: int,
        skipped_in_scope: list[int],
        *,
        translated_title: Optional[str] = None,
        finished: bool = False,
    ) -> str:
        if finished:
            completed_count = self.storage.recount_completed(ctx.job_id)
            if ctx.selected_set is not None:
                return f"Hoàn tất! Đã dịch xong {done_in_target}/{target_total} mục đã chọn ({ctx.range_label})."
            if skipped_in_scope:
                return f"Hoàn tất! Đã dịch xong {done_in_target}/{target_total} mục (đã bỏ qua {format_unit_ranges(skipped_in_scope)})."
            return f"Hoàn tất! Đã dịch xong {completed_count}/{ctx.target_units} mục."

        completed_count = self.storage.recount_completed(ctx.job_id)
        if ctx.selected_set is not None:
            return f"Đã hoàn thành {done_in_target}/{target_total} mục cần dịch ({ctx.range_label}): {translated_title}"
        if skipped_in_scope:
            return f"Đã hoàn thành {done_in_target}/{target_total} mục (bỏ qua {format_unit_ranges(skipped_in_scope)}): {translated_title}"
        return f"Đã hoàn thành {completed_count}/{ctx.target_units}: {translated_title}"

    def _translate_book_metadata_if_needed(self, ctx: _JobRunContext) -> None:
        job = ctx.job
        self.storage.update_job_status(
            ctx.job_id,
            status="running",
            status_message=f"Đang dịch tên truyện: {job['title']}...",
        )
        orig_title = str(job.get("original_title") or job["title"])
        orig_author = str(job.get("original_author") or job.get("author") or "")
        tr_book_title, tr_author = translate_book_metadata(
            provider=job["provider"],
            model=job["model"],
            base_url=job["base_url"],
            api_key=ctx.api_key,
            title=orig_title,
            author=orig_author,
            source_lang=ctx.source_lang,
            genre=job["genre"],
            custom_notes=ctx.custom_notes,
            prompt_profile=ctx.prompt_profile_name,
            sampling_options=ctx.sampling_options,
            stop_event=ctx.stop_event,
        )
        self.storage.update_job_status(
            ctx.job_id,
            title=tr_book_title,
            original_title=orig_title,
            author=tr_author,
            original_author=orig_author,
            title_translated=True,
            status_message=f"Đã dịch tên truyện: {tr_book_title}",
        )
        job["title"] = tr_book_title
        job["author"] = tr_author

    def _load_partial_chapter_state(
        self,
        ch: dict[str, Any],
        total_subs: int,
    ) -> tuple[int, list[str], list[str], str, str]:
        raw_partial = (ch.get("partial_state_json") or "").strip()
        if raw_partial:
            try:
                pstate = json.loads(raw_partial)
                if (
                    isinstance(pstate, dict)
                    and pstate.get("total_sub_chunks") == total_subs
                    and 0 < int(pstate.get("done_sub_chunks") or 0) < total_subs
                ):
                    return (
                        int(pstate["done_sub_chunks"]),
                        list(pstate.get("translated_parts") or []),
                        list(pstate.get("footnote_parts") or []),
                        str(pstate.get("translated_title") or ch["title"]),
                        str(pstate.get("previous_tail") or ""),
                    )
            except Exception:
                pass
        return 0, [], [], ch["title"], ""

    def _translate_sub_chunk(
        self,
        ctx: _JobRunContext,
        ch: dict[str, Any],
        *,
        sub_i: int,
        total_subs: int,
        sub_text: str,
        previous_tail: str,
        total_retries: int,
    ) -> tuple[TranslationChunkResult, str]:
        job = ctx.job
        unit_idx = int(ch["unit_index"])
        if total_subs > 1:
            self.storage.update_job_status(
                ctx.job_id,
                status_message=f"Đang dịch {ch['title']} (đoạn {sub_i}/{total_subs})...",
            )

        def _on_retry(attempt: int, max_attempts: int, delay: float, err_msg: str) -> None:
            self.storage.update_chapter(ctx.job_id, unit_idx, retry_count=total_retries + attempt)
            reason = " (hết thời gian chờ AI)" if "timeout" in err_msg.lower() else ""
            self.storage.update_job_status(
                ctx.job_id,
                status_message=f"Đang thử lại ({attempt}/{max_attempts}) sau {delay:.0f}s cho {ch['title']}{reason}...",
            )

        fast_title = (
            _translate_bare_structural_title(ch["title"], ctx.source_lang)
            if (sub_i == 1 and job["has_chapters"])
            else None
        )
        need_inline_title = (
            sub_i == 1
            and bool(job["has_chapters"])
            and not fast_title
            and not ctx.profile.needs_separate_chapter_title_call
            and _should_translate_chapter_title(ch["title"], ctx.source_lang)
        )
        need_glossary = (unit_idx < int(job["total_units"]) or sub_i < total_subs)

        res = translate_chunk_with_retry(
            provider=job["provider"],
            model=job["model"],
            base_url=job["base_url"],
            api_key=ctx.api_key,
            genre=job["genre"],
            include_footnotes=ctx.eff_footnotes,
            title=ch["title"],
            source_chunk=sub_text,
            glossary=ctx.glossary,
            source_lang=ctx.source_lang,
            custom_notes=ctx.custom_notes,
            previous_tail=previous_tail,
            prompt_profile=ctx.prompt_profile_name,
            sampling_options=ctx.sampling_options,
            stop_event=ctx.stop_event,
            on_retry=_on_retry,
            include_title=need_inline_title,
            include_glossary=need_glossary,
        )

        resolved_title = ""
        if sub_i == 1 and job["has_chapters"]:
            if fast_title:
                resolved_title = fast_title
            elif ctx.profile.needs_separate_chapter_title_call and _should_translate_chapter_title(ch["title"], ctx.source_lang):
                resolved_title, _ = translate_book_metadata(
                    provider=job["provider"],
                    model=job["model"],
                    base_url=job["base_url"],
                    api_key=ctx.api_key,
                    title=ch["title"],
                    author="",
                    source_lang=ctx.source_lang,
                    genre=job["genre"],
                    custom_notes=ctx.custom_notes,
                    prompt_profile=ctx.prompt_profile_name,
                    sampling_options=ctx.sampling_options,
                    stop_event=ctx.stop_event,
                )
            elif need_inline_title and res.translated_title:
                resolved_title = res.translated_title
        return res, resolved_title

    def _translate_chapter(
        self,
        ctx: _JobRunContext,
        ch: dict[str, Any],
        done_in_target: int,
        target_total: int,
    ) -> Optional[str]:
        unit_idx = int(ch["unit_index"])
        self.storage.update_chapter(ctx.job_id, unit_idx, status="translating", error_message="")
        self.storage.update_job_status(
            ctx.job_id,
            current_unit=unit_idx,
            status="running",
            status_message=(
                f"Đang dịch mục {unit_idx}: {ch['title']} ({done_in_target + 1}/{target_total} mục đã chọn)..."
                if ctx.selected_set is not None
                else f"Đang dịch {ch['title']} ({unit_idx}/{ctx.target_units})..."
            ),
        )

        sub_chunks = split_long_chapter_for_llm(ch["source_text"], max_chars=ctx.max_chunk_chars)
        done_sub_chunks, translated_parts, footnote_parts, translated_title, previous_tail = (
            self._load_partial_chapter_state(ch, len(sub_chunks))
        )
        total_retries = int(ch.get("retry_count") or 0)

        for sub_i, sub_text in enumerate(sub_chunks, start=1):
            if sub_i <= done_sub_chunks:
                continue
            if ctx.stop_event.is_set():
                self.storage.update_chapter(ctx.job_id, unit_idx, status="pending")
                completed_count = self.storage.recount_completed(ctx.job_id)
                tps = ctx.speed_tracker.final_tokens_per_sec() if ctx.speed_tracker is not None else None
                self.storage.update_job_status(
                    ctx.job_id,
                    status="paused",
                    completed_units=completed_count,
                    finished_at=utc_now(),
                    last_tokens_per_sec=tps,
                    status_message=f"Đã tạm dừng ({completed_count}/{ctx.target_units} mục đã dịch).",
                )
                return None

            res, resolved_title = self._translate_sub_chunk(
                ctx,
                ch,
                sub_i=sub_i,
                total_subs=len(sub_chunks),
                sub_text=sub_text,
                previous_tail=previous_tail,
                total_retries=total_retries,
            )
            total_retries += res.retries_used
            if resolved_title:
                translated_title = resolved_title

            translated_sub_text = res.translated_text.strip()
            if ctx.polish_spec and ctx.prompt_profile_name == "hunyuan_mt":
                if ctx.stop_event.is_set():
                    raise InterruptedError("Đã tạm dừng trong khi chuẩn bị Pass 2.")
                self.storage.update_job_status(
                    ctx.job_id,
                    status_message=f"Đang nhuận sắc & chỉnh xưng hô (Pass 2) cho {ch['title']}"
                    + (f" (đoạn {sub_i}/{len(sub_chunks)})..." if len(sub_chunks) > 1 else "..."),
                )
                translated_sub_text = polish_vietnamese_translation(
                    draft_text=translated_sub_text,
                    provider=ctx.polish_spec["provider"],
                    model=ctx.polish_spec["model"],
                    base_url=ctx.polish_spec["base_url"],
                    api_key=ctx.polish_api_key,
                    source_text=sub_text,
                    source_lang=ctx.source_lang,
                    genre=ctx.job["genre"],
                    custom_notes=ctx.custom_notes,
                    previous_tail=previous_tail,
                    sampling_options=ctx.polish_spec.get("sampling_options"),
                    stop_event=ctx.stop_event,
                )

            translated_parts.append(translated_sub_text)
            if ctx.eff_footnotes and res.footnotes_text.strip():
                footnote_parts.append(res.footnotes_text.strip())
            if ctx.profile.supports_glossary:
                ctx.glossary = merge_glossary(ctx.glossary, res.glossary_updates)

            paras = [p.strip() for p in translated_sub_text.split("\n\n") if p.strip()]
            previous_tail = "\n\n".join(paras[-2:])[-300:] if paras else ""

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
                self.storage.update_chapter(ctx.job_id, unit_idx, partial_state_json=partial_payload)
                self.storage.update_job_status(ctx.job_id, glossary=ctx.glossary)

        full_translation = "\n\n".join(p for p in translated_parts if p)
        full_footnotes = "\n".join(f for f in footnote_parts if f)
        invalid_reason = validate_chunk_translation(ch["source_text"], full_translation, source_lang=ctx.source_lang)
        if invalid_reason:
            raise RuntimeError(f"Chương {unit_idx} ({ch['title']}) có bản dịch không hợp lệ: {invalid_reason}")

        self.storage.update_chapter(
            ctx.job_id,
            unit_idx,
            title=translated_title if (translated_title and translated_title != ch["title"]) else None,
            status="completed",
            translated_text=full_translation,
            footnotes_text=full_footnotes,
            partial_state_json="",
            retry_count=total_retries,
            error_message="",
        )
        return translated_title

    def _run_job(self, job_id: str, stop_event: threading.Event) -> None:
        tracker = SpeedTracker()
        with self._lock:
            self._speed_trackers[job_id] = tracker
        try:
            job = self.storage.get_job(job_id)
            if not job:
                return
            ctx = self._build_run_context(job_id, job, stop_event)
            ctx.speed_tracker = tracker

            chapters = self.storage.get_chapters(job_id, only_completed=False)
            base_chapters = [
                ch
                for ch in chapters
                if (int(ch["unit_index"]) in ctx.selected_set if ctx.selected_set is not None else int(ch["unit_index"]) <= ctx.target_units)
            ]
            skipped_in_scope = [int(ch["unit_index"]) for ch in base_chapters if int(ch["unit_index"]) in ctx.skipped_set]
            target_chapters = [ch for ch in base_chapters if int(ch["unit_index"]) not in ctx.skipped_set]
            already_done_indices = [int(ch["unit_index"]) for ch in target_chapters if ch["status"] == "completed"]
            pending_chapters = [ch for ch in target_chapters if ch["status"] != "completed"]
            done_in_target = len(already_done_indices)
            target_total = len(target_chapters)

            if not pending_chapters:
                completed_count = self.storage.recount_completed(job_id)
                if target_total == 0:
                    done_msg = f"Tất cả mục trong phạm vi đều nằm trong danh sách bỏ qua ({ctx.skip_label})."
                elif ctx.selected_set is not None:
                    done_msg = f"Tất cả {target_total} mục cần dịch ({format_unit_ranges([int(c['unit_index']) for c in target_chapters])}) đều đã được dịch trước đó — không dịch lại."
                elif skipped_in_scope:
                    done_msg = f"Hoàn tất! Đã dịch đủ {done_in_target}/{target_total} mục (bỏ qua: {format_unit_ranges(skipped_in_scope)})."
                else:
                    done_msg = f"Hoàn tất! Tất cả {target_total} mục đã được dịch trước đó."
                self.storage.update_job_status(
                    job_id,
                    status="completed",
                    completed_units=completed_count,
                    finished_at=utc_now(),
                    status_message=done_msg,
                )
                return

            self.storage.update_job_status(job_id, last_tokens_per_sec=0.0)

            with track_translation_speed(tracker):
                skip_notes: list[str] = []
                if already_done_indices:
                    skip_notes.append(f"đã dịch {len(already_done_indices)} mục ({format_unit_ranges(already_done_indices)})")
                if skipped_in_scope:
                    skip_notes.append(f"bỏ qua {len(skipped_in_scope)} mục ({format_unit_ranges(skipped_in_scope)})")
                if skip_notes and (ctx.selected_set is not None or skipped_in_scope):
                    self.storage.update_job_status(
                        job_id,
                        status="running",
                        status_message=f"Giữ nguyên {'; '.join(skip_notes)} — chuẩn bị dịch {len(pending_chapters)} mục còn lại...",
                    )

                if not job.get("title_translated"):
                    if stop_event.is_set():
                        self._pause_with_counts(ctx, done_in_target, target_total)
                        return
                    self._translate_book_metadata_if_needed(ctx)

                for ch in pending_chapters:
                    if stop_event.is_set():
                        self._pause_with_counts(ctx, done_in_target, target_total)
                        return
                    translated_title = self._translate_chapter(ctx, ch, done_in_target, target_total)
                    if translated_title is None:
                        return
                    done_in_target += 1
                    completed_count = self.storage.recount_completed(job_id)
                    self.storage.update_job_status(
                        job_id,
                        completed_units=completed_count,
                        glossary=ctx.glossary,
                        last_tokens_per_sec=tracker.final_tokens_per_sec(),
                        status_message=self._format_completion_message(
                            ctx, done_in_target, target_total, skipped_in_scope, translated_title=translated_title
                        ),
                    )

                completed_count = self.storage.recount_completed(job_id)
                self.storage.update_job_status(
                    job_id,
                    status="completed",
                    completed_units=completed_count,
                    finished_at=utc_now(),
                    last_tokens_per_sec=tracker.final_tokens_per_sec(),
                    status_message=self._format_completion_message(
                        ctx, done_in_target, target_total, skipped_in_scope, finished=True
                    ),
                )

        except InterruptedError:
            job = self.storage.get_job(job_id)
            if job:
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
                    finished_at=utc_now(),
                    last_tokens_per_sec=tracker.final_tokens_per_sec(),
                    status_message=pause_msg,
                )
        except Exception as exc:
            safe_err = redact_sensitive_error(str(exc))
            for ch in self.storage.get_chapters(job_id):
                if ch["status"] == "translating":
                    self.storage.update_chapter(
                        job_id,
                        int(ch["unit_index"]),
                        status="failed",
                        error_message=safe_err,
                    )
            completed_count = self.storage.recount_completed(job_id)
            self.storage.update_job_status(
                job_id,
                status="failed",
                completed_units=completed_count,
                finished_at=utc_now(),
                error_message=safe_err,
                last_tokens_per_sec=tracker.final_tokens_per_sec(),
                status_message=f"Gặp lỗi: {safe_err}",
            )
        finally:
            with self._lock:
                if self._speed_trackers.get(job_id) is tracker:
                    self._speed_trackers.pop(job_id, None)
