from __future__ import annotations

import gc
import json
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.storage import JobStorage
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
            '"Huynh đệ, ngươi rốt cuộc đã chuẩn bị xong chưa?" Lý Thanh khẽ hỏi, ánh mắt lộ vẻ kiên định.'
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


@contextmanager
def temp_job_env(
    db_name: str = "test.db",
    *,
    with_worker: bool = True,
    patch_main: bool = True,
):
    """Create an isolated temporary SQLite JobStorage (and optional worker) for tests."""
    temp_storage = None
    temp_worker = None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        temp_storage = JobStorage(db_path=Path(tmp) / db_name)
        temp_worker = TranslationWorkerManager(temp_storage) if with_worker else None
        stack = ExitStack()
        try:
            if patch_main:
                stack.enter_context(patch("app.main.storage", temp_storage))
                if with_worker:
                    stack.enter_context(patch("app.main.worker_manager", temp_worker))
            yield temp_storage, temp_worker
        finally:
            stack.close()
            if temp_worker is not None:
                for thread in list(temp_worker._threads.values()):
                    thread.join(timeout=2.0)
            temp_worker = None
            temp_storage = None
            gc.collect()


def wait_for_job_done(
    client,
    job_id: str,
    *,
    max_polls: int = 50,
    interval: float = 0.04,
    extra_stop=None,
) -> dict:
    """Poll GET /api/jobs/{job_id} until the job finishes or extra_stop matches."""
    st = {}
    for _ in range(max_polls):
        st = client.get(f"/api/jobs/{job_id}").json()
        if extra_stop is not None and extra_stop(st):
            return st
        if not st.get("is_running", False) and st["job"]["status"] in {"completed", "failed"}:
            return st
        time.sleep(interval)
    return client.get(f"/api/jobs/{job_id}").json()


def make_ndjson_lines(text: str) -> list[str]:
    """Split text into two Ollama-style NDJSON streaming chunks plus a done sentinel."""
    mid = max(1, len(text) // 2)
    chunks = [text[:mid], text[mid:]] if len(text) > 1 else [text]
    lines = [
        json.dumps({"message": {"role": "assistant", "content": part}, "done": False}, ensure_ascii=False)
        for part in chunks
        if part
    ]
    lines.append(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}, ensure_ascii=False))
    return lines


class FakeOllamaStreamResponse:
    """Minimal context-managed streaming response stand-in for httpx.Client.stream."""

    def __init__(self, lines=None, status_code: int = 200, body: bytes = b""):
        self._lines = list(lines or [])
        self.status_code = status_code
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self) -> bytes:
        return self._body

    def iter_lines(self):
        for line in self._lines:
            yield line


class FakeOllamaClient:
    """Configurable stand-in for httpx.Client supporting stream() and post()."""

    def __init__(self, handler=None, *, post_handler=None, on_close=None, **kwargs):
        self._handler = handler
        self._post_handler = post_handler
        self._on_close = on_close
        self.timeout = kwargs.get("timeout")
        self.init_kwargs = kwargs

    def close(self) -> None:
        if self._on_close is not None:
            self._on_close()

    def stream(self, method: str, url: str, json=None, **kwargs):
        if self._handler is None:
            raise NotImplementedError("stream handler not configured")
        return self._handler(method, url, json or {}, self, **kwargs)

    def post(self, url: str, json=None, **kwargs):
        if self._post_handler is None:
            raise NotImplementedError("post handler not configured")
        return self._post_handler(url, json or {}, self, **kwargs)
