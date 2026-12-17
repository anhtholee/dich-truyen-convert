from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

MIN_LIVE_STREAM_TOKENS = 3
MIN_LIVE_STREAM_SECONDS = 0.2
MIN_DURATION_SECONDS = 0.001


class SpeedTracker:
    """Thread-safe accumulator for completed generation telemetry and active stream tok/s."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.completed_tokens: int = 0
        self.completed_duration: float = 0.0
        self._stream_tokens: int = 0
        self._stream_start: Optional[float] = None

    def record_stream_token(self, token_count: int = 1) -> None:
        now = time.perf_counter()
        with self._lock:
            if self._stream_start is None:
                self._stream_start = now
            self._stream_tokens += max(1, int(token_count))

    def reset_stream(self) -> None:
        with self._lock:
            self._stream_tokens = 0
            self._stream_start = None

    def record_completion(self, output_tokens: int, duration_seconds: float) -> None:
        tokens = max(0, int(output_tokens))
        duration = max(MIN_DURATION_SECONDS, float(duration_seconds))
        with self._lock:
            self._stream_tokens = 0
            self._stream_start = None
            if tokens > 0:
                self.completed_tokens += tokens
                self.completed_duration += duration

    def current_tokens_per_sec(self) -> Optional[float]:
        """Return live blended speed (tok/s) while streaming/running, or completed speed between calls."""
        now = time.perf_counter()
        with self._lock:
            total_tokens = self.completed_tokens
            total_duration = self.completed_duration
            stream_tokens = self._stream_tokens
            stream_start = self._stream_start

        if stream_tokens > 0 and stream_start is not None:
            stream_elapsed = max(0.0, now - stream_start)
            # Wait briefly on the very first uncompleted call so token #1 does not flash extreme spikes.
            if total_tokens > 0 or (
                stream_tokens >= MIN_LIVE_STREAM_TOKENS and stream_elapsed >= MIN_LIVE_STREAM_SECONDS
            ):
                comb_tokens = total_tokens + stream_tokens
                comb_duration = total_duration + max(MIN_DURATION_SECONDS, stream_elapsed)
                return round(comb_tokens / comb_duration, 1)
            return None

        if total_tokens > 0 and total_duration > 0:
            return round(total_tokens / total_duration, 1)
        return None

    def final_tokens_per_sec(self) -> Optional[float]:
        with self._lock:
            if self.completed_tokens <= 0 or self.completed_duration <= 0:
                return None
            return round(self.completed_tokens / self.completed_duration, 1)


_ACTIVE_SPEED_TRACKER: ContextVar[Optional[SpeedTracker]] = ContextVar(
    "active_speed_tracker",
    default=None,
)


def get_active_speed_tracker() -> Optional[SpeedTracker]:
    """Return the SpeedTracker bound to the current translation execution context, if any."""
    return _ACTIVE_SPEED_TRACKER.get()


@contextmanager
def track_translation_speed(tracker: Optional[SpeedTracker] = None) -> Iterator[SpeedTracker]:
    """Bind a SpeedTracker into contextvars for the duration of a translation run."""
    active = tracker if tracker is not None else SpeedTracker()
    token = _ACTIVE_SPEED_TRACKER.set(active)
    try:
        yield active
    finally:
        _ACTIVE_SPEED_TRACKER.reset(token)
