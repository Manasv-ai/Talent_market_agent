"""Tiny in-memory sliding-window limiter (single-process; fine for one Render instance)."""
from __future__ import annotations

import time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_seconds: float):
        self.limit, self.window = limit, window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._last_sweep = time.monotonic()

    def hit(self, key: str) -> tuple[bool, int]:
        """Record an attempt. Returns (allowed, seconds_until_allowed)."""
        now = time.monotonic()
        q = self._events[key]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False, int(self.window - (now - q[0])) + 1
        q.append(now)
        if now - self._last_sweep > 300:          # drop idle keys so memory cannot grow unbounded
            self._last_sweep = now
            for k in [k for k, v in self._events.items() if not v or now - v[-1] > self.window]:
                del self._events[k]
        return True, 0
