"""Abuse protection for a public demo.

Counters live in memory: they reset on restart and belong to one process, so
run a single worker.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import Request

DAY = 86_400


class LimitReached(Exception):
    def __init__(self, code: str, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_after = retry_after


class RateLimiter:
    """At most `per_client` hits per window and client, and `per_day` in total."""

    def __init__(
        self,
        per_client: int,
        window_seconds: int,
        per_day: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._per_client = per_client
        self._window = window_seconds
        self._per_day = per_day
        self._clock = clock
        self._lock = threading.Lock()
        self._clients: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()

    @staticmethod
    def _expire(hits: deque[float], cutoff: float) -> None:
        while hits and hits[0] <= cutoff:
            hits.popleft()

    def hit(self, client: str) -> None:
        with self._lock:
            now = self._clock()
            for key in list(self._clients):
                self._expire(self._clients[key], now - self._window)
                if not self._clients[key]:
                    del self._clients[key]
            self._expire(self._all, now - DAY)

            hits = self._clients.setdefault(client, deque())
            if len(hits) >= self._per_client:
                raise LimitReached(
                    "rate_limited",
                    "Too many requests from this connection.",
                    math.ceil(hits[0] + self._window - now),
                )
            if self._per_day is not None and len(self._all) >= self._per_day:
                raise LimitReached(
                    "daily_limit",
                    "The demo reached its daily number of AI analyses.",
                    math.ceil(self._all[0] + DAY - now),
                )
            hits.append(now)
            if self._per_day is not None:
                self._all.append(now)


def client_id(request: Request, trusted_header: str | None) -> str:
    if trusted_header and (value := request.headers.get(trusted_header)):
        return value.strip()
    return request.client.host if request.client else "unknown"
