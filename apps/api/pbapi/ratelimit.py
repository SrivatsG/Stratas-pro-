"""In-memory sliding-window limits for sign-in and sign-up.

Counts live in the API process. That is enough for the single API container in
infra/docker; running several API processes multiplies the allowance by the number
of processes, and a restart clears the counts. Move this to the database or Redis
before scaling the API out.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from typing import Callable

MAX_KEYS = 50_000   # bound memory under a flood of distinct emails or addresses


class SlidingWindow:
    """At most `limit` hits per key in any `window_s` seconds."""

    def __init__(self, limit: int, window_s: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def _live(self, key: str, now: float) -> deque[float] | None:
        hits = self._hits.get(key)
        if hits is None:
            return None
        while hits and hits[0] <= now - self.window_s:
            hits.popleft()
        if not hits:
            del self._hits[key]
            return None
        return hits

    def retry_after(self, key: str) -> int:
        """Seconds until `key` may try again; 0 when it is under the limit."""
        if self.limit <= 0:
            return 0
        with self._lock:
            now = self.clock()
            hits = self._live(key, now)
            if hits is None or len(hits) < self.limit:
                return 0
            return max(1, math.ceil(hits[0] + self.window_s - now))

    def hit(self, key: str) -> None:
        if self.limit <= 0:
            return
        with self._lock:
            now = self.clock()
            hits = self._live(key, now)
            if hits is None:
                hits = self._hits[key] = deque()
                while len(self._hits) > MAX_KEYS:
                    self._hits.popitem(last=False)
            else:
                self._hits.move_to_end(key)
            hits.append(now)
            while len(hits) > self.limit:
                hits.popleft()

    def reset(self, key: str) -> None:
        with self._lock:
            self._hits.pop(key, None)


class AuthLimits:
    """Failed sign-ins per account and per client address, and sign-ups per address."""

    def __init__(self, *, account_failures: int, address_failures: int, window_s: float, signups_per_hour: int,
                 clock: Callable[[], float] = time.monotonic):
        self.account = SlidingWindow(account_failures, window_s, clock)
        self.address = SlidingWindow(address_failures, window_s, clock)
        self.signup = SlidingWindow(signups_per_hour, 3600, clock)
