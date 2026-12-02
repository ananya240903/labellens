"""Per-client rate limiting with a token bucket.

Each client has a bucket holding up to `burst` tokens. Every request takes one
token; tokens refill continuously at `per_minute / 60` per second. So a client
can make `burst` requests at once, then `per_minute` per minute on average.
When the bucket is empty the request is refused with HTTP 429 and a
Retry-After header saying how long until the next token.

Why: /scan runs OCR and the model, about a second of CPU each. Without a
limit, one script could keep the server busy for everyone else.

Limits of this version: buckets live in this process's memory, so with
several server processes each keeps its own count, and a restart resets
them. A multi-server deployment would keep the buckets in a shared store
such as Redis.
"""

from __future__ import annotations

import math
import threading
import time


class TokenBucketLimiter:
    def __init__(self, per_minute: float, burst: int, clock=time.monotonic, forget_after: float = 3600):
        self.rate = per_minute / 60.0       # tokens per second
        self.burst = burst
        self.clock = clock                  # injectable, so tests need not sleep
        self.forget_after = forget_after    # drop buckets idle this long (seconds)
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, time of last update)
        self._lock = threading.Lock()       # endpoints run in a thread pool
        self._next_cleanup = clock() + forget_after

    def take(self, key: str) -> float:
        """Take a token for `key`. Returns 0 if allowed, otherwise the seconds
        to wait before a token is available."""
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.burst), now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[key] = (tokens - 1, now)
                wait = 0.0
            else:
                self._buckets[key] = (tokens, now)
                wait = (1 - tokens) / self.rate
            if now >= self._next_cleanup:   # keep memory bounded: forget idle clients
                self._buckets = {k: v for k, v in self._buckets.items() if now - v[1] < self.forget_after}
                self._next_cleanup = now + self.forget_after
        return wait

    @staticmethod
    def retry_after(wait: float) -> str:
        return str(max(1, math.ceil(wait)))  # whole seconds, at least 1, as HTTP expects
