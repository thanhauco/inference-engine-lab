"""Token-bucket rate limiter, keyed per tenant/API key.

A bucket holds up to ``capacity`` tokens and refills at ``refill_per_sec``. Each
request tries to consume N tokens (default 1, or the request's token estimate).
This is the standard mechanism behind per-tenant request/throughput quotas.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class _Bucket:
    capacity: float
    tokens: float
    refill_per_sec: float
    last: float


class RateLimiter:
    def __init__(self, capacity: float = 60, refill_per_sec: float = 1.0) -> None:
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def _bucket(self, key: str) -> _Bucket:
        b = self._buckets.get(key)
        if b is None:
            b = _Bucket(self.capacity, self.capacity, self.refill_per_sec, time.monotonic())
            self._buckets[key] = b
        return b

    def allow(self, key: str, cost: float = 1.0) -> bool:
        """Try to consume ``cost`` tokens for ``key``. Returns True if allowed."""
        with self._lock:
            b = self._bucket(key)
            now = time.monotonic()
            b.tokens = min(b.capacity, b.tokens + (now - b.last) * b.refill_per_sec)
            b.last = now
            if b.tokens >= cost:
                b.tokens -= cost
                return True
            return False

    def remaining(self, key: str) -> float:
        with self._lock:
            b = self._bucket(key)
            now = time.monotonic()
            return min(b.capacity, b.tokens + (now - b.last) * b.refill_per_sec)
