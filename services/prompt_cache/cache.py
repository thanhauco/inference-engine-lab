"""Response caches: exact-match (prompt cache) and semantic (embedding) cache.

Both reduce cost and latency by reusing prior responses:

  - PromptCache  : exact key match (hash of model+messages), LRU with TTL.
  - SemanticCache: cosine-similarity match against cached prompt embeddings.

The semantic cache uses a pluggable embedding function so it stays dependency-free
for tests; in production you would pass a real sentence-embedding model.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from collections.abc import Callable


def _hash_key(parts: list[str]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class PromptCache:
    """Exact-match LRU response cache with TTL."""

    def __init__(self, max_size: int = 1024, ttl_seconds: float = 3600) -> None:
        self.max_size = max_size
        self.ttl = ttl_seconds
        self._store: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def key(self, model: str, prompt: str) -> str:
        return _hash_key([model, prompt])

    def get(self, model: str, prompt: str) -> str | None:
        k = self.key(model, prompt)
        item = self._store.get(k)
        if item is None:
            self.misses += 1
            return None
        ts, value = item
        if time.time() - ts > self.ttl:
            del self._store[k]
            self.misses += 1
            return None
        self._store.move_to_end(k)
        self.hits += 1
        return value

    def put(self, model: str, prompt: str, response: str) -> None:
        k = self.key(model, prompt)
        self._store[k] = (time.time(), response)
        self._store.move_to_end(k)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class SemanticCache:
    """Cosine-similarity response cache over prompt embeddings."""

    def __init__(self, embed: Callable[[str], list[float]], threshold: float = 0.95) -> None:
        self.embed = embed
        self.threshold = threshold
        self._entries: list[tuple[list[float], str]] = []
        self.hits = 0
        self.misses = 0

    def get(self, prompt: str) -> str | None:
        q = self.embed(prompt)
        best_sim = 0.0
        best_val: str | None = None
        for vec, value in self._entries:
            sim = _cosine(q, vec)
            if sim > best_sim:
                best_sim, best_val = sim, value
        if best_val is not None and best_sim >= self.threshold:
            self.hits += 1
            return best_val
        self.misses += 1
        return None

    def put(self, prompt: str, response: str) -> None:
        self._entries.append((self.embed(prompt), response))
