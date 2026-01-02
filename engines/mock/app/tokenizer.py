"""Deterministic, dependency-free tokenizer for reproducible benchmarks.

This is NOT a real BPE tokenizer. It splits on whitespace/punctuation and maps
tokens to stable integer ids via a rolling vocabulary. The point is reproducible,
inspectable token sequences so the KV cache, scheduler, and prefix cache can be
studied without pulling in heavyweight model dependencies.
"""

from __future__ import annotations

import re
import threading

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class Tokenizer:
    """A trivial, deterministic word/punctuation tokenizer with a growing vocab."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self._inv: dict[int, str] = {0: "<pad>", 1: "<eos>"}

    @property
    def eos_id(self) -> int:
        return 1

    def _id_for(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            with self._lock:
                tid = self._vocab.get(piece)
                if tid is None:
                    tid = len(self._vocab)
                    self._vocab[piece] = tid
                    self._inv[tid] = piece
        return tid

    def encode(self, text: str) -> list[int]:
        return [self._id_for(p) for p in _WORD_RE.findall(text)]

    def decode(self, ids: list[int]) -> str:
        pieces = [self._inv.get(i, "") for i in ids if i not in (0, 1)]
        out = ""
        for p in pieces:
            if p and re.match(r"\w", p) and out and not out.endswith((" ", "\n")):
                out += " "
            out += p
        return out.strip()


# Module-level singleton so the engine and prefix cache share one vocabulary.
tokenizer = Tokenizer()
