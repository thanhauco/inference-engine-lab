"""Speculative decoding (draft-then-verify), modeled deterministically.

A small *draft* model proposes ``k`` tokens cheaply; the large *target* model
verifies them in a single pass. Accepted tokens are free speedup; the first
rejected token is replaced by the target's own token and the loop restarts.

Here there is no real model, so we simulate acceptance with a tunable acceptance
probability. The value of this module is the *control flow* and the metrics it
produces (acceptance rate, speedup), which mirror real systems.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class SpecResult:
    proposed: int
    accepted: int
    target_passes: int

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0


class SpeculativeDecoder:
    """Simulates the draft/verify loop for ``num_tokens`` of output."""

    def __init__(self, draft_len: int = 4, acceptance: float = 0.7, seed: int | None = None) -> None:
        self.draft_len = draft_len
        self.acceptance = acceptance
        self._rng = random.Random(seed)

    def run(self, num_tokens: int) -> SpecResult:
        produced = 0
        proposed = 0
        accepted = 0
        target_passes = 0
        while produced < num_tokens:
            k = min(self.draft_len, num_tokens - produced)
            proposed += k
            target_passes += 1  # one parallel verification pass
            n_accept = 0
            for _ in range(k):
                if self._rng.random() < self.acceptance:
                    n_accept += 1
                else:
                    break
            accepted += n_accept
            # Accept n_accept drafted tokens, plus one "correction" token from target.
            produced += n_accept + 1
        return SpecResult(proposed=proposed, accepted=accepted, target_passes=target_passes)

    def speedup_vs_autoregressive(self, result: SpecResult, num_tokens: int) -> float:
        """Rough speedup = tokens produced / target forward passes."""
        if result.target_passes == 0:
            return 1.0
        return num_tokens / result.target_passes
