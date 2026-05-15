"""Per-tenant token usage and cost accounting.

Records prompt/completion tokens per tenant and converts them to a dollar cost via
a simple per-1K-token price table. This is the metering layer behind quotas,
billing, and the cost-optimizer.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class PriceTable:
    # USD per 1K tokens
    prompt_per_1k: float = 0.0005
    completion_per_1k: float = 0.0015


class TokenAccounting:
    def __init__(self, prices: dict[str, PriceTable] | None = None) -> None:
        self._usage: dict[str, Usage] = {}
        self._prices = prices or {}
        self._default_price = PriceTable()
        self._lock = threading.Lock()

    def record(self, tenant: str, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            u = self._usage.setdefault(tenant, Usage())
            u.prompt_tokens += prompt_tokens
            u.completion_tokens += completion_tokens
            u.requests += 1

    def usage(self, tenant: str) -> Usage:
        return self._usage.get(tenant, Usage())

    def cost(self, tenant: str, model: str = "") -> float:
        u = self.usage(tenant)
        price = self._prices.get(model, self._default_price)
        return (
            u.prompt_tokens / 1000 * price.prompt_per_1k
            + u.completion_tokens / 1000 * price.completion_per_1k
        )

    def report(self) -> dict[str, dict]:
        return {
            tenant: {
                "requests": u.requests,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "total_tokens": u.total_tokens,
                "cost_usd": round(self.cost(tenant), 6),
            }
            for tenant, u in self._usage.items()
        }
