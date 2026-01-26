"""Model router: resolve a request to an engine pool, then a replica.

Routing policy is intentionally simple and pluggable:
  1. exact model-name match against the registry
  2. optional alias map (e.g. "gpt-3.5-turbo" -> "mock-llama3")
  3. fallback to a default model

Real systems extend step 2/3 with latency-, cost-, or quality-aware policies;
that logic lives in services/model-router-service in the advanced build.
"""

from __future__ import annotations

import os

from .balancer import LoadBalancer
from .registry import EnginePool, Replica, load_pools


class Router:
    def __init__(self) -> None:
        self.pools: dict[str, EnginePool] = load_pools()
        self.balancer = LoadBalancer()
        self.default_model = os.getenv("DEFAULT_MODEL", next(iter(self.pools), "mock-llama3"))
        self.aliases = self._load_aliases()

    @staticmethod
    def _load_aliases() -> dict[str, str]:
        raw = os.getenv("MODEL_ALIASES")
        if not raw:
            return {"gpt-3.5-turbo": "mock-llama3", "gpt-4": "mock-llama3"}
        import json

        return json.loads(raw)

    def resolve_model(self, model: str | None) -> str:
        if model and model in self.pools:
            return model
        if model and model in self.aliases and self.aliases[model] in self.pools:
            return self.aliases[model]
        return self.default_model

    def pick_replica(self, model: str | None) -> tuple[str, Replica]:
        resolved = self.resolve_model(model)
        pool = self.pools[resolved]
        return resolved, self.balancer.pick(pool)

    def models(self) -> list[str]:
        return list(self.pools.keys())
