"""Engine registry: maps model names to pools of backend replicas.

Configuration comes from the ENGINES env var (JSON) or falls back to a single
mock engine. Each entry is: model -> list of replica base URLs.

Example ENGINES value:
    {
      "mock-llama3": ["http://mock-engine:9000"],
      "llama3-vllm": ["http://vllm:8000", "http://vllm-2:8000"]
    }
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class Replica:
    base_url: str
    inflight: int = 0
    healthy: bool = True


@dataclass
class EnginePool:
    model: str
    replicas: list[Replica] = field(default_factory=list)


def load_pools() -> dict[str, EnginePool]:
    raw = os.getenv("ENGINES")
    if raw:
        config = json.loads(raw)
    else:
        config = {"mock-llama3": [os.getenv("MOCK_ENGINE_URL", "http://localhost:9000")]}

    pools: dict[str, EnginePool] = {}
    for model, urls in config.items():
        pools[model] = EnginePool(
            model=model, replicas=[Replica(base_url=u.rstrip("/")) for u in urls]
        )
    return pools
