"""Load balancer: pick a replica from an engine pool.

Strategies:
  - least_loaded: fewest in-flight requests (default)
  - round_robin:  rotate through replicas
  - random:       uniform random choice
"""

from __future__ import annotations

import itertools
import os
import random

from .registry import EnginePool, Replica


class LoadBalancer:
    def __init__(self, strategy: str | None = None) -> None:
        self.strategy = strategy or os.getenv("LB_STRATEGY", "least_loaded")
        self._rr: dict[str, itertools.cycle] = {}

    def pick(self, pool: EnginePool) -> Replica:
        healthy = [r for r in pool.replicas if r.healthy]
        candidates = healthy or pool.replicas
        if not candidates:
            raise RuntimeError(f"no replicas for model {pool.model}")

        if self.strategy == "round_robin":
            cyc = self._rr.setdefault(pool.model, itertools.cycle(range(len(candidates))))
            return candidates[next(cyc) % len(candidates)]
        if self.strategy == "random":
            return random.choice(candidates)
        # least_loaded (default)
        return min(candidates, key=lambda r: r.inflight)
