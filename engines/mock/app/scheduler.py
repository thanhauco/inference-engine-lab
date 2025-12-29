"""Continuous-batching scheduler.

Unlike static batching (wait for the slowest request before starting new work),
this scheduler re-packs the running batch every decode *step*: finished sequences
free their KV blocks and waiting sequences are admitted into the freed slots.

It also integrates the prefix cache (reuse shared prompt KV) and exposes the
metrics that make engine behavior observable. There is no real model math — token
generation is simulated with small sleeps so latency/throughput are measurable.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from . import metrics
from .paged_kv import BlockTable, PagedKVCache
from .prefix_cache import PrefixCache
from .tokenizer import tokenizer


@dataclass
class Request:
    rid: str
    prompt_token_ids: list[int]
    max_tokens: int
    model: str = "mock-llama3"
    # runtime state
    table: BlockTable | None = None
    generated: list[int] = field(default_factory=list)
    prefix_tokens: int = 0
    enqueued_at: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)  # streamed tokens


class Scheduler:
    """Single-loop continuous-batching scheduler with prefix caching."""

    def __init__(
        self,
        kv: PagedKVCache | None = None,
        max_batch: int = 16,
        prefill_token_time: float = 0.0008,
        decode_token_time: float = 0.006,
        enable_prefix_cache: bool = True,
    ) -> None:
        self.kv = kv or PagedKVCache(num_blocks=512, block_size=16)
        self.prefix_cache = PrefixCache(self.kv)
        self.max_batch = max_batch
        self.prefill_token_time = prefill_token_time
        self.decode_token_time = decode_token_time
        self.enable_prefix_cache = enable_prefix_cache

        self._waiting: asyncio.Queue[Request] = asyncio.Queue()
        self._running: list[Request] = []
        self._loop_task: asyncio.Task | None = None
        self._stop = False

        metrics.kv_blocks_total.set(self.kv.num_blocks)

    # ---- lifecycle --------------------------------------------------------
    def start(self) -> None:
        if self._loop_task is None:
            self._loop_task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stop = True
        if self._loop_task:
            await self._loop_task

    async def submit(self, req: Request) -> None:
        metrics.requests_total.labels(model=req.model).inc()
        await self._waiting.put(req)
        metrics.queue_depth.set(self._waiting.qsize())

    # ---- admission --------------------------------------------------------
    def _admit(self, req: Request) -> bool:
        """Try to admit a waiting request: prefix lookup + KV allocation."""
        table = self.kv.new_table()
        prefix_tokens = 0

        if self.enable_prefix_cache:
            match = self.prefix_cache.lookup(req.prompt_token_ids)
            if match.num_tokens > 0:
                self.kv.attach_shared(table, match.block_ids, match.num_tokens)
                prefix_tokens = match.num_tokens

        to_prefill = len(req.prompt_token_ids) - prefix_tokens
        if not self.kv.can_allocate(to_prefill):
            self.kv.free(table)
            return False

        self.kv.append_tokens(table, to_prefill)
        if self.enable_prefix_cache and prefix_tokens == 0:
            self.prefix_cache.insert(req.prompt_token_ids, table)

        req.table = table
        req.prefix_tokens = prefix_tokens
        self._running.append(req)
        return True

    # ---- main loop --------------------------------------------------------
    async def _run_loop(self) -> None:
        while not self._stop:
            # 1. Admit waiting requests into free batch slots.
            while len(self._running) < self.max_batch and not self._waiting.empty():
                req = self._waiting.get_nowait()
                if not self._admit(req):
                    # KV pressure: put it back and stop admitting this round.
                    await self._waiting.put(req)
                    break

            metrics.queue_depth.set(self._waiting.qsize())
            metrics.running_batch.set(len(self._running))
            self._update_kv_metrics()

            if not self._running:
                await asyncio.sleep(0.001)
                continue

            # 2. One decode step for every running sequence (continuous batching).
            await self._decode_step()

        # drain on shutdown
        for req in self._running:
            self.kv.free(req.table)

    async def _decode_step(self) -> None:
        step_started = time.perf_counter()
        finished: list[Request] = []

        for req in self._running:
            # First step pays the prefill cost (proportional to uncached tokens).
            if not req.generated:
                to_prefill = len(req.prompt_token_ids) - req.prefix_tokens
                await asyncio.sleep(self.prefill_token_time * max(to_prefill, 1))
                req.first_token_at = time.perf_counter()
                metrics.ttft_seconds.observe(req.first_token_at - req.enqueued_at)

            # Produce one token.
            await asyncio.sleep(self.decode_token_time)
            tok = self._next_token(req)
            req.generated.append(tok)
            self.kv.append_tokens(req.table, 1)
            metrics.tokens_generated_total.labels(model=req.model).inc()
            req.queue.put_nowait(tok)

            if tok == tokenizer.eos_id or len(req.generated) >= req.max_tokens:
                finished.append(req)

        # 3. Evict finished sequences, freeing their KV blocks for newcomers.
        for req in finished:
            self.kv.free(req.table)
            self._running.remove(req)
            req.queue.put_nowait(None)  # sentinel: stream complete
            req.done.set()

        metrics.tpot_seconds.observe(
            (time.perf_counter() - step_started) / max(len(self._running) + len(finished), 1)
        )
        metrics.prefix_hit_ratio.set(self.prefix_cache.hit_ratio)

    def _next_token(self, req: Request) -> int:
        """Deterministic pseudo-generation: echo prompt tokens, then EOS.

        Good enough to exercise the cache/scheduler and produce readable text.
        """
        idx = len(req.generated)
        if idx < len(req.prompt_token_ids):
            return req.prompt_token_ids[idx]
        return tokenizer.eos_id

    def _update_kv_metrics(self) -> None:
        metrics.kv_blocks_used.set(self.kv.used_blocks)
        metrics.kv_utilization.set(self.kv.utilization)

    # ---- introspection (admin console) -----------------------------------
    def stats(self) -> dict:
        return {
            "waiting": self._waiting.qsize(),
            "running": len(self._running),
            "max_batch": self.max_batch,
            "kv_blocks_total": self.kv.num_blocks,
            "kv_blocks_used": self.kv.used_blocks,
            "kv_utilization": round(self.kv.utilization, 4),
            "prefix_hit_ratio": round(self.prefix_cache.hit_ratio, 4),
            "prefix_hits": self.prefix_cache.hits,
            "prefix_misses": self.prefix_cache.misses,
        }
