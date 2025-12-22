"""Prometheus metrics shared across the mock engine.

These are the signals that actually explain engine behavior: queue depth, running
batch size, KV-cache utilization, prefix-cache hit ratio, TTFT and TPOT.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

NAMESPACE = "mock_engine"

# Throughput / counts
requests_total = Counter(
    "requests_total", "Total completion requests", ["model"], namespace=NAMESPACE
)
tokens_generated_total = Counter(
    "tokens_generated_total", "Total output tokens generated", ["model"], namespace=NAMESPACE
)

# Scheduler state
queue_depth = Gauge("queue_depth", "Requests waiting for admission", namespace=NAMESPACE)
running_batch = Gauge("running_batch", "Sequences currently decoding", namespace=NAMESPACE)

# KV cache
kv_blocks_total = Gauge("kv_blocks_total", "Total KV blocks in pool", namespace=NAMESPACE)
kv_blocks_used = Gauge("kv_blocks_used", "KV blocks in use", namespace=NAMESPACE)
kv_utilization = Gauge("kv_utilization", "KV cache utilization (0-1)", namespace=NAMESPACE)

# Prefix cache
prefix_hit_ratio = Gauge("prefix_hit_ratio", "Prefix cache hit ratio (0-1)", namespace=NAMESPACE)

# Latency
ttft_seconds = Histogram(
    "ttft_seconds",
    "Time to first token",
    namespace=NAMESPACE,
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)
tpot_seconds = Histogram(
    "tpot_seconds",
    "Time per output token",
    namespace=NAMESPACE,
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
