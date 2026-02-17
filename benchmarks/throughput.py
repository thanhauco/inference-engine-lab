"""Throughput benchmark: tokens/sec under concurrency.

Fires N requests across a thread pool and measures aggregate completion tokens per
second plus end-to-end latency percentiles at that concurrency level.

    python -m benchmarks.throughput --base-url http://localhost:8000 \
        --model mock-llama3 --concurrency 64 --requests 256
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from .common import (
    RunResult,
    base_arg_parser,
    chat_payload,
    post_chat,
    summarize_latencies,
    write_result,
)

PROMPT = "Summarize the key techniques inference engines use to maximize throughput."


def _one(base_url: str, payload: dict) -> tuple[float, int]:
    with httpx.Client(timeout=120.0) as client:
        elapsed, body = post_chat(client, base_url, payload)
    completion_tokens = body.get("usage", {}).get("completion_tokens", 0)
    return elapsed, completion_tokens


def main() -> None:
    parser = base_arg_parser("throughput")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--requests", type=int, default=128)
    args = parser.parse_args()

    payload = chat_payload(args.model, PROMPT, args.max_tokens)
    latencies: list[float] = []
    total_tokens = 0

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(_one, args.base_url, payload) for _ in range(args.requests)]
        for fut in as_completed(futures):
            elapsed, tokens = fut.result()
            latencies.append(elapsed)
            total_tokens += tokens
    wall = time.perf_counter() - wall_start

    stats = summarize_latencies(latencies)
    result = RunResult(
        name="throughput",
        model=args.model,
        base_url=args.base_url,
        metrics={
            "concurrency": args.concurrency,
            "requests": args.requests,
            "wall_seconds": wall,
            "requests_per_sec": args.requests / wall if wall else 0.0,
            "tokens_per_sec": total_tokens / wall if wall else 0.0,
            "completion_tokens": total_tokens,
            "e2e_p50_s": stats["p50_s"],
            "e2e_p95_s": stats["p95_s"],
            "e2e_p99_s": stats["p99_s"],
        },
    )
    write_result(result, args.out)


if __name__ == "__main__":
    main()
