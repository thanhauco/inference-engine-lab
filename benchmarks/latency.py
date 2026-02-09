"""Latency benchmark: TTFT and end-to-end latency distributions (p50/p95/p99).

Sends requests sequentially and streams each one to measure time-to-first-token
separately from total generation time.

    python -m benchmarks.latency --base-url http://localhost:8000 --model mock-llama3
"""

from __future__ import annotations

import httpx

from .common import (
    RunResult,
    base_arg_parser,
    chat_payload,
    summarize_latencies,
    time_to_first_token,
    write_result,
)

PROMPT = "Explain PagedAttention in a few sentences for a senior engineer."


def main() -> None:
    parser = base_arg_parser("latency")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    ttfts: list[float] = []
    totals: list[float] = []

    with httpx.Client(timeout=120.0) as client:
        payload = chat_payload(args.model, PROMPT, args.max_tokens)
        for _ in range(args.warmup):
            time_to_first_token(client, args.base_url, payload)
        for _ in range(args.requests):
            ttft, total = time_to_first_token(client, args.base_url, payload)
            ttfts.append(ttft)
            totals.append(total)

    ttft_stats = summarize_latencies(ttfts)
    total_stats = summarize_latencies(totals)
    result = RunResult(
        name="latency",
        model=args.model,
        base_url=args.base_url,
        metrics={
            "requests": args.requests,
            "ttft_p50_s": ttft_stats["p50_s"],
            "ttft_p95_s": ttft_stats["p95_s"],
            "ttft_p99_s": ttft_stats["p99_s"],
            "e2e_p50_s": total_stats["p50_s"],
            "e2e_p95_s": total_stats["p95_s"],
            "e2e_p99_s": total_stats["p99_s"],
            "e2e_mean_s": total_stats["mean_s"],
        },
        samples=[{"ttft_s": t, "e2e_s": e} for t, e in zip(ttfts, totals)],
    )
    write_result(result, args.out)


if __name__ == "__main__":
    main()
