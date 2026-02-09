"""Prefix-cache benchmark: measure the speedup from a shared system prompt.

Compares two workloads with identical output sizes:
  1. UNIQUE   — every request has a different long prefix (cache cannot help)
  2. SHARED   — every request shares one long system prompt (cache should hit)

A healthy prefix-caching engine serves the SHARED workload with noticeably lower
TTFT, because the shared prefix is prefilled once and reused.

    python -m benchmarks.prefix_cache --base-url http://localhost:8000 --model mock-llama3
"""

from __future__ import annotations

import httpx

from .common import RunResult, base_arg_parser, chat_payload, time_to_first_token, write_result

SHARED_SYSTEM_PROMPT = (
    "You are a meticulous senior AI infrastructure engineer. "
    "You explain inference internals precisely, citing KV cache, continuous batching, "
    "PagedAttention, prefix caching, and speculative decoding where relevant. "
) * 8


def _avg_ttft(client, base_url, model, max_tokens, prompts) -> float:
    ttfts = []
    for prompt in prompts:
        ttft, _ = time_to_first_token(client, base_url, chat_payload(model, prompt, max_tokens))
        ttfts.append(ttft)
    return sum(ttfts) / len(ttfts) if ttfts else 0.0


def main() -> None:
    parser = base_arg_parser("prefix_cache")
    parser.add_argument("--requests", type=int, default=20)
    args = parser.parse_args()

    # Both workloads use equal-length prompts. They differ ONLY in whether the long
    # prefix is shared: UNIQUE prompts diverge at the very first token (the index is
    # prepended), so the cache cannot help; SHARED prompts are identical prefixes.
    unique_prompts = [
        f"{i:04d} {SHARED_SYSTEM_PROMPT}\nUser question #{i}: explain one technique."
        for i in range(args.requests)
    ]
    shared_prompts = [
        f"{SHARED_SYSTEM_PROMPT}\nUser question #{i}: explain one technique."
        for i in range(args.requests)
    ]

    with httpx.Client(timeout=120.0) as client:
        # warm the shared prefix once so steady-state hits are measured
        time_to_first_token(
            client, args.base_url, chat_payload(args.model, shared_prompts[0], args.max_tokens)
        )
        unique_ttft = _avg_ttft(client, args.base_url, args.model, args.max_tokens, unique_prompts)
        shared_ttft = _avg_ttft(client, args.base_url, args.model, args.max_tokens, shared_prompts)

    speedup = (unique_ttft / shared_ttft) if shared_ttft else 1.0
    result = RunResult(
        name="prefix_cache",
        model=args.model,
        base_url=args.base_url,
        metrics={
            "requests": args.requests,
            "unique_prefix_ttft_s": unique_ttft,
            "shared_prefix_ttft_s": shared_ttft,
            "ttft_speedup_x": speedup,
        },
    )
    write_result(result, args.out)


if __name__ == "__main__":
    main()
