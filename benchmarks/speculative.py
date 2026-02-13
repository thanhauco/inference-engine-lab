"""Speculative-decoding benchmark.

Drives the mock engine's speculative simulator endpoint across a sweep of
acceptance rates and draft lengths, reporting acceptance rate and speedup. Against
real engines that expose speculative metrics, point this at their admin endpoint or
adapt the parser; the mock path is fully self-contained.

    python -m benchmarks.speculative --base-url http://localhost:8000 --model mock-llama3
"""

from __future__ import annotations

import httpx

from .common import RunResult, base_arg_parser, write_result

# The simulator lives on the engine, not the gateway. Allow overriding the URL.


def main() -> None:
    parser = base_arg_parser("speculative")
    parser.add_argument(
        "--engine-url",
        default=None,
        help="Engine admin URL (defaults to base-url). Mock exposes /admin/speculative.",
    )
    parser.add_argument("--num-tokens", type=int, default=256)
    args = parser.parse_args()
    engine_url = (args.engine_url or args.base_url).rstrip("/")

    rows = []
    with httpx.Client(timeout=60.0) as client:
        for draft_len in (2, 4, 8):
            for acceptance in (0.3, 0.6, 0.9):
                resp = client.post(
                    f"{engine_url}/admin/speculative",
                    params={
                        "num_tokens": args.num_tokens,
                        "draft_len": draft_len,
                        "acceptance": acceptance,
                    },
                )
                resp.raise_for_status()
                rows.append(resp.json())

    best = max(rows, key=lambda r: r["speedup"])
    result = RunResult(
        name="speculative",
        model=args.model,
        base_url=engine_url,
        metrics={
            "num_tokens": args.num_tokens,
            "best_speedup_x": best["speedup"],
            "best_draft_len": best["draft_len"],
            "best_acceptance": best["acceptance_target"],
        },
        samples=rows,
    )
    write_result(result, args.out)


if __name__ == "__main__":
    main()
