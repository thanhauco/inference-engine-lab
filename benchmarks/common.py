"""Shared helpers for benchmarks: HTTP calls, timing, stats, result output."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass, field

import httpx


@dataclass
class RunResult:
    name: str
    model: str
    base_url: str
    metrics: dict = field(default_factory=dict)
    samples: list = field(default_factory=list)

    def pretty(self) -> str:
        lines = [f"\n=== {self.name} === ({self.model} @ {self.base_url})"]
        for k, v in self.metrics.items():
            if isinstance(v, float):
                lines.append(f"  {k:24s} {v:,.4f}")
            else:
                lines.append(f"  {k:24s} {v}")
        return "\n".join(lines)


def base_arg_parser(name: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"{name} benchmark")
    p.add_argument("--base-url", default=os.getenv("GATEWAY_URL", "http://localhost:8000"))
    p.add_argument("--model", default=os.getenv("MODEL", "mock-llama3"))
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--out", default=None, help="Optional path to write JSON results")
    return p


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize_latencies(latencies: list[float]) -> dict:
    return {
        "count": len(latencies),
        "mean_s": statistics.fmean(latencies) if latencies else 0.0,
        "p50_s": percentile(latencies, 50),
        "p95_s": percentile(latencies, 95),
        "p99_s": percentile(latencies, 99),
        "min_s": min(latencies) if latencies else 0.0,
        "max_s": max(latencies) if latencies else 0.0,
    }


def chat_payload(model: str, prompt: str, max_tokens: int, stream: bool = False) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": stream,
    }


def post_chat(client: httpx.Client, base_url: str, payload: dict) -> tuple[float, dict]:
    """Return (latency_seconds, response_json) for a non-streaming chat call."""
    start = time.perf_counter()
    resp = client.post(f"{base_url}/v1/chat/completions", json=payload)
    elapsed = time.perf_counter() - start
    resp.raise_for_status()
    return elapsed, resp.json()


def time_to_first_token(client: httpx.Client, base_url: str, payload: dict) -> tuple[float, float]:
    """Stream a chat call; return (ttft_seconds, total_seconds)."""
    payload = {**payload, "stream": True}
    start = time.perf_counter()
    ttft = None
    with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            if ttft is None:
                try:
                    chunk = json.loads(data)
                    delta = chunk["choices"][0].get("delta", {})
                    if delta.get("content"):
                        ttft = time.perf_counter() - start
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
    total = time.perf_counter() - start
    return (ttft if ttft is not None else total), total


def write_result(result: RunResult, out: str | None) -> None:
    print(result.pretty())
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, indent=2)
        print(f"\nWrote {out}")
