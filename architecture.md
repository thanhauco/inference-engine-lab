# Architecture — Inference Engine Laboratory

This document explains how the lab is wired together and how the core inference techniques work,
using ASCII diagrams so they render anywhere (terminal, plain text, code review, GitHub).

> One contract, many engines. Everything upstream of an engine speaks the **OpenAI-compatible API**.
> Everything inside an engine is swappable: the *mock* engine teaches the concepts with no GPU;
> vLLM / SGLang / llama.cpp / TensorRT-LLM provide production performance behind the same contract.

---

## 1. System overview

```
                                   ┌──────────────────────────────────────────┐
                                   │                  Frontends                 │
                                   │   chat-ui     benchmark-ui    admin-console│
                                   └───────────────┬────────────────────────────┘
                                                   │  HTTP (OpenAI schema)
                                                   ▼
        ┌───────────────────────────────────────────────────────────────────────────┐
        │                              GATEWAY                                        │
        │                                                                             │
        │   ┌───────────────┐     ┌───────────────┐     ┌─────────────────────────┐   │
        │   │ OpenAI-compat │ ──▶ │  Model Router │ ──▶ │      Load Balancer      │   │
        │   │   /v1/...     │     │ name → pool   │     │ least-loaded / RR / hash │   │
        │   └───────────────┘     └───────────────┘     └────────────┬────────────┘   │
        └────────────────────────────────────────────────────────────┼───────────────┘
                                                                      │
            ┌───────────────────────┬──────────────────┬─────────────┼───────────────┐
            ▼                       ▼                  ▼              ▼               ▼
     ┌────────────┐         ┌────────────┐      ┌────────────┐ ┌────────────┐ ┌────────────┐
     │   MOCK     │         │    vLLM    │      │   SGLang   │ │ llama.cpp  │ │TensorRT-LLM│
     │ (no GPU)   │         │   (GPU)    │      │   (GPU)    │ │ (CPU/GPU)  │ │   (GPU)    │
     └─────┬──────┘         └─────┬──────┘      └─────┬──────┘ └─────┬──────┘ └─────┬──────┘
           │                      │                   │              │              │
           └──────────────────────┴─────────┬─────────┴──────────────┴──────────────┘
                                             ▼
                              ┌───────────────────────────┐
                              │   Model: Llama3 / Qwen /   │
                              │          Mistral           │
                              └───────────────────────────┘

           every box above emits metrics + traces ──▶  OpenTelemetry ──▶ Prometheus ──▶ Grafana
```

**Key idea:** the client never knows or cares which engine answered. Swap engines by changing a
routing rule or a compose profile — not the application code.

---

## 2. Request lifecycle (single completion)

```
 client
   │  POST /v1/chat/completions  {model, messages, stream}
   ▼
 ┌──────────────┐
 │   Gateway    │  1. validate + normalize request
 │              │  2. router: model name → engine pool
 │              │  3. balancer: pick least-loaded replica
 │              │  4. start trace span, attach OTEL headers
 └──────┬───────┘
        │  forward (OpenAI schema, streaming pass-through)
        ▼
 ┌──────────────────────────────────────────────────────────────┐
 │                          Engine                                │
 │                                                                │
 │  tokenizer ─▶ prefix-cache lookup ─▶ scheduler admission       │
 │                     │                       │                  │
 │                (hit: reuse KV)        (allocate KV blocks)      │
 │                     ▼                       ▼                  │
 │              ┌──────────────────────────────────────┐          │
 │              │   continuous-batching decode loop     │          │
 │              │   prefill ─▶ decode ─▶ decode ─▶ ...   │          │
 │              └──────────────────────────────────────┘          │
 │                     │  token stream (SSE)                       │
 └─────────────────────┼──────────────────────────────────────────┘
                       ▼
 ┌──────────────┐  stream tokens back (TTFT measured at first token)
 │   Gateway    │  close span, record TTFT / TPOT / tokens
 └──────┬───────┘
        ▼
     client
```

Latency vocabulary used throughout the benchmarks:

```
  TTFT  = Time To First Token            (prefill cost + queue wait)
  TPOT  = Time Per Output Token          (decode step cost)
  E2E   = TTFT + (output_tokens - 1) × TPOT
```

---

## 3. PagedAttention — KV cache as virtual memory

Classic serving pre-allocates one big **contiguous** KV buffer per request sized to `max_seq_len`,
wasting memory for short sequences. PagedAttention instead splits the KV cache into fixed-size
**blocks** (pages) and keeps a per-request **block table** — exactly like OS virtual memory.

```
 Logical view (per request)              Physical KV cache (shared pool of blocks)
 ───────────────────────────            ──────────────────────────────────────────

 Request A tokens:                       ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┐
   [t0 t1 t2 t3 | t4 t5 t6 t7 | t8 ..]   │ B0  │ B1  │ B2  │ B3  │ B4  │ B5  │ ... │
        page0         page1     page2    └─────┴─────┴─────┴─────┴─────┴─────┴─────┘
                                            ▲     ▲           ▲
 A block table:  [ B0 , B3 , B5 ] ─────────┘     │           │
                                                  │           │
 Request B block table: [ B1 , B4 ] ──────────────┘           │
                                                              │
 Request C block table: [ B2 ] ───────────────────────────────┘

 • Blocks are NOT contiguous and NOT pre-reserved.
 • A block fills, the allocator hands out the next free block (any location).
 • Freeing a request returns its blocks to the free list for reuse.
```

Why it matters:

```
 contiguous pre-allocation:   [■■■■□□□□□□□□□□□□]  ← reserved-but-unused = wasted HBM
 paged allocation:            [■■■][■■][■][ free pool grows the batch ]
                              more requests fit ⇒ higher batch size ⇒ higher throughput
```

Studied in [`engines/mock/app/paged_kv.py`](engines/mock/app/paged_kv.py).

---

## 4. Continuous batching — keep the GPU busy

Static batching waits for the **slowest** request in a batch to finish before starting new work.
Continuous batching evicts finished sequences and admits waiting ones **every decode step**.

```
 Static batching (bad utilization)
 ─────────────────────────────────
 step:   1   2   3   4   5   6   7   8
 R1:    [=========done]
 R2:    [=====================done]
 R3:    [===done]      idle idle idle      ← GPU idles waiting for R2
 new:                              (start only after whole batch drains)

 Continuous batching (high utilization)
 ──────────────────────────────────────
 step:   1   2   3   4   5   6   7   8
 R1:    [=====done]
 R2:    [=================done]
 R3:    [=done]
 R4:        [====done]      ← admitted the moment a slot frees
 R5:              [======done]
 R6:                  [=====...]
        ▲ batch is re-packed every step; no waiting for the slowest peer
```

Scheduler responsibilities:

```
   waiting queue ──admission──▶ running batch ──completion──▶ free KV blocks
        ▲                            │
        └────── preemption ◀─────────┘   (when KV pressure is high, evict + requeue)
```

Studied in [`engines/mock/app/scheduler.py`](engines/mock/app/scheduler.py).

---

## 5. Prefix caching — compute shared prefixes once

If 100 requests share the same long system prompt, recomputing its KV every time is pure waste.
A radix/trie keyed by token sequence lets requests **share** the KV blocks of common prefixes.

```
 Incoming prompts share a system prompt "S" then diverge:

                         (root)
                           │
                  ┌────────┴────────┐
                  │  "You are a ..." │   ← shared system prompt S  (KV computed ONCE)
                  │   refcount = 3   │
                  └────────┬─────────┘
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        "...summarize"  "...translate" "...code"
          req#1           req#2          req#3
        (only the unique suffix is prefilled)

 hit  ⇒ skip prefill of S, jump straight to the suffix  ⇒ big TTFT win
 miss ⇒ prefill, then insert into the tree for the next caller
 evict⇒ refcount hits 0 and memory is needed ⇒ drop the node's blocks
```

Studied in [`engines/mock/app/prefix_cache.py`](engines/mock/app/prefix_cache.py).

---

## 6. Speculative decoding — draft then verify

A small, cheap **draft** model proposes several tokens; the large **target** model verifies them all
in a single forward pass. Accepted tokens are free speedup; the first rejected token is corrected.

```
   draft model (fast)        proposes k tokens
   ───────────────────       ▶  d1  d2  d3  d4
                                 │   │   │   │
   target model (1 pass)     verify in parallel
   ───────────────────       ✓   ✓   ✗   –
                              │   │   │
                              accept d1, d2          reject d3 → emit target's own token, restart
                              ───────────────▶ committed: t1 t2 t3'

   acceptance rate α drives the speedup:
     high α  ⇒ most drafted tokens kept   ⇒ ~2–3× faster
     low  α  ⇒ many rejects               ⇒ approaches plain decoding
   quality is unchanged: the target model always has final say.
```

Studied in [`engines/mock/app/speculative.py`](engines/mock/app/speculative.py).

---

## 7. Observability pipeline

```
   ┌──────────┐   ┌──────────┐   ┌──────────┐         metrics + traces
   │ Gateway  │   │  Engines │   │ Services │ ───────────────┐
   └────┬─────┘   └────┬─────┘   └────┬─────┘                │
        └──────────────┴──────────────┘                      ▼
                                              ┌───────────────────────────┐
                                              │   OpenTelemetry Collector  │  (OTLP)
                                              └──────────────┬─────────────┘
                                                             │
                                   ┌─────────────────────────┴───────────┐
                                   ▼                                     ▼
                          ┌─────────────────┐                 ┌──────────────────┐
                          │   Prometheus     │  scrape /metrics│   trace backend   │
                          │  (time series)   │                 │ (Jaeger/Tempo)    │
                          └────────┬─────────┘                 └──────────────────┘
                                   ▼
                          ┌─────────────────┐
                          │     Grafana      │  throughput · TTFT/TPOT · KV util ·
                          │   (dashboards)   │  batch size · queue depth · cache hit %
                          └─────────────────┘
```

The signals that actually explain engine behavior:

```
  queue_depth        how many requests are waiting for admission
  running_batch      sequences decoding right now
  kv_blocks_used     / kv_blocks_total  ⇒ KV utilization (pressure)
  prefix_hit_ratio   prefix-cache effectiveness
  ttft_seconds       prefill + queue wait
  tpot_seconds       per-token decode cost
  tokens_per_second  aggregate throughput
```

---

## 8. GPU memory hierarchy (why all of this exists)

Every technique above is ultimately about respecting this hierarchy: keep the working set in the
fastest memory, move data as little as possible, and never waste the scarcest resource (HBM).

```
   fastest / smallest                                              slowest / largest
   ─────────────────────────────────────────────────────────────────────────────────▶
   ┌─────────┐   ┌───────────┐   ┌──────────────┐   ┌──────────────┐   ┌────────────┐
   │  SRAM   │ < │  HBM       │ < │  NVLink       │ < │  PCIe         │ < │  Host RAM  │
   │ on-chip │   │ GPU memory │   │ GPU↔GPU link  │   │ GPU↔CPU bus   │   │  / disk    │
   │ ~KB-MB  │   │ ~tens GB   │   │ high BW       │   │ lower BW      │   │  ~TB       │
   │ TB/s    │   │ ~TB/s      │   │ ~hundreds GB/s│   │ ~tens GB/s    │   │  slow      │
   └─────────┘   └───────────┘   └──────────────┘   └──────────────┘   └────────────┘
        ▲              ▲
        │              └─ KV cache lives here. PagedAttention maximizes how much fits.
        └─ attention math streams through here; FP8/quantization shrinks the bytes moved.
```

Mental model:

```
   Training   = learn the weights
   Inference  = make those weights economically useful
              = fit more concurrent work into the same HBM at acceptable latency
```

---

## 9. Advanced: the Inference Control Plane

The basic lab is a data plane (gateway + engines). The advanced version adds a **control plane** of
independent services that decide *how* work is admitted, routed, cached, and billed.

```
                         ┌──────────────────────── CONTROL PLANE ───────────────────────────┐
                         │                                                                   │
   request ─▶ rate-limiter ─▶ tenant-manager ─▶ model-router-service ─▶ scheduler-service    │
                         │           │                  │                      │             │
                         │     token-accounting    cost-optimizer        batch-optimizer     │
                         │                                                                   │
                         │   caches:  prompt-cache · semantic-cache · prefix-cache-service    │
                         │   memory:  kv-cache-service        adapters: lora-manager          │
                         │   observ:  tracing-service · benchmark-service                     │
                         └───────────────────────────────┬───────────────────────────────────┘
                                                         ▼
                                            ┌───────────────────────┐
                                            │       DATA PLANE       │
                                            │  gateway → engines     │
                                            └───────────────────────┘
```

| Service | Responsibility |
|---|---|
| `scheduler-service` | Global admission + batching policy (incl. disaggregated prefill/decode) |
| `kv-cache-service` | Cross-replica KV accounting and offload |
| `prefix-cache-service` | Shared prefix store across replicas |
| `model-router-service` | Policy routing by latency / cost / quality |
| `lora-manager` | Multi-LoRA load/unload + per-request adapter selection |
| `tenant-manager` | Multi-tenancy and quotas |
| `rate-limiter` | Token-bucket per tenant/key |
| `token-accounting` | Usage metering |
| `batch-optimizer` | Batch shaping for the scheduler |
| `prompt-cache` / `semantic-cache` | Exact + embedding-based response reuse |
| `tracing-service` | Trace aggregation |
| `benchmark-service` | Scheduled / regression benchmarking |
| `cost-optimizer` | $/token and GPU-hour optimization |

See [`plan.md`](plan.md) for the build order, and the `docs/` folder for per-concept deep dives.
