# Build Plan — Inference Engine Laboratory

This is the execution plan for building the lab end-to-end. It is intentionally **incremental**: every phase
produces something runnable, and the *no-GPU mock engine* path stays working at all times so contributors can
learn KV cache, continuous batching, and prefix caching without hardware.

> Guiding rule: **the contract never changes.** Gateway, benchmarks, UIs, and dashboards talk to an
> OpenAI-compatible API. Engines are swappable behind that contract — mock today, vLLM/SGLang/llama.cpp/TensorRT-LLM tomorrow.

---

## Current status

The no-GPU path is fully runnable and tested (`pytest -q` → all green; `docker compose up` brings up
mock engine + gateway + observability + UIs).

| Area | State |
|---|---|
| Mock engine (paged KV, scheduler, prefix cache, speculative, OpenAI API) | ✅ implemented + tested |
| Gateway (OpenAI API, model router, load balancer) | ✅ implemented + tested |
| Benchmarks (latency, throughput, prefix-cache, speculative) | ✅ implemented + tested |
| Observability (Prometheus, Grafana dashboard, OTel collector) | ✅ implemented |
| docker-compose + bootstrap scripts | ✅ implemented |
| Apps (chat-ui, benchmark-ui, admin-console) | ✅ implemented |
| Real engines (vLLM, SGLang, llama.cpp, TensorRT-LLM) | ✅ Dockerfiles + docs (need GPU to run) |
| Control-plane services (rate limiter, prompt/semantic cache, token accounting) | ✅ implemented + tested; rest roadmapped |
| Concept deep-dives (`docs/`) + datasets | ✅ implemented |
| k8s manifests + Terraform (AKS + optional GPU pool) | ✅ templates implemented |

---

## Legend

| Symbol | Meaning |
|---|---|
| `[ ]` | Not started |
| `[~]` | In progress |
| `[x]` | Done |
| 🟢 | Runs with **no GPU** |
| 🟡 | Optional GPU |
| 🔴 | Requires NVIDIA GPU |

---

## Phase 0 — Foundations 🟢

Goal: a clean repo skeleton, shared conventions, and a "hello world" that proves the contract.

- [x] Repo scaffolding: `README.md`, `LICENSE`, `Makefile`, `.gitignore`
- [x] `plan.md` (this file)
- [x] `architecture.md` with ASCII diagrams
- [ ] `docs/` deep-dive stubs (one per concept listed in the README)
- [ ] `datasets/` shared prompt sets (system prompts, multi-turn, long-context) for fair comparison
- [ ] Top-level `docker-compose.yml` with the **mock** profile only
- [ ] `scripts/bootstrap.sh` + `scripts/bootstrap.ps1`

**Exit criteria:** `make up` starts mock engine + gateway; `curl /v1/chat/completions` returns a completion.

---

## Phase 1 — The Mock Engine (the teaching core) 🟢

Goal: implement the four headline techniques in **readable Python**, no CUDA, no real weights.
This is where people actually *learn* how engines work.

- [ ] `engines/mock/app/main.py` — FastAPI server, OpenAI-compatible `/v1/chat/completions` (+ streaming)
- [ ] `engines/mock/app/paged_kv.py` — block-based KV cache allocator (PagedAttention model)
- [ ] `engines/mock/app/scheduler.py` — continuous-batching scheduler (admission, preemption, eviction)
- [ ] `engines/mock/app/prefix_cache.py` — radix/trie prefix cache with reference counting
- [ ] `engines/mock/app/speculative.py` — draft-then-verify token loop
- [ ] `engines/mock/app/tokenizer.py` — trivial deterministic tokenizer (reproducible benchmarks)
- [ ] `engines/mock/app/metrics.py` — Prometheus metrics (queue depth, batch size, cache hit rate, TTFT, TPOT)
- [ ] Unit tests for allocator, scheduler eviction, prefix reuse

**Exit criteria:** mock engine reports realistic metrics; prefix-cache benchmark shows measurable reuse speedup.

---

## Phase 2 — Gateway: OpenAI API + Router + Load Balancer 🟢

Goal: a single front door that hides which engine serves a request.

- [ ] `gateways/openai-compatible/app/main.py` — `/v1/models`, `/v1/chat/completions`, `/v1/completions`
- [ ] `gateways/openai-compatible/app/router.py` — model routing (model name → engine pool, policy hooks)
- [ ] `gateways/openai-compatible/app/balancer.py` — least-loaded / round-robin across replicas
- [ ] Streaming pass-through (SSE) and request/response normalization
- [ ] Per-request trace + metrics propagation (OpenTelemetry headers)

**Exit criteria:** gateway can route the same model name to mock today and vLLM later with zero client changes.

---

## Phase 3 — Observability 🟢

Goal: see what the engine is doing.

- [ ] `observability/prometheus/prometheus.yml` — scrape gateway + every engine
- [ ] `observability/grafana/` — dashboards: throughput, TTFT/TPOT, KV-cache utilization, batch size, queue depth
- [ ] `observability/open-telemetry/collector.yaml` — OTLP collector wiring
- [ ] Wire compose so dashboards light up out of the box

**Exit criteria:** Grafana shows live KV-cache utilization and batch size while a benchmark runs.

---

## Phase 4 — Benchmarks 🟢

Goal: fair, repeatable, engine-agnostic measurement.

- [ ] `benchmarks/latency/` — TTFT + per-token latency distributions (p50/p95/p99)
- [ ] `benchmarks/throughput/` — tokens/sec vs concurrency sweeps
- [ ] `benchmarks/kv-cache/` — utilization and eviction behavior under pressure
- [ ] `benchmarks/prefix-cache/` — shared system-prompt reuse speedup
- [ ] `benchmarks/speculative/` — acceptance rate + speedup vs draft size
- [ ] Shared runner that emits CSV/JSON to `results/` and Prometheus

**Exit criteria:** `make bench-all` runs against any engine via the gateway and writes comparable results.

---

## Phase 5 — Frontends 🟢

Goal: human-friendly surfaces.

- [ ] `apps/chat-ui/` — streaming chat against the gateway
- [ ] `apps/benchmark-ui/` — launch runs, compare engines side by side
- [ ] `apps/admin-console/` — engine health, routing table, cache stats, live metrics

**Exit criteria:** pick an engine in the UI, chat, and watch metrics move.

---

## Phase 6 — Real Engines (GPU) 🔴/🟡

Goal: drop in production engines behind the same contract. Each is a compose profile + serve script.

- [ ] `engines/vllm/` 🔴 — PagedAttention, continuous batching, prefix caching, FP8
- [ ] `engines/sglang/` 🔴 — RadixAttention, structured generation
- [ ] `engines/llamacpp/` 🟡 — CPU/GPU GGUF serving for edge
- [ ] `engines/tensorrt-llm/` 🔴 — engine build step + Triton serving
- [ ] `docs/engines.md` — hardware requirements and per-engine flags

**Exit criteria:** `docker compose --profile vllm up` serves the same model name the mock used; benchmarks run unchanged.

---

## Phase 7 — Advanced Control Plane (what FAANG/AI startups build) 🟢/🔴

Goal: evolve from "a server" into an **inference control plane**. Each is an independent service.

- [ ] `services/scheduler-service` — global admission + batching policy
- [ ] `services/kv-cache-service` — cross-replica KV cache accounting
- [ ] `services/prefix-cache-service` — shared prefix store
- [ ] `services/model-router-service` — policy-driven routing (latency/cost/quality)
- [ ] `services/lora-manager` — multi-LoRA load/unload + per-request adapter selection
- [ ] `services/tenant-manager` — multi-tenancy + quotas
- [ ] `services/rate-limiter` — token-bucket per tenant/key
- [ ] `services/token-accounting` — usage metering
- [ ] `services/batch-optimizer` — batch shaping
- [ ] `services/prompt-cache` + `services/semantic-cache` — exact + embedding-based response caching
- [ ] `services/tracing-service` — trace aggregation
- [ ] `services/benchmark-service` — scheduled/regression benchmarks
- [ ] `services/cost-optimizer` — $/token and GPU-hour optimization

**Exit criteria:** routing, multi-LoRA, semantic cache, and cost reporting demonstrable end-to-end on the mock path.

---

## Phase 8 — Deployment 🟡

Goal: run it somewhere real.

- [ ] `k8s/` — manifests/Helm for gateway, engines, observability, services
- [ ] `terraform/` — GPU node pools + managed observability
- [ ] `docs/deployment.md` — local → single GPU → multi-GPU → cluster

**Exit criteria:** one-command bring-up on a GPU node pool with dashboards attached.

---

## Concept → Code map (study guide)

| # | Concept | Primary code | Deep dive |
|---|---|---|---|
| 1 | KV cache architecture | `engines/mock/app/paged_kv.py` | `docs/kv-cache.md` |
| 2 | Continuous batching | `engines/mock/app/scheduler.py` | `docs/continuous-batching.md` |
| 3 | PagedAttention internals | `engines/mock/app/paged_kv.py` | `docs/paged-attention.md` |
| 4 | Speculative decoding | `engines/mock/app/speculative.py` | `docs/speculative-decoding.md` |
| 5 | Prefix cache sharing | `engines/mock/app/prefix_cache.py` | `docs/prefix-caching.md` |
| 6 | FP8 quantization | `engines/vllm/` | `docs/quantization.md` |
| 7 | Disaggregated prefill/decode | `services/scheduler-service` | `docs/disaggregation.md` |
| 8 | Multi-LoRA serving | `services/lora-manager` | `docs/multi-lora.md` |
| 9 | Model routing | `gateways/openai-compatible/app/router.py` | `docs/model-routing.md` |
| 10 | GPU memory hierarchy | `docs/gpu-memory.md` | `docs/gpu-memory.md` |

---

## Definition of done (per component)

1. Runs locally on the **mock path** (no GPU) where applicable.
2. Exposes Prometheus metrics and OpenTelemetry traces.
3. Has at least one test (unit or smoke).
4. Documented in `docs/` with a short "why it matters" section.
5. Wired into `docker-compose.yml` and the `Makefile`.
