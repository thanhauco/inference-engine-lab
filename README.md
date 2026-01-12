# Inference Engine Laboratory

A full-stack, hands-on laboratory for understanding **how production LLM inference engines work internally** and for
comparing **vLLM, SGLang, llama.cpp, and TensorRT-LLM** using the *same* model, prompts, benchmarks, and observability stack.

> Training = learn the weights. **Inference engineering = make those weights economically useful.**

The repo is designed so you can run **everything locally with no GPU** (via an educational *mock engine* that implements
PagedAttention, continuous batching, and prefix caching in readable Python), and then swap in the *real* engines when GPUs
are available — without changing the gateway, benchmarks, UIs, or dashboards.

---

## Why this repo exists

Every inference engine solves the same problem differently:

> Given limited GPU memory, serve as many concurrent requests as possible at acceptable latency.

The core techniques that make that possible:

| Technique | What it does | Where to study it in this repo |
|---|---|---|
| **PagedAttention** | KV cache managed like OS virtual memory (no contiguous pre-allocation) | [`engines/mock/app/paged_kv.py`](engines/mock/app/paged_kv.py) |
| **Continuous batching** | Slot new requests in as others finish decoding | [`engines/mock/app/scheduler.py`](engines/mock/app/scheduler.py) |
| **Prefix caching** | Reuse KV cache for shared prompt prefixes | [`engines/mock/app/prefix_cache.py`](engines/mock/app/prefix_cache.py) |
| **Speculative decoding** | Small draft model proposes tokens, big model verifies | [`engines/mock/app/speculative.py`](engines/mock/app/speculative.py) |
| **Model routing** | Pick the right engine/replica per request | [`gateways/openai-compatible/app/router.py`](gateways/openai-compatible/app/router.py) |
| **Load balancing** | Spread load across replicas (least-loaded / round-robin) | [`gateways/openai-compatible/app/balancer.py`](gateways/openai-compatible/app/balancer.py) |

---

## Architecture

```text
                                    ┌──────────┐
                                    │   User   │
                                    └────┬─────┘
                                         │  HTTP (OpenAI schema)
                                         ▼
        ┌────────────────────────────────────────────────────────────┐
        │                          GATEWAY                            │
        │  OpenAI-compatible API  ──▶  Model Router  ──▶  Load Balancer│
        └───────────────────────────────────┬────────────────────────┘
                                             │
        ┌──────────────┬───────────────┬─────┼───────────┬───────────────┐
        ▼              ▼               ▼     ▼           ▼               ▼
   ┌─────────┐    ┌─────────┐    ┌─────────┐ │     ┌──────────┐   ┌────────────┐
   │  MOCK   │    │  vLLM   │    │ SGLang  │ │     │llama.cpp │   │TensorRT-LLM│
   │(no GPU) │    │ (GPU)   │    │ (GPU)   │ │     │(CPU/GPU) │   │   (GPU)    │
   └────┬────┘    └────┬────┘    └────┬────┘ │     └────┬─────┘   └─────┬──────┘
        └──────────────┴──────────────┴──────┴──────────┴───────────────┘
                                         │
                                         ▼
                        ┌──────────────────────────────┐
                        │  Model: Llama3 / Qwen / Mistral│
                        └──────────────────────────────┘

   every box above emits metrics + traces
        │
        ▼
   OpenTelemetry ──▶ Prometheus ──▶ Grafana
```

> A richer, annotated set of ASCII diagrams (request lifecycle, PagedAttention,
> continuous batching, prefix caching, speculative decoding, GPU memory hierarchy,
> control plane) lives in [`architecture.md`](architecture.md).

---

## Repository layout

```text
inference-engine-lab/
├── apps/                 # Frontends: chat-ui, benchmark-ui, admin-console
├── gateways/             # OpenAI-compatible API, model router, load balancer
├── engines/             # mock (runnable), vllm, sglang, llamacpp, tensorrt-llm
├── benchmarks/          # latency, throughput, kv-cache, speculative, prefix-cache
├── observability/        # prometheus, grafana, open-telemetry
├── services/            # advanced control-plane services (scheduler, lora, etc.)
├── k8s/                 # Kubernetes manifests
├── terraform/           # Cloud infra (GPU node pools)
├── scripts/             # bootstrap / run helpers (bash + powershell)
├── datasets/            # shared prompts for fair comparison
└── docs/                # deep-dive notes on each concept
```

---

## Quick start (no GPU required)

```bash
# 1. Bring up the mock engine, gateway, and observability stack
docker compose up --build

# 2. Open the apps
#    Chat UI         -> http://localhost:8080
#    Benchmark UI    -> http://localhost:8081
#    Admin console   -> http://localhost:8082
#    Gateway (API)   -> http://localhost:8000/docs
#    Prometheus      -> http://localhost:9090
#    Grafana         -> http://localhost:3000  (admin / admin)
```

Test the OpenAI-compatible endpoint:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mock-llama3",
    "messages": [{"role": "user", "content": "Explain PagedAttention in one sentence."}]
  }'
```

Run the benchmarks against any engine:

```bash
python -m benchmarks.latency      --base-url http://localhost:8000 --model mock-llama3
python -m benchmarks.throughput   --base-url http://localhost:8000 --model mock-llama3 --concurrency 64
python -m benchmarks.prefix_cache --base-url http://localhost:8000 --model mock-llama3
```

---

## Running the real engines

Each engine ships a self-contained compose profile and serve script. They all expose the **same OpenAI-compatible API**,
so the gateway, benchmarks, and UIs work unchanged.

```bash
docker compose --profile vllm        up   # NVIDIA GPU
docker compose --profile sglang      up   # NVIDIA GPU
docker compose --profile llamacpp    up   # CPU or GPU
docker compose --profile tensorrtllm up   # NVIDIA GPU + TRT engine build
```

See [`docs/engines.md`](docs/engines.md) for hardware requirements and per-engine flags.

---

## What to study (Senior / Staff AI Infra)

1. KV cache architecture — [`docs/kv-cache.md`](docs/kv-cache.md)
2. Continuous batching schedulers — [`docs/continuous-batching.md`](docs/continuous-batching.md)
3. PagedAttention internals — [`docs/paged-attention.md`](docs/paged-attention.md)
4. Speculative decoding — [`docs/speculative-decoding.md`](docs/speculative-decoding.md)
5. Prefix cache sharing — [`docs/prefix-caching.md`](docs/prefix-caching.md)
6. FP8 quantization — [`docs/quantization.md`](docs/quantization.md)
7. Disaggregated prefill/decode — [`docs/disaggregation.md`](docs/disaggregation.md)
8. Multi-LoRA serving — [`docs/multi-lora.md`](docs/multi-lora.md)
9. Model routing — [`docs/model-routing.md`](docs/model-routing.md)
10. GPU memory hierarchy (HBM/SRAM/PCIe/NVLink) — [`docs/gpu-memory.md`](docs/gpu-memory.md)

---

## License

MIT — see [`LICENSE`](LICENSE).
