# Control-plane services

The basic lab is a **data plane** (gateway → engines). These services are the
**control plane** that decides how work is admitted, routed, cached, and billed —
the difference between serving 50 and 5,000 concurrent users on the same hardware.

To keep the lab runnable and focused on *learning the algorithms*, the headline
services are implemented here as small, tested Python modules you can import and
study (and wrap in a FastAPI server when you need a real service). The remaining
services are described as a roadmap; see [`../plan.md`](../plan.md) Phase 7.

## Implemented (tested modules)

| Service | Module | Concept |
|---|---|---|
| `rate-limiter` | [`rate_limiter/limiter.py`](rate_limiter/limiter.py) | Token-bucket rate limiting per tenant/key |
| `prompt-cache` | [`prompt_cache/cache.py`](prompt_cache/cache.py) | Exact-match response cache (LRU + TTL) |
| `semantic-cache` | [`prompt_cache/cache.py`](prompt_cache/cache.py) | Embedding-similarity response cache |
| `token-accounting` | [`token_accounting/accounting.py`](token_accounting/accounting.py) | Per-tenant usage + cost metering |

Run their tests:

```bash
pytest services -q
```

## Roadmap (described, not yet implemented)

| Service | Responsibility |
|---|---|
| `scheduler-service` | Global admission + batching policy, incl. disaggregated prefill/decode |
| `kv-cache-service` | Cross-replica KV accounting and offload |
| `prefix-cache-service` | Shared prefix store across replicas |
| `model-router-service` | Policy routing by latency / cost / quality |
| `lora-manager` | Multi-LoRA load/unload + per-request adapter selection |
| `tenant-manager` | Multi-tenancy and quotas |
| `batch-optimizer` | Batch shaping for the scheduler |
| `tracing-service` | Trace aggregation |
| `benchmark-service` | Scheduled / regression benchmarking |
| `cost-optimizer` | $/token and GPU-hour optimization |

The gateway already contains a working in-process **model router** and **load
balancer** ([`gateways/openai-compatible/app/router.py`](../gateways/openai-compatible/app/router.py));
`model-router-service` would externalize that with richer policies.
