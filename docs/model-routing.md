# Model Routing

## Why it matters

A production fleet runs many models, engines, and replicas. The router is the front
door that maps each request to the right backend — by model name, and increasingly by
**policy**: latency target, cost ceiling, quality tier, or tenant. Good routing is
the difference between a balanced fleet and hot replicas with idle neighbors.

## Resolution pipeline

```
 request.model ──▶ [1] exact registry match ──▶ pool
                   [2] alias map (gpt-4 -> llama3) ──▶ pool
                   [3] default model ──▶ pool
                          │
                          ▼
                 load balancer picks a replica
                 (least-loaded / round-robin / hash)
```

## Policies (beyond name matching)

- **Latency-aware** — send to the replica/engine with the lowest queue.
- **Cost-aware** — prefer cheaper engines until SLA is at risk.
- **Quality tiers** — route hard prompts to a bigger model.
- **Sticky/session** — hash by conversation id to maximize prefix-cache hits.

## In this repo

Working implementation in the gateway:

- Router: [`gateways/openai-compatible/app/router.py`](../gateways/openai-compatible/app/router.py)
- Balancer: [`gateways/openai-compatible/app/balancer.py`](../gateways/openai-compatible/app/balancer.py)
- Registry (`ENGINES` env): [`gateways/openai-compatible/app/registry.py`](../gateways/openai-compatible/app/registry.py)
- Inspect live: `GET /admin/pools`

The roadmap `services/model-router-service` externalizes this with richer policies.

## See also

- [Multi-LoRA serving](multi-lora.md) · [Continuous batching](continuous-batching.md)
