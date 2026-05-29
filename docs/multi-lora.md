# Multi-LoRA Serving

## Why it matters

LoRA adapters are small, low-rank weight deltas that specialize a base model. Serving
many adapters by loading a full fine-tuned model each would be wasteful. Multi-LoRA
serving keeps **one base model** in HBM and applies the right adapter per request,
so hundreds of fine-tunes share the same GPU.

## How it works

```
                         ┌──────────────────────────┐
 request (adapter=A) ──▶ │  base model weights (HBM) │
 request (adapter=B) ──▶ │  + per-request LoRA delta  │ ──▶ batched together
 request (no adapter)──▶ │  (A / B / none)            │
                         └──────────────────────────┘
```

Requests with different adapters can be batched together; the engine applies each
sequence's adapter in the attention/MLP projections. Adapters are loaded/unloaded
on demand and cached.

## Concerns

- **Adapter cache**: keep hot adapters resident; evict cold ones.
- **Batching**: group or interleave adapters without serializing the batch.
- **Routing**: map request → adapter id (a control-plane concern).

## In this repo

- Roadmap: `services/lora-manager` in [`../plan.md`](../plan.md) (Phase 7) — load/unload +
  per-request adapter selection.
- Real engines: vLLM and SGLang support multi-LoRA serving flags.

## See also

- [Model routing](model-routing.md)
