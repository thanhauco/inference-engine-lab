# Disaggregated Prefill/Decode Serving

## Why it matters

Prefill and decode have opposite resource profiles:

- **Prefill** processes the whole prompt at once — **compute-bound**, bursty.
- **Decode** emits one token at a time — **memory-bandwidth-bound**, steady.

Running both on the same GPU means a long prefill stalls everyone's decode (head-of-
line blocking), and the two phases fight over the same resources. Disaggregation runs
them on **separate pools** and ships the KV cache between them.

## Topology

```
            ┌──────────────┐   KV cache transfer    ┌──────────────┐
 prompt ──▶ │ PREFILL pool │ ─────────────────────▶ │ DECODE pool  │ ──▶ tokens
            │ compute-bound│   (NVLink / RDMA)      │ bandwidth-bnd│
            └──────────────┘                        └──────────────┘
```

## Trade-offs

- ✅ Smoother TTFT (prefill spikes don't block decode), independent scaling per phase.
- ❌ KV transfer cost; needs fast interconnect (NVLink/InfiniBand) and orchestration.

## In this repo

This is an architectural pattern coordinated by the control plane:

- Roadmap: `services/scheduler-service` in [`../plan.md`](../plan.md) (Phase 7)
- The mock scheduler keeps prefill and decode in one loop; the first decode step pays
  the prefill cost — see [`engines/mock/app/scheduler.py`](../engines/mock/app/scheduler.py).

## See also

- [Continuous batching](continuous-batching.md) · [GPU memory hierarchy](gpu-memory.md)
