# GPU Memory Hierarchy

## Why it matters

Every inference technique exists to respect this hierarchy: keep the working set in
the fastest memory, move data as little as possible, and never waste the scarcest
resource (HBM). Understanding the levels explains *why* PagedAttention, quantization,
and disaggregation work.

## The levels

```
 fastest / smallest                                          slowest / largest
 ───────────────────────────────────────────────────────────────────────────▶
 ┌────────┐  ┌───────────┐  ┌──────────────┐  ┌─────────────┐  ┌───────────┐
 │  SRAM  │< │  HBM       │< │  NVLink       │< │  PCIe        │< │ Host RAM  │
 │ on-chip│  │ GPU memory │  │ GPU↔GPU link  │  │ GPU↔CPU bus  │  │  / disk   │
 │ KB–MB  │  │ tens of GB │  │ high BW       │  │ lower BW     │  │  ~TB      │
 │ ~TB/s  │  │ ~TB/s      │  │ ~100s GB/s    │  │ ~tens GB/s   │  │ slow      │
 └────────┘  └───────────┘  └──────────────┘  └─────────────┘  └───────────┘
```

## How techniques map to the hierarchy

| Level | Constraint | Technique that helps |
|---|---|---|
| SRAM | tiny, fast | FlashAttention (tile attention to stay on-chip) |
| HBM | scarce, holds weights + KV | PagedAttention, quantization, GQA/MQA |
| NVLink | GPU↔GPU | tensor/pipeline parallel, disaggregated KV transfer |
| PCIe | GPU↔CPU | adapter/weight offload, KV offload to host |
| Host RAM/disk | huge, slow | spill cold KV / adapters |

## Mental model

```
 Training  = learn the weights
 Inference = make those weights economically useful
           = fit more concurrent work into the same HBM at acceptable latency
```

## See also

- [KV cache architecture](kv-cache.md) · [Quantization](quantization.md) · [Disaggregation](disaggregation.md)
