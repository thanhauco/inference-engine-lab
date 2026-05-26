# KV Cache Architecture

## Why it matters

The KV cache is *the* memory bottleneck in LLM serving. During decoding, every
previously-seen token contributes a Key and Value vector per layer that must be kept
in fast GPU memory (HBM) so the next token's attention can read them. Cache size
grows linearly with sequence length and batch size, so **how you manage it decides
how many requests fit on a GPU.**

## The shape of the problem

```
 KV bytes ≈ 2 (K+V) × layers × heads × head_dim × dtype_bytes × seq_len × batch
```

For a single 8B model at long context, the KV cache can dwarf the weights. Two levers:

1. **Make each token cheaper** — quantize KV (FP8/INT8), use fewer KV heads (GQA/MQA).
2. **Waste fewer tokens' worth of memory** — this is what PagedAttention does.

## Naive vs paged

```
 naive (contiguous, pre-allocated to max_seq_len):
   [■■■■□□□□□□□□□□□□]  reserved-but-unused slots are wasted HBM

 paged (fixed blocks, allocated on demand):
   [■■■][■■][■] + free pool   only what's used is held; the rest grows the batch
```

## In this repo

- Allocator: [`engines/mock/app/paged_kv.py`](../engines/mock/app/paged_kv.py)
- Live utilization metric: `mock_engine_kv_utilization` (Grafana panel "KV cache utilization")

## See also

- [PagedAttention internals](paged-attention.md)
- [GPU memory hierarchy](gpu-memory.md)
- [Quantization](quantization.md)
