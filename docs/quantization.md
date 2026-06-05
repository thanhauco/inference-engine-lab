# FP8 Quantization

## Why it matters

Quantization shrinks the bytes moved between HBM and compute, which is the dominant
cost in decoding. Lower precision means more weights and KV fit in cache, larger
batches, and higher throughput — ideally with negligible quality loss.

## The precision ladder

```
 FP16/BF16  16-bit  baseline quality, baseline memory
 FP8        8-bit   ~2x smaller; great on Hopper/Ada tensor cores
 INT8       8-bit   integer; needs calibration/scales
 INT4 (AWQ/GPTQ) 4-bit  ~4x smaller weights; small quality hit
```

## What gets quantized

- **Weights** — the biggest, easiest win (INT4/FP8 weight-only).
- **Activations** — FP8 activations need per-tensor/channel scales.
- **KV cache** — FP8 KV doubles effective cache capacity (more concurrency).

## Trade-offs

```
 throughput / capacity  ▲
                        │  INT4  ● (max compression, watch quality)
                        │  FP8   ● (sweet spot on modern NVIDIA)
                        │  BF16  ● (reference quality)
                        └──────────────▶ quality risk
```

## In this repo

This is a hardware feature; study it on the real engines:

- vLLM: `--quantization fp8` (and FP8 KV cache) — [`engines/vllm/README.md`](../engines/vllm/README.md)
- TensorRT-LLM: FP8 / INT4 AWQ at engine build — [`engines/tensorrt-llm/README.md`](../engines/tensorrt-llm/README.md)
- llama.cpp: GGUF Q4/Q5/Q8 for CPU/edge — [`engines/llamacpp/README.md`](../engines/llamacpp/README.md)

## See also

- [KV cache architecture](kv-cache.md) · [GPU memory hierarchy](gpu-memory.md)
