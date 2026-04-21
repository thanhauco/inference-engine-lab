# TensorRT-LLM

**Best raw performance on NVIDIA hardware.** Compiles the model into an optimized
TensorRT engine and serves it with `trtllm-serve` (OpenAI-compatible).

## Run

```bash
export MODEL_ID=meta-llama/Meta-Llama-3-8B-Instruct
docker compose --profile tensorrtllm up --build
```

OpenAI-compatible API on host port **8004** (container 8000). The first launch
builds the engine (slow); persist `engines/tensorrt-llm/engines/` to cache it.

## Techniques to study here

| Feature | Technique |
|---|---|
| Engine compilation | Kernel fusion / graph optimization for the target GPU |
| In-flight batching | Continuous batching in the runtime |
| FP8 / INT4 AWQ | Quantization for throughput |
| Paged KV cache | PagedAttention-style memory management |
| Speculative / Medusa | Speculative decoding |

## Requirements

- NVIDIA GPU (Hopper/Ada for FP8) + `nvidia-container-toolkit`
- Significant disk + time for the engine build
- Hugging Face token for gated models
