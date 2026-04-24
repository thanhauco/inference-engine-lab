# vLLM

Production engine that pioneered **PagedAttention** and continuous batching.

## Run

```bash
export MODEL_ID=meta-llama/Meta-Llama-3-8B-Instruct
docker compose --profile vllm up --build
```

The OpenAI-compatible API is exposed on host port **8001** (container 8000). Point
the gateway at it by adding the replica to `ENGINES`:

```json
{"llama3-vllm": ["http://vllm:8000"], "mock-llama3": ["http://mock-engine:9000"]}
```

## Techniques to study here

| Flag | Technique |
|---|---|
| `--enable-prefix-caching` | Automatic prefix cache (shared system prompts) |
| `--gpu-memory-utilization` | KV cache budget vs HBM |
| `--max-num-seqs` | Continuous-batching width |
| `--quantization fp8` | FP8 weight/activation quantization |
| `--speculative-model` | Speculative decoding (draft model) |

## Requirements

- NVIDIA GPU (Ampere+ recommended; FP8 needs Hopper/Ada)
- `nvidia-container-toolkit`
- A Hugging Face token for gated models (`HUGGING_FACE_HUB_TOKEN`)
