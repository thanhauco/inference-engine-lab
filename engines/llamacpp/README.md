# llama.cpp

Best for **edge deployment and CPU inference**. Serves quantized **GGUF** models
with an OpenAI-compatible API and a built-in prompt cache.

## Get a model

Download a GGUF file into `./models` (git-ignored), e.g.:

```bash
mkdir -p models
# example: a small instruct model in GGUF format
huggingface-cli download <repo> <file>.gguf --local-dir models
mv models/<file>.gguf models/model.gguf
```

## Run

```bash
export MODEL_PATH=/models/model.gguf
docker compose --profile llamacpp up --build
```

OpenAI-compatible API on host port **8003** (container 8000).

## Techniques to study here

| Flag | Technique |
|---|---|
| GGUF Q4/Q5/Q8 | Weight quantization for tiny memory footprints |
| `-np` (parallel) | Continuous batching across slots |
| `--prompt-cache-all` | Prompt/prefix caching |
| `-ngl` (GPU layers) | Partial GPU offload |

## Requirements

- Runs on **CPU** with no GPU. For GPU offload, build the CUDA image and pass `-ngl`.
