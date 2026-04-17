# SGLang

Engine built around **RadixAttention** (automatic prefix-cache sharing via a radix
tree) with first-class **structured generation** (JSON/regex/grammar constrained
decoding).

## Run

```bash
export MODEL_ID=meta-llama/Meta-Llama-3-8B-Instruct
docker compose --profile sglang up --build
```

OpenAI-compatible API on host port **8002** (container 8000).

## Techniques to study here

| Flag / feature | Technique |
|---|---|
| RadixAttention (default) | Prefix cache sharing across requests |
| `--mem-fraction-static` | KV cache budget vs HBM |
| structured outputs | Constrained decoding (JSON/regex/EBNF) |
| `--speculative-algorithm EAGLE` | Speculative decoding |

## Requirements

- NVIDIA GPU + `nvidia-container-toolkit`
- Hugging Face token for gated models
