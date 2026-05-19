# Datasets

Shared prompt sets so every engine is benchmarked on the **same** inputs.

- [`prompts.json`](prompts.json) — single-turn, multi-turn, and long-context prompts,
  plus a shared system prompt used by the prefix-cache benchmark.

## Why a shared set matters

Benchmark numbers are only comparable when the inputs are identical. Reusing one
prompt set across vLLM, SGLang, llama.cpp, TensorRT-LLM, and the mock engine keeps
TTFT, TPOT, throughput, and prefix-cache speedup head-to-head and reproducible.

## Using it

```python
import json
prompts = json.load(open("datasets/prompts.json"))
system = prompts["system_prompt"]
for q in prompts["single_turn"]:
    ...  # send {system + q} to the gateway
```
