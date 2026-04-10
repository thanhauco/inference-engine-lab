# Engines

Every engine exposes the **same OpenAI-compatible API**, so the gateway,
benchmarks, and UIs work unchanged. Swap engines by activating a compose profile
and pointing the gateway's `ENGINES` map at the new replica.

## At a glance

| Engine | Best for | GPU | Host port | Signature technique |
|---|---|---|---|---|
| **mock** | Learning internals, no hardware | none | 9000 | Readable PagedAttention + scheduler + prefix cache |
| **vLLM** | General high-throughput serving | NVIDIA | 8001 | PagedAttention, continuous batching, FP8 |
| **SGLang** | Structured generation, complex prompts | NVIDIA | 8002 | RadixAttention, constrained decoding |
| **llama.cpp** | Edge / CPU inference | CPU or NVIDIA | 8003 | GGUF quantization, prompt cache |
| **TensorRT-LLM** | Max performance on NVIDIA | NVIDIA | 8004 | Compiled engine, in-flight batching |

## Wiring an engine into the gateway

The gateway routes by model name. Set `ENGINES` (JSON) to map model names to one or
more replica URLs:

```yaml
# docker-compose.yml (gateway service)
environment:
  ENGINES: >-
    {
      "mock-llama3": ["http://mock-engine:9000"],
      "llama3-vllm": ["http://vllm:8000"],
      "llama3-sglang": ["http://sglang:8000"]
    }
```

Then call any of them with the standard OpenAI schema:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"llama3-vllm","messages":[{"role":"user","content":"hi"}]}'
```

## Fair comparison

Use the **same** model, prompts, and benchmark commands across engines:

```bash
make bench-all GATEWAY_URL=http://localhost:8000 MODEL=llama3-vllm
make bench-all GATEWAY_URL=http://localhost:8000 MODEL=llama3-sglang
```

Results land in `results/` and on the Grafana dashboard, so you can compare TTFT,
TPOT, throughput, and prefix-cache speedup head to head.

## Requirements summary

- **mock / llama.cpp (CPU):** no GPU required.
- **vLLM / SGLang / TensorRT-LLM:** NVIDIA GPU + `nvidia-container-toolkit`.
- Gated models need `HUGGING_FACE_HUB_TOKEN` in the environment.

See each engine's own README for flags and the techniques to study there:
[`vllm`](../engines/vllm/README.md) ·
[`sglang`](../engines/sglang/README.md) ·
[`llamacpp`](../engines/llamacpp/README.md) ·
[`tensorrt-llm`](../engines/tensorrt-llm/README.md)
