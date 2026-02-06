"""Benchmark suite for the Inference Engine Laboratory.

All benchmarks talk to the OpenAI-compatible gateway (or any engine directly),
so the same commands work against the mock engine today and vLLM/SGLang/llama.cpp/
TensorRT-LLM tomorrow. Run any of them as a module:

    python -m benchmarks.latency      --base-url http://localhost:8000 --model mock-llama3
    python -m benchmarks.throughput   --base-url http://localhost:8000 --model mock-llama3
    python -m benchmarks.prefix_cache --base-url http://localhost:8000 --model mock-llama3
    python -m benchmarks.speculative  --base-url http://localhost:8000 --model mock-llama3
"""
