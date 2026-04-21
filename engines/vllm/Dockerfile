# vLLM engine — OpenAI-compatible server.
#
# Requires an NVIDIA GPU + nvidia-container-toolkit on the host. The official
# vLLM image already ships an OpenAI-compatible API on port 8000, so the gateway,
# benchmarks, and UIs work against it unchanged.
FROM vllm/vllm-openai:latest

# Model is selected at runtime via MODEL_ID (see docker-compose.yml).
ENV MODEL_ID=meta-llama/Meta-Llama-3-8B-Instruct

ENTRYPOINT []
CMD ["/bin/bash", "-lc", "python -m vllm.entrypoints.openai.api_server \
  --model ${MODEL_ID} \
  --host 0.0.0.0 --port 8000 \
  --enable-prefix-caching \
  --gpu-memory-utilization ${GPU_MEM_UTIL:-0.90} \
  --max-num-seqs ${MAX_NUM_SEQS:-256}"]
