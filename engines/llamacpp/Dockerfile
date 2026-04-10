# llama.cpp engine — OpenAI-compatible server (CPU or GPU).
#
# Best for edge / CPU inference. Serves GGUF models with an OpenAI-compatible API.
# This image runs on CPU by default; build the CUDA variant for GPU offload.
FROM ghcr.io/ggml-org/llama.cpp:server

# Mount a GGUF model at /models and point MODEL_PATH at it (see docker-compose.yml).
ENV MODEL_PATH=/models/model.gguf

ENTRYPOINT []
CMD ["/bin/bash", "-lc", "/app/llama-server \
  -m ${MODEL_PATH} \
  --host 0.0.0.0 --port 8000 \
  -c ${CTX_SIZE:-4096} \
  -np ${PARALLEL:-4} \
  --prompt-cache-all"]
