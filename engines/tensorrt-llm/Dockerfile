# TensorRT-LLM engine — OpenAI-compatible server.
#
# Best raw performance on NVIDIA hardware. TensorRT-LLM compiles a model into an
# optimized engine, then serves it. The official release image ships `trtllm-serve`
# which exposes an OpenAI-compatible API on port 8000.
#
# Requires NVIDIA GPU + nvidia-container-toolkit. The first run compiles the engine,
# which can take a while; cache it in a mounted volume for subsequent runs.
FROM nvcr.io/nvidia/tritonserver:24.10-trtllm-python-py3

ENV MODEL_ID=meta-llama/Meta-Llama-3-8B-Instruct

ENTRYPOINT []
CMD ["/bin/bash", "-lc", "trtllm-serve ${MODEL_ID} \
  --host 0.0.0.0 --port 8000 \
  --backend pytorch \
  --max_batch_size ${MAX_BATCH:-256}"]
