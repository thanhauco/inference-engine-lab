# SGLang engine — OpenAI-compatible server.
#
# Requires an NVIDIA GPU + nvidia-container-toolkit. SGLang uses RadixAttention for
# automatic prefix sharing and excels at structured/complex generation.
FROM lmsysorg/sglang:latest

ENV MODEL_ID=meta-llama/Meta-Llama-3-8B-Instruct

ENTRYPOINT []
CMD ["/bin/bash", "-lc", "python -m sglang.launch_server \
  --model-path ${MODEL_ID} \
  --host 0.0.0.0 --port 8000 \
  --mem-fraction-static ${GPU_MEM_UTIL:-0.85}"]
