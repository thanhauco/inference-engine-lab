# Inference Engine Laboratory — developer shortcuts
# Usage: make <target>

.DEFAULT_GOAL := help

COMPOSE := docker compose
GATEWAY_URL ?= http://localhost:8000
MODEL ?= mock-llama3

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

.PHONY: up
up: ## Start mock engine + gateway + observability + UIs
	$(COMPOSE) up --build

.PHONY: down
down: ## Stop everything and remove volumes
	$(COMPOSE) down -v

.PHONY: logs
logs: ## Tail gateway + engine logs
	$(COMPOSE) logs -f gateway mock-engine

.PHONY: vllm sglang llamacpp trt
vllm: ## Start the vLLM engine profile (GPU)
	$(COMPOSE) --profile vllm up --build
sglang: ## Start the SGLang engine profile (GPU)
	$(COMPOSE) --profile sglang up --build
llamacpp: ## Start the llama.cpp engine profile (CPU/GPU)
	$(COMPOSE) --profile llamacpp up --build
trt: ## Start the TensorRT-LLM engine profile (GPU)
	$(COMPOSE) --profile tensorrtllm up --build

.PHONY: bench-latency bench-throughput bench-prefix bench-spec bench-all
bench-latency: ## Latency benchmark
	python -m benchmarks.latency --base-url $(GATEWAY_URL) --model $(MODEL)
bench-throughput: ## Throughput benchmark
	python -m benchmarks.throughput --base-url $(GATEWAY_URL) --model $(MODEL) --concurrency 64
bench-prefix: ## Prefix-cache benchmark
	python -m benchmarks.prefix_cache --base-url $(GATEWAY_URL) --model $(MODEL)
bench-spec: ## Speculative decoding benchmark
	python -m benchmarks.speculative --base-url $(GATEWAY_URL) --model $(MODEL)
bench-all: bench-latency bench-throughput bench-prefix bench-spec ## Run all benchmarks

.PHONY: dev-gateway dev-engine
dev-gateway: ## Run the gateway locally (no docker)
	cd gateways/openai-compatible && uvicorn app.main:app --reload --port 8000
dev-engine: ## Run the mock engine locally (no docker)
	cd engines/mock && uvicorn app.main:app --reload --port 9000

.PHONY: test
test: ## Run python tests
	pytest -q
