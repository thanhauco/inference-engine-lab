#!/usr/bin/env bash
# Bootstrap the Inference Engine Laboratory (mock path, no GPU).
set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> Building and starting the local stack (mock engine + gateway + observability)"
docker compose up --build -d

echo "==> Waiting for the gateway to become healthy..."
for i in $(seq 1 30); do
  if curl -sf http://localhost:8000/health >/dev/null; then
    echo "    gateway is up."
    break
  fi
  sleep 2
done

cat <<'EOF'

Stack is up:
  Chat UI        -> http://localhost:8080
  Benchmark UI   -> http://localhost:8081
  Admin console  -> http://localhost:8082
  Gateway (API)  -> http://localhost:8000/docs
  Prometheus     -> http://localhost:9090
  Grafana        -> http://localhost:3000  (admin / admin)

Try a request:
  curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"mock-llama3","messages":[{"role":"user","content":"Explain PagedAttention."}]}'
EOF
