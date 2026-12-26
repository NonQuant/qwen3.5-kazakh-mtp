#!/usr/bin/env bash
# Serve a model with vLLM, request 10 tokens, then stop the server.
# Usage: scripts/smoke_test.sh <repo id or folder>
set -euo pipefail

model=${1:?usage: scripts/smoke_test.sh <model>}
port=${PORT:-8000}
log=$(mktemp)
url=http://127.0.0.1:$port
export PATH="$(cd "$(dirname "$0")/.." && pwd)/.venv/bin:$PATH"

if curl -s -o /dev/null "$url/health"; then
    echo "port $port is already in use" >&2
    exit 1
fi

vllm serve "$model" --host 127.0.0.1 --port "$port" \
    --max-model-len 4096 --gpu-memory-utilization 0.85 >"$log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null || true' EXIT

until curl -sf -o /dev/null "$url/health"; do
    if ! kill -0 $server 2>/dev/null; then
        tail -30 "$log" >&2
        echo "server exited, full log: $log" >&2
        exit 1
    fi
    sleep 5
done

curl -sf "$url/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\": \"$model\", \"prompt\": \"Қазақстанның астанасы\", \"max_tokens\": 10, \"temperature\": 0}"
echo
