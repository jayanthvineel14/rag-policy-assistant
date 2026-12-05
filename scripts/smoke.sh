#!/usr/bin/env bash
# Starts the API, checks health, asks one answerable and one unanswerable
# question, and verifies that restricted content stays hidden from public callers.
set -euo pipefail

PORT="${PORT:-8765}"
BASE="http://127.0.0.1:${PORT}"
export INDEX_PATH="${INDEX_PATH:-$(mktemp -d)/index.json}"

uvicorn app.api:app --port "$PORT" --log-level warning &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 40); do
  curl -fsS "$BASE/health" >/dev/null 2>&1 && break
  sleep 0.25
done

ask() {
  curl -fsS -X POST "$BASE/ask" -H 'content-type: application/json' \
    -d "{\"question\": \"$1\", \"access\": \"$2\"}"
}

fail() { echo "FAIL: $*" >&2; exit 1; }

curl -fsS "$BASE/health" | grep -q '"status":"ok"' || fail "health"
ask "How long is the grace period for a missed payment?" public | grep -q '30 day' || fail "grace period answer"
ask "What is the capital of France?" public | grep -q "enough information" || fail "abstention"
ask "How many days of backdating can a senior underwriter approve?" public | grep -q "15 days" && fail "restricted content leaked"

echo "smoke test passed"
