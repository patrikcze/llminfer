#!/usr/bin/env bash
# Verified HTTPS curl interoperability test against a running llminfer server.
# Never disables TLS certificate verification (uses --cacert).
set -euo pipefail

BASE_URL="${LLMINFER_BASE_URL:?Set LLMINFER_BASE_URL (e.g. https://127.0.0.1:8443)}"
API_KEY="${LLMINFER_API_KEY:?Set LLMINFER_API_KEY}"
MODEL="${LLMINFER_MODEL:-default}"
CACERT="${LLMINFER_CACERT:-}"

CURL_TLS=()
if [[ -n "${CACERT}" ]]; then
    CURL_TLS=(--cacert "${CACERT}")
fi

echo "[1/7] GET /health/ready"
curl -fsS "${CURL_TLS[@]}" "${BASE_URL}/health/ready" | grep -q '"ready"'

echo "[2/7] GET /v1/models (authenticated)"
curl -fsS "${CURL_TLS[@]}" -H "Authorization: Bearer ${API_KEY}" "${BASE_URL}/v1/models" | grep -q '"object":"list"'

echo "[3/7] POST /v1/chat/completions (non-streaming)"
curl -fsS "${CURL_TLS[@]}" -H "Authorization: Bearer ${API_KEY}" -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":16,\"temperature\":0}" \
    "${BASE_URL}/v1/chat/completions" | grep -q '"chat.completion"'

echo "[4/7] POST /v1/chat/completions (SSE streaming)"
curl -fsS -N "${CURL_TLS[@]}" -H "Authorization: Bearer ${API_KEY}" -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Say ok.\"}],\"max_tokens\":12,\"temperature\":0,\"stream\":true}" \
    "${BASE_URL}/v1/chat/completions" | grep -q '\[DONE\]'

echo "[5/7] POST /v1/responses (non-streaming)"
curl -fsS "${CURL_TLS[@]}" -H "Authorization: Bearer ${API_KEY}" -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"input\":\"Say ok.\",\"max_output_tokens\":12,\"temperature\":0}" \
    "${BASE_URL}/v1/responses" | grep -q '"object":"response"'

echo "[6/7] POST /v1/messages (Anthropic non-streaming)"
curl -fsS "${CURL_TLS[@]}" -H "x-api-key: ${API_KEY}" -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"max_tokens\":12,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Say ok.\"}]}" \
    "${BASE_URL}/v1/messages" | grep -q '"type":"message"'

echo "[7/7] POST /v1/completions (legacy SSE streaming)"
curl -fsS -N "${CURL_TLS[@]}" -H "Authorization: Bearer ${API_KEY}" -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"prompt\":\"1, 2, 3,\",\"max_tokens\":8,\"temperature\":0,\"stream\":true}" \
    "${BASE_URL}/v1/completions" | grep -q '\[DONE\]'

echo "ALL 7 CURL INTEROP CHECKS PASSED"
