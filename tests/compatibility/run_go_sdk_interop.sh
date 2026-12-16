#!/usr/bin/env bash
# Launches llminfer serve over verified HTTPS (TLS 1.2/1.3) and runs BOTH:
#   1. tests/compatibility/test_curl.sh
#   2. tests/compatibility/go-sdk (Official OpenAI Go SDK + Official Anthropic Go SDK)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LLMINFER_BIN="${LLMINFER_BIN:-${ROOT_DIR}/build/macos-arm64-mlx-release/llminfer}"
MODEL="${LLMINFER_MODEL:-mlx-community/Qwen3-4B-Instruct-2507-4bit}"
BACKEND="${LLMINFER_BACKEND:-auto}"
PORT="${LLMINFER_PORT:-18443}"

TMP_DIR="$(mktemp -d)"
SERVER_PID=""
cleanup() {
    if [[ -n "${SERVER_PID}" ]]; then
        kill -TERM "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

# Generate valid SAN certificate for 127.0.0.1 / localhost
openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "${TMP_DIR}/server.key" \
    -out "${TMP_DIR}/server.crt" \
    -days 1 -subj "/CN=127.0.0.1" \
    -addext "subjectAltName=IP:127.0.0.1,DNS:localhost" >/dev/null 2>&1
chmod 0600 "${TMP_DIR}/server.key"

API_KEY="llminfer-go-sdk-verified-key-0123456789"
printf '%s\n' "${API_KEY}" > "${TMP_DIR}/api.key"
chmod 0600 "${TMP_DIR}/api.key"

"${LLMINFER_BIN}" serve \
    --model "${MODEL}" \
    --backend "${BACKEND}" \
    --ctx-size 4096 \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --api-key-file "${TMP_DIR}/api.key" \
    --tls-cert "${TMP_DIR}/server.crt" \
    --tls-key "${TMP_DIR}/server.key" \
    >"${TMP_DIR}/server.log" 2>&1 &
SERVER_PID=$!

# Wait for /health/ready over verified HTTPS
READY=0
for _ in $(seq 1 60); do
    if curl -fsS --cacert "${TMP_DIR}/server.crt" "https://127.0.0.1:${PORT}/health/ready" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 0.5
done
if [[ "${READY}" -ne 1 ]]; then
    echo "ERROR: llminfer server failed to become ready:" >&2
    cat "${TMP_DIR}/server.log" >&2
    exit 1
fi

export LLMINFER_BASE_URL="https://127.0.0.1:${PORT}"
export LLMINFER_API_KEY="${API_KEY}"
export LLMINFER_CACERT="${TMP_DIR}/server.crt"
export LLMINFER_MODEL="default"

echo "=== Running curl verified HTTPS interoperability checks ==="
bash "${ROOT_DIR}/tests/compatibility/test_curl.sh"

echo "=== Running official OpenAI Go SDK + Anthropic Go SDK verified HTTPS tests ==="
(cd "${ROOT_DIR}/tests/compatibility/go-sdk" && go test -v ./...)

echo "=== ALL LIVE HTTPS CURL + GO SDK INTEROP TESTS PASSED ==="
