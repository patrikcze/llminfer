#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${VERSION:-$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")}"
BUILD_DIR="${ROOT_DIR}/build/macos-arm64-mlx-release"
WORKER_DIR="${ROOT_DIR}/workers/mlx/.build/xcode/Build/Products/Release"
DIST_DIR="${ROOT_DIR}/dist"
STAGE_NAME="llminfer-${VERSION}-darwin-arm64"
STAGE_DIR="${DIST_DIR}/${STAGE_NAME}"

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/bin" "${STAGE_DIR}/configs"

cp "${BUILD_DIR}/llminfer" "${STAGE_DIR}/bin/llminfer"
chmod 0755 "${STAGE_DIR}/bin/llminfer"

# Guardrail: fail packaging if llminfer accidentally links against non-system Homebrew dylibs
if otool -L "${STAGE_DIR}/bin/llminfer" | grep -qE '/opt/homebrew|/usr/local'; then
    echo "ERROR: llminfer links against non-system dynamic libraries:" >&2
    otool -L "${STAGE_DIR}/bin/llminfer" >&2
    exit 1
fi

if [[ -f "${WORKER_DIR}/llminfer-mlx-worker" ]]; then
    cp "${WORKER_DIR}/llminfer-mlx-worker" "${STAGE_DIR}/bin/llminfer-mlx-worker"
    chmod 0755 "${STAGE_DIR}/bin/llminfer-mlx-worker"
    for b in "${WORKER_DIR}"/*.bundle; do
        [[ -d "$b" ]] && cp -R "$b" "${STAGE_DIR}/bin/"
    done
fi

cp "${ROOT_DIR}/LICENSE" "${STAGE_DIR}/"
cp "${ROOT_DIR}/THIRD_PARTY_NOTICES.md" "${STAGE_DIR}/" 2>/dev/null || true
cp "${ROOT_DIR}/README.md" "${STAGE_DIR}/" 2>/dev/null || true
cp "${ROOT_DIR}/configs/"*.toml "${STAGE_DIR}/configs/"

ARCHIVE="${DIST_DIR}/${STAGE_NAME}.tar.gz"
tar -C "${DIST_DIR}" -czf "${ARCHIVE}" "${STAGE_NAME}"

python3 "${ROOT_DIR}/scripts/generate_sbom.py" --version "${VERSION}" --output "${DIST_DIR}/llminfer-${VERSION}-sbom.cdx.json"

(cd "${DIST_DIR}" && shasum -a 256 "${STAGE_NAME}.tar.gz" "llminfer-${VERSION}-sbom.cdx.json" > SHA256SUMS.txt)
echo "Packaged: ${ARCHIVE}"
cat "${DIST_DIR}/SHA256SUMS.txt"
