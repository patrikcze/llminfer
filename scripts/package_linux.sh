#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${VERSION:-$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")}"
ARCH="${1:-$(uname -m)}"

case "${ARCH}" in
    x86_64|amd64)
        ARCH_LABEL="x86_64"
        PRESET="${PRESET:-linux-x64-cpu-release}"
        ;;
    aarch64|arm64)
        ARCH_LABEL="arm64"
        PRESET="${PRESET:-linux-arm64-cpu-release}"
        ;;
    *)
        echo "Unsupported Linux architecture: ${ARCH}" >&2
        exit 1
        ;;
esac

BUILD_DIR="${ROOT_DIR}/build/${PRESET}"
DIST_DIR="${ROOT_DIR}/dist"
STAGE_NAME="llminfer-${VERSION}-linux-${ARCH_LABEL}"
STAGE_DIR="${DIST_DIR}/${STAGE_NAME}"

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/bin" "${STAGE_DIR}/configs"

cp "${BUILD_DIR}/llminfer" "${STAGE_DIR}/bin/llminfer"
chmod 0755 "${STAGE_DIR}/bin/llminfer"

cp "${ROOT_DIR}/LICENSE" "${STAGE_DIR}/"
cp "${ROOT_DIR}/THIRD_PARTY_NOTICES.md" "${STAGE_DIR}/"
cp "${ROOT_DIR}/README.md" "${STAGE_DIR}/"
cp "${ROOT_DIR}/configs/"*.toml "${STAGE_DIR}/configs/"

ARCHIVE="${DIST_DIR}/${STAGE_NAME}.tar.gz"
tar -C "${DIST_DIR}" -czf "${ARCHIVE}" "${STAGE_NAME}"
(cd "${DIST_DIR}" && sha256sum "${STAGE_NAME}.tar.gz" > "SHA256SUMS-linux-${ARCH_LABEL}.txt")

echo "Packaged: ${ARCHIVE}"
cat "${DIST_DIR}/SHA256SUMS-linux-${ARCH_LABEL}.txt"
