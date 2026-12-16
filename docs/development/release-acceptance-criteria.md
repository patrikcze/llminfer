# Release Acceptance Criteria & Test Profiles

## 1. Separated Test Profiles

| Profile | Command | Model Required | Purpose |
|---|---|---|---|
| **1. Unit Tests** | `./llminfer_core_tests "[unit],[config],[templates],[tools],[context],[security],[scheduler],[hardware]"` | No | Pure deterministic logic, golden templates, parser edge cases, security policies |
| **2. Core-Only Build** | `cmake --preset macos-arm64-core-only-release && cmake --build --preset macos-arm64-core-only-release` | No | Verifies `llminfer_core` builds and passes tests with ZERO HTTP/OpenSSL dependencies |
| **3. Mandatory GGUF Inference** | `LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 LLMINFER_TEST_GGUF_MODEL=/path/to/fixture.gguf ./llminfer_core_tests "[gguf]"` | **Yes (Fail on missing)** | Real loading, streaming, GBNF JSON, overflow rejection, 3× cancel-recovery, unified deadline, prefix cache isolation |
| **4. Mandatory MLX Inference** | `LLMINFER_REQUIRE_REAL_MODEL_TESTS=1 LLMINFER_TEST_MLX_MODEL=/path/to/mlx ./llminfer_core_tests "[mlx]"` | **Yes (Fail on missing)** | Real native Swift MLX generation, tool calls, 2× cancel-recovery, orphan-free teardown |
| **5. Server & HTTPS TLS Tests** | `./llminfer_server_tests` | Optional (fails if `LLMINFER_REQUIRE_REAL_MODEL_TESTS=1`) | OpenAI Chat/Responses/Models, Anthropic Messages/CountTokens, SSE, OpenSSL TLS 1.2/1.3 |
| **6. Official SDK Interop** | `tests/compatibility/test_sdk_interop.py` & `tests/compatibility/run_go_sdk_interop.sh` | Yes | Official OpenAI & Anthropic Python + Go SDKs + `curl` over verified HTTPS |
| **7. Experimental C ABI & Go/CGO** | `./llminfer_c_api_test` & `examples/go-cgo` | Optional / Recommended | Pure C11 & Go/CGO embedding with zero HTTP server |
| **8. Sanitizers (ASan/UBSan)** | `cmake -DLLMINFER_ENABLE_SANITIZERS=ON ...` | No | Memory safety and undefined behavior detection |

## 2. Mandatory Real-Model CI Mode

Setting `LLMINFER_REQUIRE_REAL_MODEL_TESTS=1` converts any missing GGUF/MLX fixture from `SKIP` into an explicit test `FAIL`. Required release acceptance jobs MUST NOT classify skipped inference tests as passed.

Pinned small fixtures are managed exclusively through [tests/fixtures/models.lock.json](../../tests/fixtures/models.lock.json) and fetched via `scripts/fetch_test_fixture.py` with strict SHA-256 verification.

## 3. Machine-Readable Release Verification Summary

Each release can generate a JSON verification report via:
```bash
python3 scripts/generate_verification_summary.py \
  --platform darwin-arm64 \
  --junit test_results.xml \
  --output dist/verification-darwin-arm64.json
```
distinguishing `passed`, `failed`, `skipped`, `unavailable_hardware`, `not_implemented`, and `not_tested`.
