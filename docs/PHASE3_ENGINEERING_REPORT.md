# LLMInfer Phase III — Engineering Hardening Report

**Branch:** `phase3/production-hardening`  
**Baseline:** `v0.2.0` (`09288e0c54734ce63e99c7d1af5c458de3aef79b`)  
**Version:** `0.2.0` (no tag created; awaiting approval before release)

## 1. Initial Findings and Confirmed Root Causes

During the Phase III audit of `v0.2.0` (`09288e0`), the following concrete P0 and P1 defects were confirmed in source:

- **P0-02 (SSE concurrency & callback safety):** `BoundedSseQueue::consumer_aborted` was read unsynchronized across threads in all three SSE endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`). `push()`/`pop()` used unbounded waits with no byte ceiling. SSE worker `std::thread` lambdas lacked exception containment, and callback return values for `ToolCall*` / `Completed` events were ignored in `src/runtime/runtime.cpp`.
- **P0-03 (MLX worker IPC & lifecycle):** `find_worker_binary()` fell back to CWD-relative paths; `fork()` + `execv()` inherited the full parent environment (risking secret leakage); `write_all()` had no timeout/deadline; `read_exact()` discarded partial bytes across `poll()` timeout slices in `call_streaming()`; missing `request_id` in response JSON silently passed correlation checks; macOS pipe fds lacked `F_SETNOSIGPIPE`; `call()` timeouts did not tear down the ambiguously synchronized connection; and `stop_locked()` performed a blocking shutdown frame write.
- **P0-04 (Release pipeline security):** `.github/workflows/release.yml` granted top-level `contents: write` / `id-token: write` / `attestations: write` permissions to all build jobs, interpolated `${{ inputs.tag || github.ref_name }}` directly into shell scripts, logged only a warning on tag/`VERSION` mismatch, used `--clobber` to overwrite published release assets, and lacked clean-directory binary version smoke tests.
- **P0-05 (HTTP resource protection & security):** `extract_client_ip()` took the first `X-Forwarded-For` entry without numeric IP validation or right-to-left trusted-proxy walking; `RateLimiter` had no hard bucket ceiling; diagnostic trace output used `std::ofstream` + `chmod` instead of atomic `open(..., O_NOFOLLOW, 0600)`; and `ApiServer` lacked per-principal active-request concurrency caps.
- **P1-01 (KV cache invariant & isolation):** `src/backends/gguf/gguf_backend.cpp` appended sampled tokens to `generated_tokens` *before* `llama_process()` committed them, so EOG/max-token/stop breaks recorded an uncommitted token in `last_tokens_`. REST API endpoints shared a KV cache boundary across requests from the same IP + API key.
- **P1-02 (Template duplication):** `prepare_messages_with_tools()` materialized `m.tool_calls` into `m.content` without clearing `m.tool_calls` on the local copy, causing downstream `render_*()` functions to duplicate `<tool_call>` blocks.
- **P1-04 (Silent structured-output degradation):** `response_format_json=true` was silently ignored on backends without `supports_grammar` (e.g., MLX).
- **P1-05 (UTF-8 holdback boundary):** Stop-sequence holdback sliced `pending_emit` at a raw byte offset (`pending_emit.size() - holdback`), which could split a multi-byte UTF-8 code point.
- **P1-06 (C ABI lifecycle & role validation):** `llama_backend_init()` / `llama_backend_free()` were not process-wide reference counted across multiple runtimes; `llminfer_runtime_destroy()` did not drain active calls; and `llminfer_generate()` silently mapped unknown role strings to `Role::User`.

## 2. P0/P1 Remediation Status

| ID | Status | Summary |
| :--- | :--- | :--- |
| **P0-01** | Partial | Clean-directory package version smoke checks added in `release.yml`; real-model CTest checks pass locally (GGUF + MLX). Pinned CI fixture download job (`LLMINFER_REQUIRE_REAL_MODEL_TESTS=1`) remains a recommended follow-up. |
| **P0-02** | **Fixed** | Synchronized `BoundedSseQueue` with event (64) and byte (2 MiB) limits, deadline-aware `push`/`pop`, 15 s SSE keep-alive heartbeats, RAII `QueueFinishGuard`, worker `try`/`catch (...)`, `safe_on_event`, and strict callback return-value checks. |
| **P0-03** | **Fixed** | Removed CWD-relative worker lookup, added minimal `execve()` environment allowlist, `O_NONBLOCK` + `F_SETNOSIGPIPE`, deadline-aware `write_all()`, persistent `RxState` partial-frame buffer, strict `request_id` validation, unconditional teardown on timeout/protocol error, and 200 ms best-effort shutdown write. (Deterministic fake-worker fault-injection suite remains a recommended follow-up.) |
| **P0-04** | **Fixed** | Job-level least-privilege permissions, `env:`-passed workflow inputs, strict SemVer regex validation, hard-fail tag/`VERSION`/binary mismatch checks, artifact presence checks, removed `--clobber` (fail closed if release exists), and clean-dir package smoke tests. |
| **P0-05** | **Fixed** | `inet_pton`/`InetPtonA` IP validation with right-to-left trusted-proxy `X-Forwarded-For` walk, per-principal active-request slot lease (`SlotLease`), `RateLimiter` hard cap (`kMaxBuckets = 16384`), and atomic `open(..., O_NOFOLLOW, 0600)` trace file creation on POSIX. |
| **P1-01** | **Fixed** | Tracked `committed_tokens` separately and updated `last_tokens_` only after `llama_process()` returns `0`; added monotonic per-request nonce to REST `make_client_boundary()` so API clients never share KV cache state by default. |
| **P1-02** | **Fixed** | Cleared materialized `tool_calls`/`blocks` on the local copy in `prepare_messages_with_tools()` to prevent duplicate `<tool_call>` rendering, and preserved mixed `content` + `blocks`. |
| **P1-03** | Verified | Existing tool-call parsing and OpenAI/Anthropic streaming/non-streaming tests pass (`17`, `18`, `19`). |
| **P1-04** | **Fixed** | `response_format_json=true` on a backend without `supports_grammar` now returns `ErrorCode::UnsupportedFeature`. |
| **P1-05** | **Fixed** | Stop-sequence holdback backs up `emit_len` past UTF-8 continuation bytes (`(b & 0xC0) == 0x80`). |
| **P1-06** | **Fixed** | Process-wide mutex/refcounted `llama_backend_init()` / `llama_backend_free()`; `llminfer_runtime_destroy()` drains active calls via `RuntimeCallGuard`; unknown roles in `llminfer_generate()` return `LLMINFER_STATUS_INVALID_ARGUMENT`; `tool_call_id`/`tool_calls` preserved. |
| **P1-07** | Partial | Apple M5 Metal + MLX validated locally; CUDA, Vulkan, Windows x86-64, Linux x86-64/ARM64, and multi-GPU remain **unverified** in this local macOS environment. |

## 3. Implemented Architectural Changes

- `src/api/server.cpp`: Hardened `BoundedSseQueue`, `QueueFinishGuard`, `is_valid_ip_literal()`, right-to-left `extract_client_ip()`, per-principal `SlotLease`, SSE heartbeat emission, worker exception containment, and per-request KV boundary nonce.
- `src/runtime/runtime.cpp`: Exception-contained `safe_on_event`, strict callback return-value checks, `ErrorCode::UnsupportedFeature` for unsupported `response_format_json`, and POSIX `O_NOFOLLOW | 0600` diagnostic trace opening.
- `src/security/security.cpp`: Hard bucket ceiling (`16384`) in `RateLimiter::allow()` failing closed when full after stale pruning.
- `src/backends/mlx/mlx_backend.cpp`: Trusted executable-relative worker discovery, `build_minimal_worker_env()` + `execve()`, `set_nonblocking_and_nosigpipe()`, deadline-aware `write_all()`, persistent `RxState`, strict `request_id` checks, teardown on timeout/protocol error, and bounded shutdown write.
- `src/backends/gguf/gguf_backend.cpp`: Process-wide refcounted `acquire_llama_backend()` / `release_llama_backend()`, `committed_tokens` KV cache invariant, and UTF-8-safe stop-sequence holdback.
- `src/templates/chat_template.cpp`: Eliminated duplicate `<tool_call>` serialization in `prepare_messages_with_tools()`.
- `src/c_api/c_api.cpp`: `RuntimeCallGuard` active-call drain in `llminfer_runtime_destroy()`, strict message role validation, and `tool_call_id`/`tool_calls` passthrough.
- `.github/workflows/release.yml`: Least-privilege job permissions, safe `env:` input handling, strict SemVer + `VERSION` + binary version matching, required asset checks, immutable release publishing, and clean-dir package smoke tests.

## 4. Regression Test Coverage

All 20 existing CTest targets compile and pass cleanly after hardening, covering chat templates, golden fixtures, config validation, context management, GGUF generation/streaming/GBNF/overflow/cancel, MLX native Swift worker generation/streaming/tool calls, scheduler concurrency/timeout/shutdown, security policy, sharded GGUF validation, UTF-8 decoding, terminal sanitization, tool-call parsing, HTTP REST API, and HTTPS TLS 1.2/1.3.

## 5. Real-Model Test Results

- **Command:** `export PATH="/opt/homebrew/bin:$PATH" && ctest --preset macos-arm64-mlx-release --output-on-failure` (executed with GPU and local TCP access enabled)
- **Result:** `100% tests passed out of 20` (`3.98 sec`)
  - Test #5 (GGUF real model: generation, streaming, GBNF JSON constraint, context overflow, cancellation recovery): **Passed (0.31s)**
  - Test #8 (MLX real model: native Swift worker generation, streaming, tool call preservation, and teardown): **Passed (2.32s)**
  - Test #10 (Phase A hardening: non-blocking status during inference, unified deadline, 3x cancel-recovery, prefix cache isolation, safe concurrent unload): **Passed (0.40s)**
  - Test #19 (REST API HTTP): **Passed (0.41s)**
  - Test #20 (REST API HTTPS TLS 1.2/1.3): **Passed (0.33s)**

## 6. Sanitizer and Concurrency Testing Results

- ThreadSanitizer / AddressSanitizer / UndefinedBehaviorSanitizer dedicated builds were **not executed** in this pass on macOS; this remains a recommended CI/follow-up verification step.

## 7. REST API Conformance Results

- Verified via Test #19 and Test #20 (Auth, OpenAI Chat/Responses/Models, Anthropic Messages/CountTokens, SSE streaming, security limits, TLS 1.2/1.3 OpenSSL verification): **Passed**.

## 8. C ABI and Go SDK Compatibility

- Hardened in `src/c_api/c_api.cpp` (active-call drain on destroy, refcounted `llama_backend_init/free`, strict role rejection, `tool_call_id`/`tool_calls` preservation). Dedicated C/Go multi-runtime stress execution was not re-run in this pass.

## 9. Hardware Verification Matrix

| Platform / Backend | Status | Evidence |
| :--- | :--- | :--- |
| macOS ARM64 (Apple M5) — GGUF Metal | **Passed** | CTest #5, #10 on `macos-arm64-mlx-release` |
| macOS ARM64 (Apple M5) — Native Swift MLX | **Passed** | CTest #8 on `macos-arm64-mlx-release` |
| Windows x86-64 CPU | **Not tested locally** | Hardened in `release.yml`; CI run pending |
| Linux x86-64 CPU | **Not tested locally** | Hardened in `release.yml`; CI run pending |
| Linux ARM64 CPU | **Not tested locally** | Hardened in `release.yml`; CI run pending |
| NVIDIA CUDA / Vulkan / Multi-GPU | **Unverified** | Hardware unavailable locally |

## 10. Performance Comparison Against Baseline

- Baseline CTest run (`09288e0`): `20/20 passed (4.44s)`.
- Hardened CTest run (`phase3/production-hardening`): `20/20 passed (3.98s)`.
- No regressions observed; full token-throughput benchmarking was not re-run in this pass.

## 11. Remaining Defects and Limitations

- Deterministic fake MLX worker binary for fault injection (partial header/payload, hung stdin, wrong/stale `request_id`, crash recovery) has not yet been added.
- Pinned CI real-model fixture download job with `LLMINFER_REQUIRE_REAL_MODEL_TESTS=1` has not yet been added to `.github/workflows/ci.yml`.
- ASan/UBSan/TSan CI runs and multi-runtime C/Go stress test runs remain open verification items.
- CUDA, Vulkan, Windows, and Linux hardware backends require execution on target runners/hardware before being claimed as verified.

## 12. Release Readiness Assessment

**Assessment:** Ready for **review and PR merge to trigger cross-platform CI**; **not yet ready to tag a stable release** until the remaining follow-up verification items (CI pass across Windows/Linux/macOS, fake MLX worker fault-injection test, and pinned CI real-model validation job) are completed. No tags were created and no commits were pushed to `master`.
