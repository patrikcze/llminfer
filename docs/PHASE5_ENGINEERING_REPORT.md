# LLMInfer Phase V — Production Hardening Engineering Report

**Branch:** `phase5/production-hardening`  
**Baseline Release / Commit:** `v0.4.0` (`bced512b7052c63a733702a10f5f578bdbf60cbd`)  
**Host Platform:** macOS ARM64 (Apple M5, 32 GiB unified memory)  
**Version Policy:** Version remains `0.4.0` pending final review and release authorization (no automatic push, tag, or release performed).

---

## 1. Finding Classification & Remediation Matrix

| ID | Priority | Classification | Affected Files | Summary of Fix & Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **V-P0-01** | P0 | `FIXED_AND_VERIFIED` | `include/llminfer/runtime.hpp`, `src/runtime/runtime.cpp` | Linearized LRU and idle eviction under a single `unique_lock(meta_mu_)`, atomically revalidating `active_executions == 0`, setting `unloading = true`, and detaching from `resident_models_` before teardown. Verified with barrier-synchronized lease-vs-eviction test under Release, ASan+UBSan, and TSan. |
| **V-P0-02** | P0 | `FIXED_AND_VERIFIED` | `include/llminfer/runtime.hpp`, `src/runtime/runtime.cpp` | Converted `LoadedModelState::last_access`, `idle_timeout_seconds`, `unloading`, and `unload_after_use` to atomics. Verified zero data races under ThreadSanitizer (`halt_on_error=1:second_deadlock_stack=1`, zero suppressions). |
| **V-P0-03** | P0 | `FIXED_AND_VERIFIED` | `src/runtime/runtime.cpp`, `src/models/model_manager.cpp` | Fixed first-model memory-budget bypass (`if (needed_bytes > budget)`), switched to overflow-safe `reserved > budget - needed_bytes`, added `inflight_reserved_bytes_` with RAII release on load failure, and scaled estimates by `max_parallel_sequences`, `mmproj`, and `draft_model` with saturating arithmetic. Verified with 1 MiB budget rejection test. |
| **V-P0-04** | P0 | `FIXED_AND_VERIFIED` | `src/models/model_manager.cpp` | Rejected duplicate aliases, cross-model ID/alias collisions, invalid/traversal IDs, and re-registration of `Loading`/`Ready`/`Unloading` models; cleaned stale aliases on unloaded re-registration. Verified in `[phase5][multimodel]`. |
| **V-P0-05** | P0 | `FIXED_AND_VERIFIED` | `src/models/model_downloader.cpp` | Implemented transactional directory-level atomic publish (staging all files + manifest + validating staged bundle before single directory rename, preserving prior valid installs on failure, idempotent re-pull), full ancestor symlink validation (`verify_no_symlink_ancestors`), `getaddrinfo()` DNS-resolved IPv4/IPv6 private/loopback/link-local/metadata SSRF checks, strict port `[1..65535]`, full-origin `(scheme, host, port)` redirect credential stripping, 4 MiB metadata cap, strict 64-hex SHA-256 & expected size checks with overflow-safe sum. Verified with 34/34 assertions in `[downloader]`. |
| **V-P0-06** | P0/P1 | `FIXED_NOT_RUNTIME_VERIFIED` / `BLOCKED_MODEL` | `workers/mlx/Sources/llminfer-mlx-worker/WorkerMain.swift`, `src/backends/mlx/mlx_backend.cpp`, `include/llminfer/media.hpp` | Aligned bounded limits (`MediaLimits::max_total_media_bytes = 20 MiB` -> ~26.7 MiB base64 inside 32 MiB bounded IPC frame in both C++ & Swift); hardened Swift VLM branch with post-vision context-limit enforcement, `repetitionPenalty`/`repetitionContextSize`, stop-sequence holdback, `.toolCall` preservation, accurate `ttft_ms`/`prompt_eval_ms`/`generation_ms`, and explicit rejection of unsupported guided JSON on VLM. Rebuilt `llminfer-mlx-worker` Release via `xcodebuild` (`BUILD SUCCEEDED`). Runtime VLM execution remains `BLOCKED_MODEL` (no local MLX VLM weights on host). |
| **V-P1-01** | P1 | `FIXED_AND_VERIFIED` | `src/backends/gguf/gguf_backend.cpp`, `tests/integration/test_runtime_integration.cpp` | Verified 8-slot continuous batching across 2 waves (16 requests) with unequal lengths, stop sequences, GBNF structured JSON, and slot reuse under Release, ASan+UBSan, and TSan with zero cross-slot bleed. |
| **V-P1-02** | P1 | `FIXED_AND_VERIFIED` | `src/backends/gguf/gguf_backend.cpp`, `tests/integration/test_runtime_integration.cpp` | Upgraded speculative draft/target validation to verify vocab type, size, BOS/EOS/EOT, and head/tail/strided token text, EOG status, and attributes; checked `llama_memory_seq_rm()` return values explicitly; propagated cancellation & deadlines into draft prefill/generation. Verified partial-rejection (`repeat_penalty=1.25f`) 100% target-only token-ID parity and stop-sequence handling under Release, ASan+UBSan, and TSan. |
| **V-P1-03** | P1 | `FIXED_AND_VERIFIED` | `src/api/ollama/ollama_adapter.cpp`, `src/runtime/runtime.cpp` | Fixed `keep_alive: 0` immediate unload on lease release (unless pinned), clamped positive `keep_alive` strictly to administrative `model_idle_timeout_seconds` ceiling, and rejected malformed/non-finite `keep_alive` values with HTTP 400. Verified in `[phase5][multimodel]` and `[ollama]` (58/58 assertions). |
| **V-P1-04** | P1 | `FIXED_AND_VERIFIED` | `include/llminfer/c_api.h`, `src/c_api/c_api.cpp`, `tests/c_api/test_c_api.c`, `docs/integration/native-c-abi.md` | Added strictly additive C ABI v3 (`llminfer_model_register_json`, size-versioned `llminfer_generate_v3_options_t` / `llminfer_generate_v3` with `model_id` & `images_json_utf8`, `llminfer_embed_json`) preserving 100% v1/v2 compatibility. Verified with full C11 multi-model test and Go/CGO test without HTTP server under Release, ASan+UBSan, and TSan. |
| **V-P2-01** | P2 | `FIXED_AND_VERIFIED` | `docs/api/compatibility-matrix.md`, `docs/integration/native-c-abi.md`, `docs/PHASE5_IMPLEMENTATION_PLAN.md`, `docs/PHASE5_ENGINEERING_REPORT.md` | Reconciled outdated text-only restrictions and documented Ollama API and C ABI v3 accurately. |
| **HW-GPU** | P2 | `BLOCKED_HARDWARE` | N/A | NVIDIA CUDA, Vulkan, and multi-GPU remain hardware-unverified on this Apple Silicon host. |

---

## 2. Verification Evidence & Commands

1. **ASan + UBSan (`build/macos-asan`):**
   - `[phase5]`: **77 / 77 assertions passed in 3 test cases** (barrier lease-vs-eviction, memory budget, alias collision, 8-slot batching multi-wave slot reuse, speculative partial-rejection parity).
   - `llminfer_c_api_test`: **PASSED** (C ABI v1/v2/v3 multi-model registration, alias routing, embeddings, cancel, recovery, unload).
2. **ThreadSanitizer (`build/macos-tsan`, `TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1"`):**
   - `[phase5]`: **77 / 77 assertions passed in 3 test cases** — **ZERO data races, ZERO deadlocks, ZERO suppressions**.
   - `llminfer_c_api_test`: **PASSED** — **ZERO data races**.
3. **Go/CGO (`examples/go-cgo`):**
   - **PASSED** against `libllminfer.0.4.0.dylib` (zero HTTP server, cancel + recovery, `count_tokens_json`, v2 prefix cache reuse).
4. **Full Release CTest (`ctest --preset macos-arm64-mlx-release --output-on-failure`):**
   - **36 / 36 tests passed (100%)** in 199.68s (including all Phase I–V unit, GGUF, MLX, IPC fault-injection, multi-model barrier, 8-slot batching, speculative partial-rejection parity, verified downloader, OpenAI, Anthropic, Ollama NDJSON, and HTTPS TLS 1.2/1.3 suites).

---

## 3. ABI Compatibility & Release Recommendation

- **ABI Compatibility:** 100% backwards-compatible with C ABI v1 and v2 (`struct_size` checks preserved; zero struct layout mutations; all new capabilities exposed via strictly additive v3 functions/structs).
- **Recommended Next Release Version:** **`v0.5.0`** (minor bump warranted by additive C ABI v3 symbols) or **`v0.4.1`** if shipped strictly as a hardening patchset prior to stabilizing v3 C ABI headers. Do not publish or tag until cross-platform CI runs on Linux/Windows and you explicitly authorize the release.
