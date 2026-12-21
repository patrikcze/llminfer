# LLMInfer Phase V — Production Hardening Implementation Plan

**Baseline:** `v0.4.0` (`bced512b7052c63a733702a10f5f578bdbf60cbd`)  
**Working Branch:** `phase5/production-hardening`  
**Host Platform:** macOS ARM64 (Apple M5, 32 GiB unified memory)

---

## 1. Confirmed Findings & Priority Breakdown

| ID | Priority | Component(s) | Confirmed Finding |
| :--- | :--- | :--- | :--- |
| **V-P0-01** | **P0** | `src/runtime/runtime.cpp`, `include/llminfer/runtime.hpp` | **Eviction / lease acquisition TOCTOU race:** `evict_to_fit_locked()` selects an eviction candidate under a shared lock (`meta_mu_`), then acquires a unique lock to remove it without re-checking `active_executions == 0` and without an atomic `unloading` state guard to prevent concurrent lease acquisition. |
| **V-P0-02** | **P0** | `include/llminfer/runtime.hpp`, `src/runtime/runtime.cpp` | **Unsynchronized shared fields:** `LoadedModelState::last_access` and `idle_timeout_seconds` are mutated under `shared_lock<shared_mutex>` or without synchronization from lease acquire/release and `set_model_keep_alive()`, creating data races under ThreadSanitizer. |
| **V-P0-03** | **P0** | `src/runtime/runtime.cpp` | **Memory budget bypass & overcommit:** `evict_to_fit_locked()` uses `needed_bytes > 0 && reserved > 0 && reserved + needed_bytes > budget`, allowing a first model larger than `budget` to bypass admission; lacks overflow-safe arithmetic (`needed_bytes > budget - reserved`) and in-flight load reservation tracking. |
| **V-P0-04** | **P0** | `src/models/model_manager.cpp` | **Registry identity & alias collisions:** `register_model()` does not reject duplicate aliases across distinct models, alias-to-ID collisions, or unsafe re-registration of currently resident models. |
| **V-P0-05** | **P0** | `src/models/model_downloader.cpp` | **Non-atomic multi-file publication & parent-symlink safety:** `pull_model()` renames files individually into `target_dir` before writing `llminfer-manifest.json`, checks only final path for symlinks (not parent directory components), lacks strict 64-hex SHA-256 format validation, lacks checked size arithmetic, and lacks DNS-resolved destination IP SSRF checks on download URLs and redirects. |
| **V-P0-06** | **P0/P1** | `workers/mlx/Sources/llminfer-mlx-worker/WorkerMain.swift`, `src/backends/mlx/mlx_backend.cpp`, `include/llminfer/media.hpp` | **MLX VLM branch parity & IPC frame bounds:** Multimodal branch in `WorkerMain.swift` ignores stop sequences, repetition penalty, context limit after vision preprocessing, structured output/schema rejection, and discards `.toolCall` events; IPC JSON frame size vs base64 image size limits need explicit alignment. |
| **V-P1-01** | **P1** | `src/backends/gguf/gguf_backend.cpp` | **Continuous batching hardening:** Verify multi-sequence isolation (2/4/8 slots), mixed prompt/generation lengths, stop sequences, structured GBNF output, deadlines, slow-client callback backpressure isolation, and repeated slot reuse without starvation or stale state. |
| **V-P1-02** | **P1** | `src/backends/gguf/gguf_backend.cpp` | **Speculative decoding tokenizer validation & rollback checking:** Current validation only checks `n_tokens`/`bos`/`eos`; must sample-verify token piece mappings and EOG semantics across target & draft vocabularies, check `llama_memory_seq_rm` return values, propagate cancellation/deadlines into draft prefill/generation, and test partial acceptance, full rejection, adaptive fallback, and incompatible-draft rejection. |
| **V-P1-03** | **P1** | `src/api/ollama/ollama_adapter.cpp`, `src/runtime/runtime.cpp`, `src/api/server.cpp` | **Ollama `keep_alive` semantics bug:** `keep_alive: 0` sets `idle_timeout_seconds = 0`, which `evict_idle_models()` treats as "disabled" instead of immediate unload; `set_model_keep_alive()` clamps with `max(configured, 3600)` allowing clients to exceed an administrator's tighter ceiling; no automatic idle eviction trigger on completion/background. |
| **V-P1-04** | **P1** | `include/llminfer/c_api.h`, `src/c_api/c_api.cpp`, `tests/c_api/test_c_api.c`, `examples/go-cgo/` | **Complete consumable native C ABI v3:** Add strictly additive `llminfer_model_register_json` and `llminfer_generate_v3_options_t` / `llminfer_generate_v3` (with explicit `model_id` selection per request) + `llminfer_embed_json` so Go/LLMTUI can register multiple models, route per request, cancel, recover, inspect residency, and unload without an HTTP server while preserving 100% v1/v2 binary compatibility. |
| **V-P1-05** | **P1** | `tests/integration/test_api_server.cpp` | **Unified provider conformance & security regression:** Expand cross-protocol tests (OpenAI, Anthropic, Ollama, C ABI) and run ASan + UBSan + TSan separately with zero suppressions of real races. |
| **V-P2-01** | **P2** | `README.md`, `docs/api/compatibility-matrix.md`, `docs/integration/native-c-abi.md`, `docs/PHASE5_ENGINEERING_REPORT.md` | **Documentation reconciliation & final engineering report:** Reconcile outdated text-only / deferred-batching claims and publish full classified Phase V report. |

---

## 2. Execution Order

1. **P0 Multi-Model Lifecycle, Synchronization & Memory Budgets** (`V-P0-01`..`V-P0-04`) + deterministic barrier concurrency tests.
2. **P0 Secure Model Acquisition** (`V-P0-05`) — transactional directory-level atomic publish, full parent-path symlink check, DNS-resolved SSRF check, strict SHA-256/size validation, checked arithmetic, and regression tests.
3. **P0/P1 MLX Vision Parity & IPC Bounds** (`V-P0-06`) — align media/IPC limits, enforce context limit/stop sequences/repetition penalty/deadline/toolCall handling in `WorkerMain.swift`, reject unsupported guided-JSON on VLM explicitly, rebuild Swift worker.
4. **P1 Continuous Batching, Speculative Decoding & Ollama `keep_alive`** (`V-P1-01`..`V-P1-03`) + targeted regression tests.
5. **P1 Native C ABI v3 & Go/CGO Multi-Model Integration** (`V-P1-04`) + real C11 & Go/CGO 10-step tests without HTTP server.
6. **Sanitizers (ASan/UBSan + TSan), Full CTest, Documentation Reconciliation & Phase V Report** (`V-P1-05`, `V-P2-01`).
