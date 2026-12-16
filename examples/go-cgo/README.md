# LLMinfer Go/CGO Embedding Example (Experimental C ABI)

Demonstrates embedding `libllminfer` directly into a Go application (such as `llmtui`) with **zero HTTP server**, **zero Python**, live token streaming through `cgo.Handle`, cooperative cancellation, and recovery.

## Build `libllminfer` (Core-Only + Experimental C ABI)

```bash
cmake --preset macos-arm64-core-only-release
cmake --build --preset macos-arm64-core-only-release -j
```

## Run the Go/CGO Example

```bash
cd examples/go-cgo
CGO_LDFLAGS="-L../../build/macos-arm64-core-only-release -lllminfer -Wl,-rpath,../../build/macos-arm64-core-only-release" \
  go run . -model /path/to/model.gguf -prompt "Praha je" -raw
```
