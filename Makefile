# ==============================================================================
# llminfer — Beginner-Friendly Build, Test, and Release Makefile
# ==============================================================================
# You do NOT need to know C, C++, or CMake to use this file.
# Just run `make` (or `make help`) to see all available commands.
#
# Quick start on macOS (Apple Silicon):
#   make build       # Compile llminfer + native Swift MLX worker
#   make test        # Run all automated tests
#   make release     # Build, test, and package self-contained dist/*.tar.gz
#
# Quick start on Windows x86_64 (in PowerShell or Git Bash with VS Build Tools):
#   make build-windows                 # CPU-only self-contained llminfer.exe
#   make build-windows WIN_GPU=cuda    # NVIDIA CUDA GPU build
#   make build-windows WIN_GPU=vulkan  # Vulkan GPU build (AMD/Intel/NVIDIA)
#   make release-windows               # Build, test, and package dist/*.zip
# ==============================================================================

SHELL := /bin/bash
export PATH := /opt/homebrew/bin:/usr/local/bin:$(PATH)

APP_NAME    := llminfer
VERSION     := 0.1.0
JOBS        ?= $(shell sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)

# Windows GPU backend selector: cpu | cuda | vulkan
WIN_GPU     ?= cpu

# Detect host operating system
UNAME_S     := $(shell uname -s 2>/dev/null || echo Windows)
ifeq ($(UNAME_S),Darwin)
    HOST_OS := macos
    DEFAULT_PRESET := macos-arm64-mlx-release
    BIN_PATH := build/$(DEFAULT_PRESET)/llminfer
else ifneq (,$(findstring MINGW,$(UNAME_S))$(findstring MSYS,$(UNAME_S))$(findstring CYGWIN,$(UNAME_S))$(findstring Windows,$(UNAME_S)))
    HOST_OS := windows
    DEFAULT_PRESET := windows-x64-$(WIN_GPU)-release
    BIN_PATH := build/$(DEFAULT_PRESET)/llminfer.exe
else
    HOST_OS := linux
    DEFAULT_PRESET := linux-x64-cpu-release
    BIN_PATH := build/$(DEFAULT_PRESET)/llminfer
endif

.DEFAULT_GOAL := help

.PHONY: help check-tools build compile build-macos build-macos-gguf build-mlx-worker \
        build-windows build-linux test test-sdk release release-macos release-windows \
        verify-self-contained doctor devices models clean clean-all

##@ Help
help: ## Show this help message with all available commands
	@echo ""
	@echo "  $(APP_NAME) v$(VERSION) — Build, Test & Release Helper (Detected OS: $(HOST_OS))"
	@echo "  =========================================================================="
	@awk 'BEGIN {FS = ":.*##"; printf "\n"} \
	     /^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2 } \
	     /^##@/ { printf "\n  \033[1m%s\033[0m\n", substr($$0, 5) }' $(MAKEFILE_LIST)
	@echo ""
	@echo "  Examples:"
	@echo "    make build                       # Compile for this machine ($(HOST_OS))"
	@echo "    make test                        # Run automated C++ tests"
	@echo "    make release                     # Build + Test + Package into dist/"
	@echo "    make build-macos-gguf            # Single-file macOS binary (GGUF only, no MLX)"
	@echo "    make build-windows WIN_GPU=cuda  # Windows x86_64 with NVIDIA CUDA (on Windows)"
	@echo ""

##@ Environment Check
check-tools: ## Verify required compilers and build tools are installed
	@echo "==> Checking build tools on $(HOST_OS)..."
	@command -v cmake >/dev/null 2>&1 || { echo "[MISSING] cmake (install: brew install cmake)"; exit 1; }
	@command -v ninja >/dev/null 2>&1 || { echo "[MISSING] ninja (install: brew install ninja)"; exit 1; }
	@echo "  [OK] cmake: $$(cmake --version | head -n 1)"
	@echo "  [OK] ninja: $$(ninja --version)"
ifeq ($(HOST_OS),macos)
	@command -v clang++ >/dev/null 2>&1 || { echo "[MISSING] Xcode Command Line Tools (install: xcode-select --install)"; exit 1; }
	@echo "  [OK] clang++: $$(clang++ --version | head -n 1)"
	@test -d /opt/homebrew/opt/openssl@3 -o -d /usr/local/opt/openssl@3 || { echo "[MISSING] openssl@3 (install: brew install openssl@3)"; exit 1; }
	@echo "  [OK] openssl@3 found"
	@command -v xcodebuild >/dev/null 2>&1 && echo "  [OK] xcodebuild available (native MLX worker supported)" || echo "  [WARN] xcodebuild not found (GGUF-only builds still work via 'make build-macos-gguf')"
endif

##@ Build & Compile
compile: build ## Alias for 'make build'

build: ## Auto-detect OS and compile llminfer (+ MLX worker on macOS)
ifeq ($(HOST_OS),macos)
	@$(MAKE) build-macos
else ifeq ($(HOST_OS),windows)
	@$(MAKE) build-windows WIN_GPU=$(WIN_GPU)
else
	@$(MAKE) build-linux
endif

build-macos: check-tools ## Build macOS ARM64 native app (Metal GGUF + native Swift MLX worker)
	@echo "==> [1/3] Configuring & compiling C++ core + llama.cpp (Metal + Static OpenSSL)..."
	cmake --preset macos-arm64-mlx-release
	cmake --build --preset macos-arm64-mlx-release -j $(JOBS)
	@$(MAKE) build-mlx-worker
	@echo "==> [3/3] Done! Binary ready at: build/macos-arm64-mlx-release/llminfer"

build-macos-gguf: check-tools ## Build single-file macOS ARM64 app (GGUF + Metal only, no Swift/MLX)
	@echo "==> Configuring & compiling single-file macOS GGUF binary..."
	cmake --preset macos-arm64-release
	cmake --build --preset macos-arm64-release -j $(JOBS)
	@echo "==> Done! Single self-contained executable: build/macos-arm64-release/llminfer"

build-mlx-worker: ## Build & stage the native Apple Silicon Swift MLX worker + Metal shaders
	@echo "==> [2/3] Building native Swift MLX worker + Metal shaders..."
	cd workers/mlx && xcodebuild -scheme llminfer-mlx-worker -configuration Release -destination 'platform=macOS' -derivedDataPath .build/xcode build
	mkdir -p build/macos-arm64-mlx-release
	cp -R workers/mlx/.build/xcode/Build/Products/Release/llminfer-mlx-worker \
	      workers/mlx/.build/xcode/Build/Products/Release/*.bundle \
	      build/macos-arm64-mlx-release/
	@echo "  [OK] Staged llminfer-mlx-worker and Metal shader bundles"

build-windows: ## Build Windows x86_64 app (WIN_GPU=cpu|cuda|vulkan; run on Windows or CI)
ifneq ($(HOST_OS),windows)
	@echo ""
	@echo "  [INFO] You are currently running on $(HOST_OS), not Windows."
	@echo "  Unlike Go, native C++ Windows x86_64 binaries (with MSVC / CUDA / Vulkan / OpenSSL)"
	@echo "  must be compiled natively on Windows or via the included GitHub Actions workflow."
	@echo ""
	@echo "  Option A — Build directly on a Windows 11 x64 machine (in PowerShell):"
	@echo "    1. Install Visual Studio Build Tools (C++ workload), CMake, Ninja, OpenSSL."
	@echo "    2. Run inside 'x64 Native Tools Command Prompt' or PowerShell:"
	@echo "         cmake --preset windows-x64-$(WIN_GPU)-release"
	@echo "         cmake --build --preset windows-x64-$(WIN_GPU)-release -j"
	@echo "         .\\scripts\\package_windows.ps1 -Gpu $(WIN_GPU)"
	@echo ""
	@echo "  Option B — Build automatically on GitHub Actions (zero Windows PC needed):"
	@echo "    Push a tag (e.g. git tag v$(VERSION) && git push origin v$(VERSION))"
	@echo "    and download 'llminfer-windows-x64' from GitHub Actions Artifacts!"
	@echo ""
	@exit 1
else
	@echo "==> Configuring & compiling Windows x86_64 (GPU=$(WIN_GPU))..."
	cmake --preset windows-x64-$(WIN_GPU)-release
	cmake --build --preset windows-x64-$(WIN_GPU)-release -j $(JOBS)
	@echo "==> Done! Binary ready at: build/windows-x64-$(WIN_GPU)-release/llminfer.exe"
endif

build-linux: check-tools ## Build Linux x64 app (GGUF CPU)
	cmake --preset linux-x64-cpu-release
	cmake --build --preset linux-x64-cpu-release -j $(JOBS)
	@echo "==> Done! Binary ready at: build/linux-x64-cpu-release/llminfer"

##@ Testing
test: ## Run all automated C++ unit, integration, GGUF, MLX, and HTTPS TLS tests
	@echo "==> Running Catch2 test suite (preset: $(DEFAULT_PRESET))..."
	ctest --preset $(DEFAULT_PRESET) --output-on-failure

test-sdk: ## Run live HTTPS OpenAI & Anthropic official Python SDK interoperability tests
	@echo "==> Running official OpenAI & Anthropic SDK tests over HTTPS..."
	python3 -m venv /tmp/llminfer-sdk-venv
	/tmp/llminfer-sdk-venv/bin/pip install -q openai anthropic httpx
	/tmp/llminfer-sdk-venv/bin/python3 tests/compatibility/test_sdk_interop.py
	rm -rf /tmp/llminfer-sdk-venv

verify-self-contained: ## Verify macOS binary has zero non-system/Homebrew dynamic library dependencies
ifeq ($(HOST_OS),macos)
	@echo "==> Verifying self-contained linking of $(BIN_PATH)..."
	@otool -L $(BIN_PATH)
	@if otool -L $(BIN_PATH) | grep -qE '/opt/homebrew|/usr/local'; then \
	    echo "[FAIL] Found external Homebrew/local dylib dependency!"; \
	    exit 1; \
	else \
	    echo "  [OK] Zero third-party dylibs — 100% self-contained native macOS binary!"; \
	fi
else
	@echo "Self-contained otool check applies to macOS."
endif

##@ Release Packaging
release: ## Full pipeline: Build -> Verify -> Test -> Package self-contained release in dist/
ifeq ($(HOST_OS),macos)
	@$(MAKE) release-macos
else ifeq ($(HOST_OS),windows)
	@$(MAKE) release-windows WIN_GPU=$(WIN_GPU)
else
	@echo "==> Building, testing, and packaging Linux release..."
	@$(MAKE) build-linux
	@$(MAKE) test
	mkdir -p dist/llminfer-$(VERSION)-linux-x64/bin dist/llminfer-$(VERSION)-linux-x64/configs
	cp build/linux-x64-cpu-release/llminfer dist/llminfer-$(VERSION)-linux-x64/bin/
	cp LICENSE THIRD_PARTY_NOTICES.md README.md dist/llminfer-$(VERSION)-linux-x64/
	cp configs/*.toml dist/llminfer-$(VERSION)-linux-x64/configs/
	tar -C dist -czf dist/llminfer-$(VERSION)-linux-x64.tar.gz llminfer-$(VERSION)-linux-x64
	python3 scripts/generate_sbom.py --output dist/llminfer-$(VERSION)-sbom.cdx.json
	cd dist && sha256sum llminfer-$(VERSION)-linux-x64.tar.gz llminfer-$(VERSION)-sbom.cdx.json > SHA256SUMS.txt
	@echo "==> Linux release created in dist/"
endif

release-macos: build-macos verify-self-contained test ## Build, verify, test, and create dist/llminfer-*-macos-arm64.tar.gz
	@echo "==> Creating macOS ARM64 release package + SBOM + SHA-256 checksums..."
	./scripts/package_macos.sh
	@echo ""
	@echo "==> RELEASE READY in dist/:"
	@ls -lh dist/

release-windows: build-windows test ## Build, test, and create dist/llminfer-*-windows-x64.zip (run on Windows)
	powershell -ExecutionPolicy Bypass -File scripts/package_windows.ps1 -Gpu $(WIN_GPU)

##@ Diagnostics & Cleanup
doctor: ## Run 'llminfer doctor --probe-mlx' on the compiled binary
	./$(BIN_PATH) doctor --probe-mlx

devices: ## List detected CPU and GPU inference devices
	./$(BIN_PATH) devices

models: ## List locally discovered GGUF and MLX models
	./$(BIN_PATH) models list

clean: ## Remove compiled objects and dist/ (keeps downloaded CMake dependencies for fast rebuilds)
	rm -rf dist
	@if [ -d build/$(DEFAULT_PRESET) ]; then cmake --build build/$(DEFAULT_PRESET) --target clean || true; fi
	@echo "Cleaned build objects and dist/ (dependency cache preserved)."

clean-all: ## Delete all build/, dist/, and Swift .build/ directories completely
	rm -rf build dist workers/mlx/.build
	@echo "Full clean complete."
