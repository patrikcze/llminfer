# Security Policy

## Secure-by-Default Posture

`llminfer` enforces the following controls by default:

1. **Loopback-Only Default Listener**: `127.0.0.1:8080`. Never binds to `0.0.0.0` or `::` by default.
2. **Fail-Closed Remote Binding**: Startup fails if configured to listen on a non-loopback interface without authentication or without TLS (unless explicitly opted into `server.allow_cleartext_behind_trusted_proxy = true` with a non-empty `server.trusted_proxies` allowlist).
3. **TLS 1.2 Minimum (TLS 1.3 Preferred)**: Uses OpenSSL 3 with `SSL_CTX_set_min_proto_version(TLS1_2_VERSION)` and compression disabled.
4. **Constant-Time Secret Comparison**: Bearer tokens and `x-api-key` headers are validated using OpenSSL `CRYPTO_memcmp`. Keys must be >= 16 characters and are loaded from key files or environment variables—never passed on command lines.
5. **No Arbitrary Filesystem Access via API**: Remote API clients cannot pass filesystem paths in the `model` field (`security.allow_model_path_in_api = false` by default).
6. **Zero Autonomous Tool Execution**: The runtime parses and returns model-generated tool calls but NEVER executes shell commands, filesystem operations, or network calls.
7. **Log Redaction & Privacy**: Prompts are not logged by default (`runtime.log_prompts = false`). Registered API keys, `Authorization`, and `x-api-key` headers are redacted before log emission.
8. **Offline Operation**: Zero telemetry, zero automatic model downloads, zero execution of Python code from model repositories.

## Trusted Computing Base (TCB) Notice

Native model parsers (`llama.cpp` GGUF loader, `mlx-swift` safetensors loader), tokenizers, OpenSSL, and OS/vendor GPU drivers (Apple Metal, NVIDIA CUDA, Vulkan) form part of the trusted computing base. Only load model weights from trusted sources. Process isolation of `llminfer-mlx-worker` improves fault containment and memory lifecycle management, but is **not** a complete OS security sandbox.

## Reporting Vulnerabilities

Please report suspected security vulnerabilities privately to the project maintainers rather than opening a public issue. Include reproduction steps, affected version, platform, and impact assessment.
