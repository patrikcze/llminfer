# Contributing to llminfer

## Engineering Standards

- **C++20** with `-Wall -Wextra -Wpedantic` (or `/W4` on MSVC); zero warnings in project targets.
- **No floating dependencies**: All external libraries must be pinned to verified tags/commits in `cmake/Dependencies.cmake`, `workers/mlx/Package.swift`, and `dependencies/deps.lock.json`.
- **No silent fallbacks**: Unsupported backend flags, API parameters, or model architectures must return explicit structured errors.
- **Tests required**: Every bug fix or feature must include Catch2 unit tests and, where applicable, real-model integration tests. Never disable failing tests or replace real inference tests with mocks.

## Dependency Update Strategy

1. Review upstream release notes and security advisories for the target dependency.
2. Update the pinned commit in `cmake/Dependencies.cmake` (or `workers/mlx/Package.swift`) and `dependencies/deps.lock.json`.
3. Update `THIRD_PARTY_NOTICES.md` if version or license metadata changed.
4. Run full CTest suite (`ctest --preset ...`), ASan/UBSan debug tests, and real GGUF/MLX model compatibility tests.
5. Regenerate CycloneDX SBOM (`python3 scripts/generate_sbom.py`).
