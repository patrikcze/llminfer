#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "llminfer/error.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct PulledFileRecord {
    std::string filename;
    std::string local_path;
    uint64_t size_bytes = 0;
    std::string sha256;
    std::string expected_sha256;
    std::string verification_source; // "user_sha256" | "upstream_lfs_sha256" | "computed_local_only"
    bool verified = false;
};

struct PullOptions {
    std::string source;               // e.g. "hf://org/repo" or "hf://org/repo@rev" or "https://..."
    std::string destination_dir;      // base models directory
    std::string revision = "main";    // branch/tag/commit; resolved to immutable commit SHA for HF
    std::string file_filter;          // exact filename or substring filter (e.g. "Q4_K_M.gguf")
    std::string expected_sha256;      // optional user-pinned SHA-256 (required for single-file --strict)
    std::string auth_token;           // optional HF_TOKEN (never forwarded across cross-host redirects)
    std::string hf_base_url = "https://huggingface.co"; // overridable for local test fixtures
    bool strict = false;              // require trusted expected SHA-256 for every downloaded file
    bool allow_insecure_loopback = false; // ONLY for local loopback test servers
    uint32_t timeout_seconds = 300;
    CancelToken cancel;
    uint64_t max_download_bytes = 100ULL << 30; // aggregate limit per pull, 100 GiB
    bool trust_upstream_lfs = false; // allow HF LFS digests in strict mode
};

struct PullProgress {
    std::string filename;
    uint64_t downloaded_bytes = 0;
    uint64_t total_bytes = 0;
    size_t file_index = 0;
    size_t total_files = 0;
};

using PullProgressCallback = std::function<void(const PullProgress&)>;

struct PullResult {
    std::string source;
    std::string repo_id;
    std::string resolved_revision;
    std::string model_dir;
    std::string manifest_path;
    std::vector<PulledFileRecord> files;
};

struct VerifyResult {
    std::string manifest_path;
    std::string model_dir;
    std::string resolved_revision;
    size_t files_checked = 0;
    size_t files_verified = 0;
    std::vector<PulledFileRecord> files;
};

// Pure path-safety validator: rejects traversal (".."), absolute paths, backslashes,
// drive prefixes, NUL/control characters, and empty components.
Result<void> validate_safe_relative_filename(const std::string& rel_path);

// Streaming SHA-256 hex digest of a local file (pure C++20, zero external process).
Result<std::string> compute_file_sha256_hex(const std::string& path);

// Explicit, opt-in model acquisition with immutable revision resolution,
// cross-host redirect credential stripping, SHA-256 verification, and atomic publish.
Result<PullResult> pull_model(
    const PullOptions& opts,
    const PullProgressCallback& on_progress = nullptr);

// Offline integrity verification of a pulled model directory or llminfer-manifest.json.
Result<VerifyResult> verify_model_manifest(const std::string& path_or_dir);

} // namespace llminfer
