#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "llminfer/error.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct MediaLimits {
    size_t max_images_per_request = 4;
    size_t max_encoded_image_bytes = 10U * 1024U * 1024U; // 10 MiB decoded bytes per image
    size_t max_total_media_bytes = 20U * 1024U * 1024U;   // 20 MiB total (~26.7 MiB base64, fits inside 32 MiB IPC frame)
    uint32_t max_image_width = 4096;
    uint32_t max_image_height = 4096;
    uint64_t max_image_pixels = 16ULL * 1024ULL * 1024ULL; // 16 MP decompression-bomb guard
};

// Pure C++20 base64 decode with strict character & output-size validation.
Result<std::vector<uint8_t>> decode_base64_bounded(std::string_view encoded, size_t max_decoded_bytes);

// Pure C++20 base64 encode (used for MLX IPC image transport).
std::string encode_base64(const uint8_t* data, size_t len);

// Validates raw image bytes (PNG/JPEG/GIF/WebP magic bytes, dimensions, pixel count, media_type match)
// and computes a deterministic content fingerprint.
Result<std::shared_ptr<const ImagePayload>> validate_image_bytes(
    std::vector<uint8_t> bytes,
    const std::string& declared_media_type = {},
    const std::string& detail = "auto",
    const MediaLimits& limits = {});

// Parses and validates a base64 data URI ("data:image/png;base64,...") or raw base64 + media_type.
Result<std::shared_ptr<const ImagePayload>> parse_image_data_uri(
    std::string_view data_uri,
    const std::string& detail = "auto",
    const MediaLimits& limits = {});

Result<std::shared_ptr<const ImagePayload>> parse_image_base64(
    std::string_view b64_data,
    const std::string& media_type,
    const std::string& detail = "auto",
    const MediaLimits& limits = {});

// Loads and validates a local image file (for CLI --image only; never for REST API clients).
Result<std::shared_ptr<const ImagePayload>> load_local_image_file(
    const std::string& file_path,
    const MediaLimits& limits = {});

// Validates whether a remote image URL is safe against SSRF (HTTPS-only, rejects loopback,
// private, link-local, metadata, and non-public IPv4/IPv6 addresses).
Result<void> validate_remote_image_url(std::string_view url);

// Checks total image count and aggregate byte budget across all messages in a request.
Result<std::vector<std::shared_ptr<const ImagePayload>>> collect_and_validate_request_images(
    const std::vector<Message>& messages,
    const MediaLimits& limits = {});

} // namespace llminfer
