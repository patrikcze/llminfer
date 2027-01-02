#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace llminfer {

// Incrementally decodes byte chunks into valid UTF-8, buffering incomplete
// trailing multi-byte sequences until the remaining bytes arrive.
// Invalid byte sequences are replaced with U+FFFD rather than emitting malformed UTF-8.
class StreamingUtf8Decoder {
public:
    std::string push(std::string_view bytes);
    std::string flush();
    void reset() noexcept { pending_.clear(); }
    bool has_pending() const noexcept { return !pending_.empty(); }

private:
    std::string pending_;
};

// Prefix of decoded text safe to emit while retaining possible partial stop strings.
size_t streamable_utf8_prefix(std::string_view text, size_t max_stop_len) noexcept;

// Validates whether a string is strictly valid UTF-8.
bool is_valid_utf8(std::string_view text) noexcept;

// Sanitizes model-generated output for terminal display by stripping ANSI CSI/OSC/DCS
// escape sequences and dangerous control characters while preserving printable UTF-8,
// newlines (\n), carriage returns (\r), and tabs (\t).
std::string sanitize_for_terminal(std::string_view text);

} // namespace llminfer
