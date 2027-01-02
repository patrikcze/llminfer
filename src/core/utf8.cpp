#include "llminfer/utf8.hpp"

#include <cstdint>

namespace llminfer {

namespace {

// Returns expected UTF-8 sequence length from lead byte, or 0 if invalid lead byte.
size_t utf8_seq_len(unsigned char c) noexcept {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return (c >= 0xC2) ? 2 : 0; // reject overlong C0/C1
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return (c <= 0xF4) ? 4 : 0; // reject > U+10FFFF
    return 0;
}

bool is_continuation(unsigned char c) noexcept {
    return (c & 0xC0) == 0x80;
}

bool is_valid_sequence(const unsigned char* s, size_t len) noexcept {
    if (len == 1) return s[0] < 0x80;
    if (len == 2) {
        return s[0] >= 0xC2 && s[0] <= 0xDF && is_continuation(s[1]);
    }
    if (len == 3) {
        if (!is_continuation(s[1]) || !is_continuation(s[2])) return false;
        if (s[0] == 0xE0 && s[1] < 0xA0) return false; // overlong
        if (s[0] == 0xED && s[1] >= 0xA0) return false; // UTF-16 surrogates U+D800..U+DFFF
        return true;
    }
    if (len == 4) {
        if (!is_continuation(s[1]) || !is_continuation(s[2]) || !is_continuation(s[3])) return false;
        if (s[0] == 0xF0 && s[1] < 0x90) return false; // overlong
        if (s[0] == 0xF4 && s[1] > 0x8F) return false; // > U+10FFFF
        return true;
    }
    return false;
}

constexpr std::string_view kReplacement = "\xEF\xBF\xBD"; // U+FFFD

} // namespace

std::string StreamingUtf8Decoder::push(std::string_view bytes) {
    if (bytes.empty()) return {};
    pending_.append(bytes.data(), bytes.size());

    std::string out;
    out.reserve(pending_.size());

    size_t i = 0;
    const size_t n = pending_.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(pending_[i]);
        const size_t expected = utf8_seq_len(c);
        if (expected == 0) {
            out.append(kReplacement);
            ++i;
            continue;
        }
        if (i + expected > n) {
            // Check whether existing continuation bytes so far are valid; if not, fail fast.
            bool valid_prefix = true;
            for (size_t j = 1; i + j < n; ++j) {
                const auto cc = static_cast<unsigned char>(pending_[i + j]);
                if (!is_continuation(cc)) {
                    valid_prefix = false;
                    break;
                }
                if (j == 1) {
                    if (expected == 3 && c == 0xE0 && cc < 0xA0) valid_prefix = false;
                    if (expected == 3 && c == 0xED && cc >= 0xA0) valid_prefix = false;
                    if (expected == 4 && c == 0xF0 && cc < 0x90) valid_prefix = false;
                    if (expected == 4 && c == 0xF4 && cc > 0x8F) valid_prefix = false;
                }
            }
            if (!valid_prefix) {
                out.append(kReplacement);
                ++i;
                continue;
            }
            break; // wait for more bytes
        }

        const auto* seq = reinterpret_cast<const unsigned char*>(pending_.data() + i);
        if (is_valid_sequence(seq, expected)) {
            out.append(pending_.data() + i, expected);
            i += expected;
        } else {
            out.append(kReplacement);
            ++i;
        }
    }

    if (i > 0) {
        pending_.erase(0, i);
    }
    return out;
}

std::string StreamingUtf8Decoder::flush() {
    if (pending_.empty()) return {};
    std::string out;
    // Any remaining buffered bytes are incomplete -> emit replacement character(s).
    out.append(kReplacement);
    pending_.clear();
    return out;
}

size_t streamable_utf8_prefix(std::string_view text, size_t max_stop_len) noexcept {
    if (max_stop_len <= 1) return text.size();
    if (text.size() < max_stop_len) return 0;
    size_t length = text.size() - (max_stop_len - 1);
    while (length && (static_cast<unsigned char>(text[length]) & 0xC0U) == 0x80U) --length;
    return length;
}

bool is_valid_utf8(std::string_view text) noexcept {
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(text[i]);
        const size_t expected = utf8_seq_len(c);
        if (expected == 0 || i + expected > n) return false;
        const auto* seq = reinterpret_cast<const unsigned char*>(text.data() + i);
        if (!is_valid_sequence(seq, expected)) return false;
        i += expected;
    }
    return true;
}

std::string sanitize_for_terminal(std::string_view text) {
    std::string out;
    out.reserve(text.size());

    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c == 0x1B) { // ESC
            ++i;
            if (i >= n) break;
            const auto next = static_cast<unsigned char>(text[i]);
            if (next == '[') {
                // CSI sequence: ESC [ params intermediates final(0x40..0x7E)
                ++i;
                while (i < n) {
                    const auto ch = static_cast<unsigned char>(text[i]);
                    ++i;
                    if (ch >= 0x40 && ch <= 0x7E) break;
                }
            } else if (next == ']') {
                // OSC sequence: terminated by BEL (0x07) or ST (ESC \)
                ++i;
                while (i < n) {
                    const auto ch = static_cast<unsigned char>(text[i]);
                    if (ch == 0x07) {
                        ++i;
                        break;
                    }
                    if (ch == 0x1B && i + 1 < n && text[i + 1] == '\\') {
                        i += 2;
                        break;
                    }
                    ++i;
                }
            } else if (next == 'P' || next == '_' || next == '^') {
                // DCS / APC / PM terminated by ST (ESC \)
                ++i;
                while (i < n) {
                    if (text[i] == 0x1B && i + 1 < n && text[i + 1] == '\\') {
                        i += 2;
                        break;
                    }
                    ++i;
                }
            } else {
                // 2-byte ESC sequence
                ++i;
            }
            continue;
        }
        // Strip C1 control sequences (0x9B CSI etc.) if passed raw, and C0 controls except newlines, CRLF and tabs
        if (c < 0x20) {
            if (c == '\n' || c == '\t' || (c == '\r' && i + 1 < n && text[i + 1] == '\n')) {
                out.push_back(static_cast<char>(c));
            }
            ++i;
            continue;
        }
        if (c == 0x7F) { // DEL
            ++i;
            continue;
        }
        // Strip UTF-8 encoded C1 controls (U+0080..U+009F => C2 80..9F)
        if (c == 0xC2 && i + 1 < n) {
            const auto c2 = static_cast<unsigned char>(text[i + 1]);
            if (c2 >= 0x80 && c2 <= 0x9F) {
                i += 2;
                continue;
            }
        }
        const auto length = utf8_seq_len(c);
        if (!length || length > n - i ||
            !is_valid_sequence(reinterpret_cast<const unsigned char*>(text.data() + i), length)) {
            ++i;
            continue;
        }
        out.append(text.substr(i, length));
        i += length;
    }
    return out;
}

} // namespace llminfer
