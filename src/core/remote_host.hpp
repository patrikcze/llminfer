#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "llminfer/error.hpp"

namespace llminfer::detail {

struct RemoteHost {
    std::string name;
    uint16_t port;
};

// Parse the exact authority used by both URL validation and HTTP transport.
Result<RemoteHost> parse_remote_host(std::string_view authority, uint16_t default_port);
bool is_public_host(const std::string& host);

} // namespace llminfer::detail
