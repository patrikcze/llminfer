#pragma once

#include <string_view>

#ifndef LLMINFER_VERSION_STR
#define LLMINFER_VERSION_STR "0.1.0"
#endif

namespace llminfer {

inline constexpr std::string_view kAppName = "llminfer";
inline constexpr std::string_view kAppVersion = LLMINFER_VERSION_STR;
inline constexpr int kMlxIpcProtocolVersion = 1;

#if defined(LLMINFER_ENABLE_MLX) && LLMINFER_ENABLE_MLX
inline constexpr bool kHasMlxSupport = true;
#else
inline constexpr bool kHasMlxSupport = false;
#endif

#if defined(LLMINFER_ENABLE_TLS) && LLMINFER_ENABLE_TLS
inline constexpr bool kHasTlsSupport = true;
#else
inline constexpr bool kHasTlsSupport = false;
#endif

} // namespace llminfer
