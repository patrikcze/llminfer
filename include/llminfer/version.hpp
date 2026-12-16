#pragma once

#include <string_view>

namespace llminfer {

inline constexpr std::string_view kAppName = "llminfer";
inline constexpr std::string_view kAppVersion = "0.1.0";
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
