cmake_minimum_required(VERSION 3.25)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" LLMINFER_VERSION_RAW)
string(STRIP "${LLMINFER_VERSION_RAW}" LLMINFER_VERSION)

project(llminfer
    VERSION ${LLMINFER_VERSION}
    DESCRIPTION "Native Cross-Platform LLM Inference Runtime"
    LANGUAGES C CXX
)

set(CMAKE_CXX_EXTENSIONS OFF)

option(LLMINFER_ENABLE_MLX "Enable native Apple Silicon MLX backend worker integration" OFF)
option(LLMINFER_ENABLE_TLS "Enable OpenSSL TLS 1.2/1.3 support for HTTPS server" ON)
option(LLMINFER_BUILD_TESTS "Build automated unit and integration tests" ON)
option(LLMINFER_ENABLE_SANITIZERS "Enable ASan/UBSan in debug builds" OFF)

if(LLMINFER_ENABLE_MLX AND NOT APPLE)
    message(WARNING "LLMINFER_ENABLE_MLX is only supported on Apple Silicon macOS; disabling MLX.")
    set(LLMINFER_ENABLE_MLX OFF)
endif()

# Fetch/configure upstream dependencies before requiring C++20 globally so llama.cpp
# builds under its upstream C++17 standard (avoids MSVC C++20 char8_t literal errors).
include(cmake/Dependencies.cmake)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Core runtime library (shared by CLI, REST API server, and tests)
add_library(llminfer_core STATIC
    src/core/utf8.cpp
    src/telemetry/logging.cpp
    src/config/config.cpp
    src/hardware/hardware.cpp
    src/security/security.cpp
    src/models/model_manager.cpp
    src/templates/chat_template.cpp
    src/tools/tool_parser.cpp
    src/runtime/context_manager.cpp
    src/scheduler/scheduler.cpp
    src/backends/gguf/gguf_backend.cpp
    src/backends/mlx/mlx_backend.cpp
    src/runtime/runtime.cpp
    src/api/openai/openai_adapter.cpp
    src/api/anthropic/anthropic_adapter.cpp
    src/api/server.cpp
)

target_include_directories(llminfer_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(llminfer_core
    PUBLIC
        nlohmann_json::nlohmann_json
        spdlog::spdlog
        tomlplusplus::tomlplusplus
        httplib::httplib
        llama
)

target_compile_definitions(llminfer_core PUBLIC
    LLMINFER_VERSION_STR="${PROJECT_VERSION}"
)

if(LLMINFER_ENABLE_TLS)
    target_compile_definitions(llminfer_core PUBLIC
        LLMINFER_ENABLE_TLS=1
        CPPHTTPLIB_OPENSSL_SUPPORT=1
    )
    target_link_libraries(llminfer_core PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    if(APPLE)
        target_link_libraries(llminfer_core PUBLIC "-framework Security")
    endif()
else()
    target_compile_definitions(llminfer_core PUBLIC LLMINFER_ENABLE_TLS=0)
endif()

if(LLMINFER_ENABLE_MLX)
    target_compile_definitions(llminfer_core PUBLIC LLMINFER_ENABLE_MLX=1)
else()
    target_compile_definitions(llminfer_core PUBLIC LLMINFER_ENABLE_MLX=0)
endif()

if(WIN32)
    target_compile_definitions(llminfer_core PUBLIC
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
    )
    target_link_libraries(llminfer_core PUBLIC ws2_32 crypt32 psapi)
endif()

if(MSVC)
    target_compile_options(llminfer_core PRIVATE /W4 /utf-8)
else()
    target_compile_options(llminfer_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(LLMINFER_ENABLE_SANITIZERS AND NOT MSVC)
    target_compile_options(llminfer_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(llminfer_core PUBLIC -fsanitize=address,undefined)
endif()

# Native CLI executable
add_executable(llminfer
    src/cli/main.cpp
)
target_link_libraries(llminfer PRIVATE llminfer_core CLI11::CLI11)
if(MSVC)
    target_compile_options(llminfer PRIVATE /W4 /utf-8)
else()
    target_compile_options(llminfer PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Install rules
include(GNUInstallDirs)
install(TARGETS llminfer RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Automated test suite
if(LLMINFER_BUILD_TESTS)
    enable_testing()
    include(CTest)
    add_subdirectory(tests)
endif()
