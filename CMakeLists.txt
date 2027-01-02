cmake_minimum_required(VERSION 3.25)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" LLMINFER_VERSION_RAW)
string(STRIP "${LLMINFER_VERSION_RAW}" LLMINFER_VERSION)

project(llminfer
    VERSION ${LLMINFER_VERSION}
    DESCRIPTION "Native Cross-Platform LLM Inference Runtime"
    LANGUAGES C CXX
)

set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_SHARED_LIBS "Build dependencies as shared libraries" OFF)
option(LLMINFER_ENABLE_MLX "Enable native Apple Silicon MLX backend worker integration" OFF)
option(LLMINFER_ENABLE_TLS "Enable OpenSSL TLS 1.2/1.3 support for HTTPS server" ON)
option(LLMINFER_BUILD_SERVER "Build embedded HTTP/HTTPS REST server and OpenAI/Anthropic protocol adapters" ON)
option(LLMINFER_BUILD_CLI "Build native CLI / REPL executable" ON)
option(LLMINFER_BUILD_C_API "Build experimental versioned native C ABI library (libllminfer)" OFF)
option(LLMINFER_BUILD_TESTS "Build automated unit and integration tests" ON)
option(LLMINFER_ENABLE_SANITIZERS "Enable ASan/UBSan in debug builds" OFF)

if(LLMINFER_ENABLE_MLX AND NOT APPLE)
    message(WARNING "LLMINFER_ENABLE_MLX is only supported on Apple Silicon macOS; disabling MLX.")
    set(LLMINFER_ENABLE_MLX OFF)
endif()

if(NOT LLMINFER_BUILD_SERVER)
    set(LLMINFER_ENABLE_TLS OFF)
endif()

# Ensure static libraries are position-independent when building shared C ABI library
if(LLMINFER_BUILD_C_API)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# Fetch/configure upstream dependencies before requiring C++20 globally so llama.cpp
# builds under its upstream C++17 standard (avoids MSVC C++20 char8_t literal errors).
include(cmake/Dependencies.cmake)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

function(llminfer_apply_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /utf-8)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(LLMINFER_ENABLE_SANITIZERS AND NOT MSVC)
        target_compile_options(${target_name} PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${target_name} PUBLIC -fsanitize=address,undefined)
    endif()
endfunction()

# ==============================================================================
# 1. llminfer_core — Transport-independent native inference runtime
#    ZERO dependency on HTTP, HTTPS, OpenSSL, cpp-httplib, OpenAI, or Anthropic.
# ==============================================================================
add_library(llminfer_core STATIC
    src/core/utf8.cpp
    src/core/media.cpp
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
        llama
)
if(TARGET mtmd)
    target_link_libraries(llminfer_core PUBLIC mtmd)
    target_compile_definitions(llminfer_core PUBLIC LLMINFER_ENABLE_MTMD=1)
else()
    target_compile_definitions(llminfer_core PUBLIC LLMINFER_ENABLE_MTMD=0)
endif()

target_compile_definitions(llminfer_core PUBLIC
    LLMINFER_VERSION_STR="${PROJECT_VERSION}"
)

if(LLMINFER_ENABLE_MLX)
    target_compile_definitions(llminfer_core PUBLIC LLMINFER_ENABLE_MLX=1)
else()
    target_compile_definitions(llminfer_core PUBLIC LLMINFER_ENABLE_MLX=0)
endif()

if(LLMINFER_ENABLE_TLS)
    target_compile_definitions(llminfer_core PUBLIC LLMINFER_ENABLE_TLS=1)
else()
    target_compile_definitions(llminfer_core PUBLIC LLMINFER_ENABLE_TLS=0)
endif()

if(WIN32)
    target_compile_definitions(llminfer_core PUBLIC
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
    )
    target_link_libraries(llminfer_core PUBLIC psapi ws2_32 advapi32)
endif()

llminfer_apply_warnings(llminfer_core)

# ==============================================================================
# 2. llminfer_api & llminfer_server — Protocol adapters + HTTP/HTTPS/SSE transport
#    Optional: disabled cleanly with -DLLMINFER_BUILD_SERVER=OFF
# ==============================================================================
if(LLMINFER_BUILD_SERVER)
    add_library(llminfer_api STATIC
        src/api/openai/openai_adapter.cpp
        src/api/anthropic/anthropic_adapter.cpp
        src/api/ollama/ollama_adapter.cpp
    )
    target_include_directories(llminfer_api
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(llminfer_api PUBLIC llminfer_core)
    llminfer_apply_warnings(llminfer_api)

    add_library(llminfer_server STATIC
        src/api/server.cpp
        src/models/model_downloader.cpp
    )
    target_include_directories(llminfer_server
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(llminfer_server
        PUBLIC
            llminfer_api
            httplib::httplib
    )
    target_compile_definitions(llminfer_server PUBLIC LLMINFER_ENABLE_SERVER=1)

    if(LLMINFER_ENABLE_TLS)
        target_compile_definitions(llminfer_server PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT=1)
        target_link_libraries(llminfer_server PUBLIC OpenSSL::SSL OpenSSL::Crypto)
        if(APPLE)
            target_link_libraries(llminfer_server PUBLIC "-framework Security")
        endif()
    endif()
    if(WIN32)
        target_link_libraries(llminfer_server PUBLIC ws2_32 crypt32)
    endif()
    llminfer_apply_warnings(llminfer_server)
endif()

# ==============================================================================
# 3. Experimental Native C ABI (libllminfer) — Enabled with -DLLMINFER_BUILD_C_API=ON
# ==============================================================================
if(LLMINFER_BUILD_C_API AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/c_api/c_api.cpp")
    add_library(llminfer_c SHARED
        src/c_api/c_api.cpp
    )
    set_target_properties(llminfer_c PROPERTIES
        OUTPUT_NAME "llminfer"
        VERSION ${PROJECT_VERSION}
        SOVERSION 0
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_include_directories(llminfer_c PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(llminfer_c PRIVATE LLMINFER_C_API_BUILD=1)
    target_link_libraries(llminfer_c PRIVATE llminfer_core)
    llminfer_apply_warnings(llminfer_c)

    add_library(llminfer_c_static STATIC
        src/c_api/c_api.cpp
    )
    set_target_properties(llminfer_c_static PROPERTIES OUTPUT_NAME "llminfer_static")
    target_include_directories(llminfer_c_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(llminfer_c_static PUBLIC LLMINFER_C_API_STATIC=1)
    target_link_libraries(llminfer_c_static PUBLIC llminfer_core)
    llminfer_apply_warnings(llminfer_c_static)
endif()

# ==============================================================================
# 4. Native CLI Executable
# ==============================================================================
include(GNUInstallDirs)
if(LLMINFER_BUILD_CLI)
    add_executable(llminfer
        src/cli/main.cpp
    )
    target_link_libraries(llminfer PRIVATE llminfer_core CLI11::CLI11)
    if(LLMINFER_BUILD_SERVER)
        target_link_libraries(llminfer PRIVATE llminfer_server)
    else()
        target_compile_definitions(llminfer PRIVATE LLMINFER_ENABLE_SERVER=0)
    endif()
    llminfer_apply_warnings(llminfer)
    install(TARGETS llminfer RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# ==============================================================================
# 5. Automated Test Suite (Core tests have ZERO HTTP/server dependency)
# ==============================================================================
if(LLMINFER_BUILD_TESTS)
    enable_testing()
    include(CTest)
    add_subdirectory(tests)
endif()
