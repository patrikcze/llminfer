include(FetchContent)

option(LLMINFER_USE_SYSTEM_LLAMA "Use preinstalled system llama.cpp instead of FetchContent" OFF)

# Pinned immutable commits matching dependencies/deps.lock.json
set(LLMINFER_LLAMA_COMMIT      "731c011799cf4944c5655e333ff055c5b6a29902") # v1.1.1
set(LLMINFER_CLI11_COMMIT      "919ce47dad39520a6e9a695d3e2d222c6920a445") # v2.7.2
set(LLMINFER_JSON_COMMIT       "65ee68451d8eb2b5f3a30b410476ab83deb3289b") # v3.12.0
set(LLMINFER_SPDLOG_COMMIT     "79524ddd08a4ec981b7fea76afd08ee05f83755d") # v1.17.0
set(LLMINFER_TOMLPP_COMMIT     "efd80e03356af65c7d4e61c56ffb326b34f8d0f4") # v3.5.1
set(LLMINFER_HTTPLIB_COMMIT    "82d0e2ba0960a0dca6c419d5ca532247c0ce5c07") # v0.71.0
set(LLMINFER_CATCH2_COMMIT     "5010924c4d8e912e64fd64a11819eecacf572c06") # v3.16.1

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# 1. CLI11 (only when building CLI)
if(LLMINFER_BUILD_CLI)
    FetchContent_Declare(
        cli11
        URL "https://github.com/CLIUtils/CLI11/archive/${LLMINFER_CLI11_COMMIT}.tar.gz"
        URL_HASH SHA256=3095f7b84c0d3944675f5efc2915bfea373cfb3774b08819b79ef04092e18aae
    )
    set(CLI11_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CLI11_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(CLI11_BUILD_DOCS OFF CACHE BOOL "" FORCE)
endif()

# 2. nlohmann/json
FetchContent_Declare(
    nlohmann_json
    URL "https://github.com/nlohmann/json/archive/${LLMINFER_JSON_COMMIT}.tar.gz"
    URL_HASH SHA256=13ef31d691947940a08909f8e0772f1d7d68e5da1678ee812a49c4bb0c996b2f
)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)

# 3. spdlog
FetchContent_Declare(
    spdlog
    URL "https://github.com/gabime/spdlog/archive/${LLMINFER_SPDLOG_COMMIT}.tar.gz"
    URL_HASH SHA256=c6dee844e35a54cc80e3ab76aae2310763e0b49c7397549dfa4d4657d9737138
)
set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SPDLOG_INSTALL OFF CACHE BOOL "" FORCE)

# 4. toml++
FetchContent_Declare(
    tomlplusplus
    URL "https://github.com/marzer/tomlplusplus/archive/${LLMINFER_TOMLPP_COMMIT}.tar.gz"
    URL_HASH SHA256=036275301932ec0991885c59d38e8850a119a219b9dc543101432bbcc1f21207
)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)

# 5. cpp-httplib (only when building HTTP/HTTPS server)
if(LLMINFER_BUILD_SERVER)
    FetchContent_Declare(
        httplib
        URL "https://github.com/yhirose/cpp-httplib/archive/${LLMINFER_HTTPLIB_COMMIT}.tar.gz"
        URL_HASH SHA256=499f8e0bc1d1fd5c384d80ffc7872371e6c2ccb34ad7a80dbcae14796c9fedb8
    )
    set(HTTPLIB_COMPILE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_INSTALL OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
endif()

set(_LLMINFER_FETCH_DEPS nlohmann_json spdlog tomlplusplus)
if(LLMINFER_BUILD_CLI)
    list(APPEND _LLMINFER_FETCH_DEPS cli11)
endif()
if(LLMINFER_BUILD_SERVER)
    list(APPEND _LLMINFER_FETCH_DEPS httplib)
endif()
FetchContent_MakeAvailable(${_LLMINFER_FETCH_DEPS})

# 6. llama.cpp
if(LLMINFER_USE_SYSTEM_LLAMA)
    find_package(llama REQUIRED)
    if(NOT TARGET llama::llama AND TARGET llama)
        add_library(llama::llama ALIAS llama)
    endif()
else()
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
    set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
    set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    if(APPLE)
        set(GGML_METAL ON CACHE BOOL "" FORCE)
        set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        llama_cpp
        URL "https://github.com/ggml-org/llama.cpp/archive/${LLMINFER_LLAMA_COMMIT}.tar.gz"
        URL_HASH SHA256=eb64f6f54e369c9b2faf067690c50a9b831a7f6ea108a608531ba7d3569406d2
    )
    FetchContent_MakeAvailable(llama_cpp)
endif()

# 7. OpenSSL (for HTTPS TLS 1.2/1.3 server transport; excluded from core-only builds)
if(LLMINFER_ENABLE_TLS AND LLMINFER_BUILD_SERVER)
    option(LLMINFER_STATIC_OPENSSL "Statically link OpenSSL for self-contained binaries (macOS)" ON)
    if(LLMINFER_STATIC_OPENSSL AND APPLE)
        set(OPENSSL_USE_STATIC_LIBS TRUE)
    endif()
    if(APPLE)
        if(EXISTS "/opt/homebrew/opt/openssl@3")
            list(PREPEND CMAKE_PREFIX_PATH "/opt/homebrew/opt/openssl@3")
        elseif(EXISTS "/usr/local/opt/openssl@3")
            list(PREPEND CMAKE_PREFIX_PATH "/usr/local/opt/openssl@3")
        endif()
    endif()
    find_package(OpenSSL 3.0 REQUIRED)
endif()

# 8. Catch2 (only when building tests)
if(LLMINFER_BUILD_TESTS)
    FetchContent_Declare(
        Catch2
        URL "https://github.com/catchorg/Catch2/archive/${LLMINFER_CATCH2_COMMIT}.tar.gz"
        URL_HASH SHA256=66e15ad3f8896fb1a4ef9a868b1de573be766f45c9495eb3c4ba4cc944ea4e22
    )
    set(CATCH_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
    set(CATCH_INSTALL_EXTRAS OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(Catch2)
endif()
