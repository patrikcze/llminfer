# Core tests: ZERO dependency on HTTP, HTTPS, cpp-httplib, OpenSSL, or API protocol adapters.
add_executable(llminfer_core_tests
    unit/test_core.cpp
    unit/test_templates_and_tools.cpp
    integration/test_runtime_integration.cpp
    integration/test_mlx_integration.cpp
)

target_link_libraries(llminfer_core_tests
    PRIVATE
        llminfer_core
        Catch2::Catch2WithMain
)

if(MSVC)
    target_compile_options(llminfer_core_tests PRIVATE /W4 /utf-8)
else()
    target_compile_options(llminfer_core_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(Catch)
catch_discover_tests(llminfer_core_tests)

# REST / HTTPS Server tests (only built when LLMINFER_BUILD_SERVER=ON)
if(LLMINFER_BUILD_SERVER)
    add_executable(llminfer_server_tests
        integration/test_api_server.cpp
    )
    target_link_libraries(llminfer_server_tests
        PRIVATE
            llminfer_server
            Catch2::Catch2WithMain
    )
    if(MSVC)
        target_compile_options(llminfer_server_tests PRIVATE /W4 /utf-8)
    else()
        target_compile_options(llminfer_server_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    catch_discover_tests(llminfer_server_tests)
endif()

# Pure C ABI test (only built when LLMINFER_BUILD_C_API=ON)
if(LLMINFER_BUILD_C_API AND TARGET llminfer_c AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/c_api/test_c_api.c")
    add_executable(llminfer_c_api_test
        c_api/test_c_api.c
    )
    target_link_libraries(llminfer_c_api_test PRIVATE llminfer_c)
    if(NOT MSVC)
        target_compile_options(llminfer_c_api_test PRIVATE -Wall -Wextra -Wpedantic -std=c11)
    endif()
    add_test(NAME llminfer_c_api_smoke COMMAND llminfer_c_api_test)
endif()
