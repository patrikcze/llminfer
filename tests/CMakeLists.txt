add_executable(llminfer_tests
    unit/test_core.cpp
    unit/test_templates_and_tools.cpp
    integration/test_runtime_integration.cpp
    integration/test_api_server.cpp
    integration/test_mlx_integration.cpp
)

target_link_libraries(llminfer_tests
    PRIVATE
        llminfer_core
        Catch2::Catch2WithMain
)

if(MSVC)
    target_compile_options(llminfer_tests PRIVATE /W4 /utf-8)
else()
    target_compile_options(llminfer_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(Catch)
catch_discover_tests(llminfer_tests)
