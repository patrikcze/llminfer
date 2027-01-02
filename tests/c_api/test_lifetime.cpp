#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <barrier>
#include <thread>
#include <vector>

#include "llminfer/c_api.h"

TEST_CASE("Concurrent C ABI admission and runtime destruction", "[c_api][lifetime]") {
    for (int round = 0; round < 20; ++round) {
        llminfer_runtime_t* rt = nullptr;
        REQUIRE(llminfer_runtime_create(nullptr, &rt, nullptr) == LLMINFER_STATUS_OK);
        std::barrier start(5);
        std::atomic<bool> failed{false};
        std::vector<std::jthread> workers;
        for (int i = 0; i < 4; ++i) {
            workers.emplace_back([&] {
                char* json = nullptr;
                llminfer_error_t* err = nullptr;
                start.arrive_and_wait();
                auto status = llminfer_models_list_json(rt, &json, &err);
                if (status == LLMINFER_STATUS_OK) {
                    if (!json || err) failed = true;
                } else if (status != LLMINFER_STATUS_INVALID_ARGUMENT || !err || json) {
                    failed = true;
                }
                llminfer_string_free(json);
                llminfer_error_free(err);
            });
        }
        start.arrive_and_wait();
        llminfer_runtime_destroy(rt);
        workers.clear();
        REQUIRE_FALSE(failed.load());
    }
}
