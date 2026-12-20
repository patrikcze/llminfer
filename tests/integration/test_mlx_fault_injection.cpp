#include <catch2/catch_test_macros.hpp>

#if defined(__APPLE__) && defined(LLMINFER_ENABLE_MLX) && LLMINFER_ENABLE_MLX

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "backends/mlx/mlx_backend.hpp"
#include "llminfer/backend.hpp"

namespace fs = std::filesystem;

namespace {

std::string mode_file_path() {
    const char* tmpdir = std::getenv("TMPDIR");
    std::string path = (tmpdir && *tmpdir) ? std::string(tmpdir) : "/tmp";
    if (!path.empty() && path.back() != '/') path.push_back('/');
    path += "llminfer_fake_mlx_mode.txt";
    return path;
}

void set_fault_mode(const std::string& mode) {
    std::ofstream ofs(mode_file_path(), std::ios::trunc);
    ofs << mode << "\n";
}

struct TempMlxModelDir {
    fs::path dir;
    TempMlxModelDir() {
        dir = fs::temp_directory_path() / "llminfer_fake_mlx_model_dir";
        fs::remove_all(dir);
        fs::create_directories(dir);
        std::ofstream(dir / "config.json") << R"({"model_type":"qwen2","hidden_size":64,"num_hidden_layers":2,"max_position_embeddings":1024})";
        std::ofstream(dir / "tokenizer.json") << R"({"version":"1.0","model":{"vocab":{"hello":0}}})";
        {
            std::ofstream st(dir / "model.safetensors", std::ios::binary);
            const std::string hdr = "{              }"; // 16 bytes -> total file size 24 >= 16
            const uint64_t hdr_len = hdr.size();
            st.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
            st.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        }
    }
    ~TempMlxModelDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::remove(mode_file_path(), ec);
    }
};

std::string fake_worker_path() {
#ifdef LLMINFER_FAKE_MLX_WORKER_PATH
    return LLMINFER_FAKE_MLX_WORKER_PATH;
#else
    return "";
#endif
}

} // namespace

TEST_CASE("MLX IPC fault injection: handshake, env isolation, partial frames, crash, hang, and recovery", "[mlx][ipc][fault]") {
    const std::string worker = fake_worker_path();
    REQUIRE(!worker.empty());
    REQUIRE(fs::exists(worker));

    TempMlxModelDir model_dir;

    SECTION("Environment isolation prevents LLMINFER_API_KEY leakage") {
        setenv("LLMINFER_API_KEY", "super-secret-phase3-sentinel", 1);
        set_fault_mode("env_check");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        auto lr = backend->load_model(model_dir.dir.string(), {});
        unsetenv("LLMINFER_API_KEY");
        REQUIRE(lr.ok());
        backend->shutdown();
    }

    SECTION("Rejects protocol version mismatch on hello_ack") {
        set_fault_mode("wrong_protocol");
        auto backend = llminfer::create_mlx_backend(worker);
        auto ir = backend->initialize();
        REQUIRE(!ir.ok());
        REQUIRE(ir.error().code == llminfer::ErrorCode::IpcError);
        backend->shutdown();
    }

    SECTION("Rejects missing request_id on hello_ack") {
        set_fault_mode("missing_req_id");
        auto backend = llminfer::create_mlx_backend(worker);
        auto ir = backend->initialize();
        REQUIRE(!ir.ok());
        REQUIRE(ir.error().code == llminfer::ErrorCode::IpcError);
        backend->shutdown();
    }

    SECTION("Rejects mismatched request_id on control RPC") {
        set_fault_mode("mismatch_req_id");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        auto lr = backend->load_model(model_dir.dir.string(), {});
        REQUIRE(!lr.ok());
        REQUIRE(lr.error().code == llminfer::ErrorCode::IpcError);
        backend->shutdown();
    }

    SECTION("Handles partial header EOF cleanly") {
        set_fault_mode("partial_header_then_eof");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        auto lr = backend->load_model(model_dir.dir.string(), {});
        REQUIRE(!lr.ok());
        REQUIRE(lr.error().code == llminfer::ErrorCode::WorkerCrashed);
        backend->shutdown();
    }

    SECTION("Handles partial payload EOF cleanly") {
        set_fault_mode("partial_payload_then_eof");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        auto lr = backend->load_model(model_dir.dir.string(), {});
        REQUIRE(!lr.ok());
        REQUIRE(lr.error().code == llminfer::ErrorCode::WorkerCrashed);
        backend->shutdown();
    }

    SECTION("Reassembles split header and payload across >100ms poll timeout slices") {
        set_fault_mode("split_frame_delay");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        auto lr = backend->load_model(model_dir.dir.string(), {});
        REQUIRE(lr.ok());
        auto sr = backend->create_session({});
        REQUIRE(sr.ok());
        llminfer::SamplingParams sp;
        sp.max_tokens = 8;
        llminfer::CancelToken cancel;
        auto gr = sr.value()->generate_prompt("hi", sp, cancel, nullptr, {});
        REQUIRE(gr.ok());
        REQUIRE(gr.value().text == "hi");
        backend->shutdown();
    }

    SECTION("Recovers cleanly after worker crash during generation") {
        set_fault_mode("crash_on_generate");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        auto lr = backend->load_model(model_dir.dir.string(), {});
        REQUIRE(lr.ok());
        auto sr = backend->create_session({});
        REQUIRE(sr.ok());

        llminfer::SamplingParams sp;
        sp.max_tokens = 8;
        llminfer::CancelToken cancel;
        auto gr = sr.value()->generate_prompt("hello", sp, cancel, nullptr, {});
        REQUIRE(!gr.ok());
        REQUIRE(gr.error().code == llminfer::ErrorCode::WorkerCrashed);
        REQUIRE(!sr.value()->is_healthy());

        // Recovery: switch worker back to healthy mode and reload without restarting process
        set_fault_mode("ok");
        auto lr2 = backend->load_model(model_dir.dir.string(), {});
        REQUIRE(lr2.ok());
        auto sr2 = backend->create_session({});
        REQUIRE(sr2.ok());
        auto gr2 = sr2.value()->generate_prompt("hello", sp, cancel, nullptr, {});
        REQUIRE(gr2.ok());
        REQUIRE(gr2.value().text == "hello");
        backend->shutdown();
    }

    SECTION("Terminates unresponsive hanging worker on deadline and recovers") {
        set_fault_mode("hang_on_generate");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        auto lr = backend->load_model(model_dir.dir.string(), {});
        REQUIRE(lr.ok());
        auto sr = backend->create_session({});
        REQUIRE(sr.ok());

        llminfer::SamplingParams sp;
        sp.max_tokens = 8;
        llminfer::CancelToken cancel;
        llminfer::SessionGenerateOptions gopts;
        gopts.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
        auto gr = sr.value()->generate_prompt("hello", sp, cancel, nullptr, gopts);
        REQUIRE(!gr.ok());
        REQUIRE(gr.error().code == llminfer::ErrorCode::InferenceTimeout);
        REQUIRE(!sr.value()->is_healthy());

        set_fault_mode("ok");
        auto lr2 = backend->load_model(model_dir.dir.string(), {});
        REQUIRE(lr2.ok());
        auto sr2 = backend->create_session({});
        REQUIRE(sr2.ok());
        auto gr2 = sr2.value()->generate_prompt("hello", sp, cancel, nullptr, {});
        REQUIRE(gr2.ok());
        REQUIRE(gr2.value().text == "hello");
        backend->shutdown();
    }
}

#endif
