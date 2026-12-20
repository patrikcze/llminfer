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

    SECTION("Supports reset_context IPC and clears prefix cache state") {
        set_fault_mode("ok");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        auto caps = backend->capabilities();
        REQUIRE(caps.supports_prefix_cache);
        REQUIRE(caps.supports_structured_output);
        REQUIRE(caps.supports_native_json_schema);
        REQUIRE_FALSE(caps.supports_grammar);

        REQUIRE(backend->load_model(model_dir.dir.string(), {}).ok());
        auto sr = backend->create_session({});
        REQUIRE(sr.ok());
        auto& sess = *sr.value();

        llminfer::SamplingParams sp;
        sp.max_tokens = 8;
        llminfer::CancelToken cancel;
        llminfer::SessionGenerateOptions gopts;
        gopts.prefix_cache_policy = llminfer::PrefixCachePolicy::SessionScoped;
        gopts.boundary_id = "fault-sess-1";

        auto r1 = sess.generate_prompt("prefix alpha", sp, cancel, nullptr, gopts);
        REQUIRE(r1.ok());
        REQUIRE(r1.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r1.value().metrics.prefix_cache_reused);
        REQUIRE(sess.memory_stats().kv_cache_bytes > 0);

        auto r2 = sess.generate_prompt("prefix alpha beta", sp, cancel, nullptr, gopts);
        REQUIRE(r2.ok());
        REQUIRE(r2.value().usage.cached_tokens > 0);
        REQUIRE(r2.value().metrics.prefix_cache_reused);

        REQUIRE(sess.reset_context().ok());
        REQUIRE(sess.memory_stats().kv_cache_bytes == 0);

        auto r3 = sess.generate_prompt("prefix alpha beta", sp, cancel, nullptr, gopts);
        REQUIRE(r3.ok());
        REQUIRE(r3.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r3.value().metrics.prefix_cache_reused);
        REQUIRE(r3.value().metrics.full_prefill_reason == "cold_kv_cache");

        backend->shutdown();
    }

    SECTION("Maps worker invalid_schema error_code to ErrorCode::InvalidArgument and invalidates cache") {
        set_fault_mode("ok");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        REQUIRE(backend->load_model(model_dir.dir.string(), {}).ok());
        auto sr = backend->create_session({});
        REQUIRE(sr.ok());
        auto& sess = *sr.value();

        llminfer::SamplingParams sp;
        sp.max_tokens = 8;
        llminfer::CancelToken cancel;
        llminfer::SessionGenerateOptions gopts;
        gopts.prefix_cache_policy = llminfer::PrefixCachePolicy::SessionScoped;
        gopts.boundary_id = "fault-sess-schema";

        // Warm cache first
        REQUIRE(sess.generate_prompt("hello world", sp, cancel, nullptr, gopts).ok());

        // Trigger worker invalid_schema error
        llminfer::SamplingParams bad_sp = sp;
        bad_sp.json_schema = "INVALID_SCHEMA_TRIGGER";
        auto bad_r = sess.generate_prompt("hello world", bad_sp, cancel, nullptr, gopts);
        REQUIRE_FALSE(bad_r.ok());
        REQUIRE(bad_r.error().code == llminfer::ErrorCode::InvalidArgument);

        // Cache must have been invalidated after failure
        auto after_r = sess.generate_prompt("hello world", sp, cancel, nullptr, gopts);
        REQUIRE(after_r.ok());
        REQUIRE(after_r.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(after_r.value().metrics.prefix_cache_reused);

        backend->shutdown();
    }

    SECTION("Timeout and crash invalidate prefix cache across recovery") {
        set_fault_mode("ok");
        auto backend = llminfer::create_mlx_backend(worker);
        REQUIRE(backend->initialize().ok());
        REQUIRE(backend->load_model(model_dir.dir.string(), {}).ok());
        auto sr = backend->create_session({});
        REQUIRE(sr.ok());

        llminfer::SamplingParams sp;
        sp.max_tokens = 8;
        llminfer::CancelToken cancel;
        llminfer::SessionGenerateOptions gopts;
        gopts.prefix_cache_policy = llminfer::PrefixCachePolicy::SessionScoped;
        gopts.boundary_id = "fault-sess-inv";

        // Warm cache
        auto w1 = sr.value()->generate_prompt("prefix one two", sp, cancel, nullptr, gopts);
        REQUIRE(w1.ok());
        auto w2 = sr.value()->generate_prompt("prefix one two three", sp, cancel, nullptr, gopts);
        REQUIRE(w2.ok());
        REQUIRE(w2.value().metrics.prefix_cache_reused);

        // Trigger timeout via hang_on_generate (note: read_fault_mode reads once at process start, so
        // reload into a fresh hanging worker)
        backend->shutdown();
        set_fault_mode("hang_on_generate");
        REQUIRE(backend->initialize().ok());
        REQUIRE(backend->load_model(model_dir.dir.string(), {}).ok());
        auto sr_hang = backend->create_session({});
        REQUIRE(sr_hang.ok());
        auto gopts_to = gopts;
        gopts_to.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        auto r_to = sr_hang.value()->generate_prompt("prefix one two three", sp, cancel, nullptr, gopts_to);
        REQUIRE_FALSE(r_to.ok());
        REQUIRE(r_to.error().code == llminfer::ErrorCode::InferenceTimeout);
        REQUIRE(sr_hang.value()->memory_stats().kv_cache_bytes == 0);

        // Recover -> must cold prefill (cached_tokens == 0)
        set_fault_mode("ok");
        REQUIRE(backend->load_model(model_dir.dir.string(), {}).ok());
        auto sr_rec = backend->create_session({});
        REQUIRE(sr_rec.ok());
        auto r_rec = sr_rec.value()->generate_prompt("prefix one two three", sp, cancel, nullptr, gopts);
        REQUIRE(r_rec.ok());
        REQUIRE(r_rec.value().usage.cached_tokens == 0);
        REQUIRE_FALSE(r_rec.value().metrics.prefix_cache_reused);

        backend->shutdown();
    }
}

#endif
