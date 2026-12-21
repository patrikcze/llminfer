#include "gguf_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <thread>

#include <ggml-backend.h>
#include <llama.h>
#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
#include <mtmd.h>
#include <mtmd-helper.h>
#endif

#include "llminfer/context_manager.hpp"
#include "llminfer/hardware.hpp"
#include "llminfer/logging.hpp"
#include "llminfer/model_manager.hpp"
#include "llminfer/utf8.hpp"

namespace llminfer {

namespace {

using Clock = std::chrono::steady_clock;

void llama_log_bridge(enum ggml_log_level level, const char* text, void* /*user_data*/) {
    if (!text) return;
    std::string msg(text);
    while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r')) msg.pop_back();
    if (msg.empty()) return;
    if (level == GGML_LOG_LEVEL_ERROR) {
        log_debug("[llama.cpp error] " + msg);
    } else {
        log_debug("[llama.cpp] " + msg);
    }
}

std::mutex& llama_global_init_mutex() {
    static std::mutex mu;
    return mu;
}

uint64_t& llama_global_init_refcount() {
    static uint64_t count = 0;
    return count;
}

void acquire_llama_backend() {
    std::lock_guard<std::mutex> lock(llama_global_init_mutex());
    uint64_t& count = llama_global_init_refcount();
    if (count == 0) {
        llama_log_set(llama_log_bridge, nullptr);
        llama_backend_init();
    }
    ++count;
}

void release_llama_backend() {
    std::lock_guard<std::mutex> lock(llama_global_init_mutex());
    uint64_t& count = llama_global_init_refcount();
    if (count > 0) {
        --count;
        if (count == 0) {
            llama_backend_free();
        }
    }
}

struct GgufAbortContext {
    const std::atomic<bool>* cancel_flag = nullptr;
    bool has_deadline = false;
    Clock::time_point deadline{};
    std::atomic<bool> timed_out{false};
};

bool abort_callback_fn(void* data) {
    if (!data) return false;
    auto* ctx = static_cast<GgufAbortContext*>(data);
    if (ctx->cancel_flag && ctx->cancel_flag->load(std::memory_order_acquire)) {
        return true;
    }
    if (ctx->has_deadline && Clock::now() >= ctx->deadline) {
        ctx->timed_out.store(true, std::memory_order_release);
        return true;
    }
    return false;
}

ggml_type parse_kv_ggml_type(const std::string& s) {
    if (s == "f32") return GGML_TYPE_F32;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q4_1") return GGML_TYPE_Q4_1;
    if (s == "q5_0") return GGML_TYPE_Q5_0;
    if (s == "q5_1") return GGML_TYPE_Q5_1;
    return GGML_TYPE_F16;
}

std::string dev_type_str(enum ggml_backend_dev_type t) {
    switch (t) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return "cpu";
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return "gpu";
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return "igpu";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "accel";
        default: return "unknown";
    }
    return "unknown";
}

struct ModelDeleter {
    void operator()(llama_model* m) const noexcept {
        if (m) llama_model_free(m);
    }
};

struct ContextDeleter {
    void operator()(llama_context* c) const noexcept {
        if (c) llama_free(c);
    }
};

struct BatchExtDeleter {
    void operator()(llama_batch_ext* b) const noexcept {
        if (b) llama_batch_ext_free(b);
    }
};

struct SamplerDeleter {
    void operator()(llama_sampler* s) const noexcept {
        if (s) llama_sampler_free(s);
    }
};

#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
struct MtmdContextDeleter {
    void operator()(mtmd_context* c) const noexcept {
        if (c) mtmd_free(c);
    }
};

struct MtmdBitmapDeleter {
    void operator()(mtmd_bitmap* b) const noexcept {
        if (b) mtmd_bitmap_free(b);
    }
};

struct MtmdChunksDeleter {
    void operator()(mtmd_input_chunks* c) const noexcept {
        if (c) mtmd_input_chunks_free(c);
    }
};
#endif

class GgufSession final : public InferenceSession {
public:
    GgufSession(
        llama_model* model,
        ModelMetadata metadata,
        ModelLoadOptions opts,
        std::unique_ptr<llama_context, ContextDeleter> ctx,
        std::unique_ptr<llama_batch_ext, BatchExtDeleter> batch,
        uint64_t model_epoch
#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
        , mtmd_context* mtmd_ctx = nullptr
#endif
        , llama_model* draft_model = nullptr
        , std::unique_ptr<llama_context, ContextDeleter> draft_ctx = nullptr
        , std::unique_ptr<llama_batch_ext, BatchExtDeleter> draft_batch = nullptr
        )
        : model_(model),
          vocab_(llama_model_get_vocab(model)),
          metadata_(std::move(metadata)),
          opts_(std::move(opts)),
          ctx_(std::move(ctx)),
          batch_(std::move(batch)),
          model_epoch_(model_epoch)
#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
          , mtmd_ctx_(mtmd_ctx)
#endif
          , draft_vocab_(draft_model ? llama_model_get_vocab(draft_model) : nullptr),
          draft_ctx_(std::move(draft_ctx)),
          draft_batch_(std::move(draft_batch))
    {}

    Result<std::vector<int32_t>> tokenize(
        const std::string& text, bool add_special, bool parse_special) override {
        if (!vocab_) return Error::make(ErrorCode::InternalError, "Vocabulary not initialized");
        if (text.size() > static_cast<size_t>(INT32_MAX / 2)) {
            return Error::make(ErrorCode::InvalidArgument, "Input text too large to tokenize");
        }
        int32_t n = llama_tokenize(
            vocab_, text.data(), static_cast<int32_t>(text.size()),
            nullptr, 0, add_special, parse_special);
        if (n == INT32_MIN) {
            return Error::make(ErrorCode::InvalidArgument, "Tokenization size overflow");
        }
        const int32_t needed = (n < 0) ? -n : n;
        std::vector<llama_token> toks(static_cast<size_t>(needed));
        int32_t actual = llama_tokenize(
            vocab_, text.data(), static_cast<int32_t>(text.size()),
            toks.data(), needed, add_special, parse_special);
        if (actual < 0) {
            return Error::make(ErrorCode::InternalError, "Tokenization failed");
        }
        toks.resize(static_cast<size_t>(actual));
        return std::vector<int32_t>(toks.begin(), toks.end());
    }

    Result<std::string> detokenize(
        const std::vector<int32_t>& tokens, bool remove_special) override {
        if (!vocab_) return Error::make(ErrorCode::InternalError, "Vocabulary not initialized");
        if (tokens.empty()) return std::string{};
        int32_t cap = static_cast<int32_t>(std::min<size_t>(tokens.size() * 8 + 64, 16 * 1024 * 1024));
        std::string buf(static_cast<size_t>(cap), '\0');
        int32_t n = llama_detokenize(
            vocab_, tokens.data(), static_cast<int32_t>(tokens.size()),
            buf.data(), cap, remove_special, false);
        if (n < 0) {
            const int32_t needed = -n;
            if (needed > 64 * 1024 * 1024) {
                return Error::make(ErrorCode::InternalError, "Detokenized text exceeds safety bound");
            }
            buf.resize(static_cast<size_t>(needed));
            n = llama_detokenize(
                vocab_, tokens.data(), static_cast<int32_t>(tokens.size()),
                buf.data(), needed, remove_special, false);
            if (n < 0) return Error::make(ErrorCode::InternalError, "Detokenization failed");
        }
        buf.resize(static_cast<size_t>(n));
        return buf;
    }

    Result<std::string> apply_chat_template(
        const std::vector<Message>& messages,
        bool add_generation_prompt,
        const std::string& override_template) override {
        const char* tmpl = override_template.empty()
                               ? llama_model_chat_template(model_, nullptr)
                               : override_template.c_str();
        if (!tmpl || *tmpl == '\0') {
            return Error::make(ErrorCode::UnsupportedFeature,
                               "Model does not contain an embedded GGUF chat template");
        }

        std::vector<std::string> roles;
        std::vector<std::string> contents;
        roles.reserve(messages.size());
        contents.reserve(messages.size());
        std::vector<llama_chat_message> cmsgs;
        cmsgs.reserve(messages.size());

        for (const auto& m : messages) {
            roles.emplace_back(m.role == Role::Developer ? "system" : role_name(m.role));
            contents.emplace_back(m.content);
            cmsgs.push_back(llama_chat_message{roles.back().c_str(), contents.back().c_str()});
        }

        int32_t needed = llama_chat_apply_template(
            tmpl, cmsgs.data(), cmsgs.size(), add_generation_prompt, nullptr, 0);
        if (needed < 0) {
            return Error::make(ErrorCode::UnsupportedFeature,
                               "llama_chat_apply_template does not support this Jinja template format");
        }
        std::string out(static_cast<size_t>(needed) + 1, '\0');
        int32_t written = llama_chat_apply_template(
            tmpl, cmsgs.data(), cmsgs.size(), add_generation_prompt,
            out.data(), static_cast<int32_t>(out.size()));
        if (written < 0) {
            return Error::make(ErrorCode::InternalError, "Failed to apply GGUF chat template");
        }
        out.resize(static_cast<size_t>(written));
        return out;
    }

    Result<GenerationResult> generate_prompt(
        const std::string& formatted_prompt,
        const SamplingParams& sampling,
        const CancelToken& cancel,
        const StreamCallback& on_event,
        const SessionGenerateOptions& gen_opts) override {

        const auto t_req_start = Clock::now();
        auto deadline_exceeded = [&]() -> bool {
            return gen_opts.deadline.has_value() && Clock::now() >= *gen_opts.deadline;
        };
        auto cancel_err = [&]() -> Error {
            const auto code = cancel.is_client_disconnected() ? ErrorCode::ClientDisconnected : ErrorCode::Cancelled;
            return Error::make(code, "Generation cancelled");
        };

        if (cancel.is_cancelled()) {
            reset_context();
            return cancel_err();
        }
        if (deadline_exceeded()) {
            reset_context();
            return Error::make(ErrorCode::InferenceTimeout, "Inference deadline expired before tokenization");
        }

        // 1. Tokenize prompt respecting RenderedPrompt::add_bos (prevent double BOS!)
        bool effective_add_bos = gen_opts.add_bos;
        if (effective_add_bos && vocab_) {
            const llama_token bos_tok = llama_vocab_bos(vocab_);
            if (bos_tok != LLAMA_TOKEN_NULL) {
                char bos_buf[64];
                int32_t blen = llama_token_to_piece(vocab_, bos_tok, bos_buf, sizeof(bos_buf), 0, true);
                if (blen > 0 && blen < static_cast<int32_t>(sizeof(bos_buf))) {
                    std::string_view bos_sv(bos_buf, static_cast<size_t>(blen));
                    if (formatted_prompt.size() >= bos_sv.size() &&
                        formatted_prompt.compare(0, bos_sv.size(), bos_sv) == 0) {
                        effective_add_bos = false;
                    }
                }
            }
        }
        auto tok_res = tokenize(formatted_prompt, effective_add_bos, true);
        if (!tok_res.ok()) return tok_res.error();
        const auto& prompt_tokens = tok_res.value();
        if (prompt_tokens.empty()) {
            return Error::make(ErrorCode::InvalidArgument, "Prompt tokenized to zero tokens");
        }

        const uint32_t n_ctx = llama_n_ctx(ctx_.get());
        const uint32_t n_batch = llama_n_batch(ctx_.get());
        llama_memory_t mem = llama_get_memory(ctx_.get());
        const bool can_shift = mem ? llama_memory_can_shift(mem) : false;

        // 2. Enforce context budget
        ContextManager ctx_mgr(
            static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_ctx_train(model_))),
            n_ctx,
            opts_.overflow_policy,
            opts_.allow_context_shift && can_shift);

        auto budget_res = ctx_mgr.check_budget(
            static_cast<uint32_t>(prompt_tokens.size()),
            static_cast<uint32_t>(sampling.max_tokens),
            1);
        if (!budget_res.ok()) return budget_res.error();
        const uint32_t effective_max_tokens = budget_res.value().available_output_tokens;

        // 3. Safe KV cache prefix reuse ONLY when explicitly enabled and within same boundary, template, and KV config
        const std::string effective_tmpl = gen_opts.template_id.empty() ? metadata_.chat_template : gen_opts.template_id;
        const std::string kv_cfg = opts_.kv_cache_type_k + "/" + opts_.kv_cache_type_v;
        CacheCompatibilityKey cur_key{
            metadata_.id,
            std::to_string(metadata_.vocab_size),
            effective_tmpl,
            gen_opts.boundary_id,
            n_ctx,
            kv_cfg,
            session_id_,
            effective_add_bos,
            model_epoch_
        };

        std::string full_prefill_reason;
        size_t common_prefix = 0;
        if (gen_opts.prefix_cache_policy == PrefixCachePolicy::Off) {
            reset_context();
            full_prefill_reason = "prefix_cache_disabled";
        } else {
            common_prefix = ContextManager::compatible_prefix_length(
                gen_opts.prefix_cache_policy, last_cache_key_, last_tokens_, cur_key, prompt_tokens);
            // Keep at least 1 token to evaluate so logits for the last prompt token are always produced
            common_prefix = ContextManager::cap_prefix_for_eval(common_prefix, prompt_tokens.size());
            if (common_prefix == 0) {
                full_prefill_reason = ContextManager::classify_prefill_miss_reason(
                    gen_opts.prefix_cache_policy, last_cache_key_, last_tokens_, cur_key);
            }

            if (mem) {
                if (common_prefix > 0) {
                    if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(common_prefix), -1)) {
                        reset_context();
                        common_prefix = 0;
                        full_prefill_reason = "kv_partial_eviction_unsupported";
                    }
                } else {
                    llama_memory_clear(mem, false);
                    last_tokens_.clear();
                    last_cache_key_ = {};
                    context_used_ = 0;
                }
            } else {
                common_prefix = 0;
                last_tokens_.clear();
                last_cache_key_ = {};
                context_used_ = 0;
                if (full_prefill_reason.empty()) {
                    full_prefill_reason = "kv_partial_eviction_unsupported";
                }
            }
        }

        // Attach unified cooperative abort callback (cancellation + monotonic deadline)
        GgufAbortContext abort_ctx;
        abort_ctx.cancel_flag = cancel.raw();
        abort_ctx.has_deadline = gen_opts.deadline.has_value();
        if (abort_ctx.has_deadline) abort_ctx.deadline = *gen_opts.deadline;

        llama_set_abort_callback(ctx_.get(), abort_callback_fn, &abort_ctx);
        struct AbortCleanup {
            llama_context* ctx;
            ~AbortCleanup() { llama_set_abort_callback(ctx, nullptr, nullptr); }
        } abort_guard{ctx_.get()};

        // 4. Prefill prompt tokens (or multimodal image+text chunks via libmtmd)
        const auto t_prefill_start = Clock::now();
        double image_preprocess_ms = 0.0;
        uint32_t effective_prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());
        llama_pos prefill_end_pos = static_cast<llama_pos>(prompt_tokens.size());
        uint32_t tokens_to_eval = static_cast<uint32_t>(prompt_tokens.size() - common_prefix);

        if (!gen_opts.images.empty()) {
#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
            if (!mtmd_ctx_) {
                return Error::make(
                    ErrorCode::UnsupportedFeature,
                    "Model was loaded without a multimodal projector (--mmproj)",
                    "Provide --mmproj <projector.gguf> to enable GGUF vision inference");
            }
            reset_context();
            common_prefix = 0;
            full_prefill_reason = "multimodal_input";

            const auto t_img_start = Clock::now();
            std::vector<std::unique_ptr<mtmd_bitmap, MtmdBitmapDeleter>> bitmaps;
            std::vector<const mtmd_bitmap*> raw_bitmaps;
            bitmaps.reserve(gen_opts.images.size());
            raw_bitmaps.reserve(gen_opts.images.size());
            const auto init_opt = mtmd_helper_init_opt_default();
            for (const auto& img : gen_opts.images) {
                auto wrap = mtmd_helper_bitmap_init_from_buf(
                    mtmd_ctx_, img->bytes.data(), img->bytes.size(), false, init_opt);
                if (!wrap.bitmap) {
                    return Error::make(ErrorCode::InvalidArgument,
                                       "libmtmd failed to decode image payload into bitmap");
                }
                if (!img->sha256_hex.empty()) {
                    mtmd_bitmap_set_id(wrap.bitmap, img->sha256_hex.c_str());
                }
                bitmaps.emplace_back(wrap.bitmap);
                raw_bitmaps.push_back(wrap.bitmap);
            }

            std::unique_ptr<mtmd_input_chunks, MtmdChunksDeleter> chunks(mtmd_input_chunks_init());
            if (!chunks) {
                return Error::make(ErrorCode::InternalError, "Failed to allocate mtmd_input_chunks");
            }
            mtmd_input_text inp_txt{};
            inp_txt.text = formatted_prompt.c_str();
            inp_txt.text_len = formatted_prompt.size();
            inp_txt.add_special = effective_add_bos;
            inp_txt.parse_special = true;

            const int32_t tok_rc = mtmd_tokenize(
                mtmd_ctx_, chunks.get(), &inp_txt, raw_bitmaps.data(), raw_bitmaps.size());
            if (tok_rc != 0) {
                return Error::make(ErrorCode::InvalidArgument,
                                   "mtmd_tokenize failed (rc=" + std::to_string(tok_rc) + ")",
                                   "Verify image marker count matches attached image count");
            }

            const size_t mm_tokens = mtmd_helper_get_n_tokens(chunks.get());
            if (mm_tokens >= n_ctx) {
                return Error::make(
                    ErrorCode::ContextOverflow,
                    "Multimodal prompt (" + std::to_string(mm_tokens) +
                        " tokens including images) exceeds context limit (" + std::to_string(n_ctx) + ")");
            }
            effective_prompt_tokens = static_cast<uint32_t>(mm_tokens);
            tokens_to_eval = effective_prompt_tokens;
            image_preprocess_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t_img_start).count();

            llama_pos new_n_past = 0;
            const int32_t eval_rc = mtmd_helper_eval_chunks(
                mtmd_ctx_, ctx_.get(), chunks.get(),
                0, 0, static_cast<int32_t>(n_batch), true, &new_n_past);
            if (abort_ctx.timed_out.load(std::memory_order_acquire) || deadline_exceeded()) {
                reset_context();
                return Error::make(ErrorCode::InferenceTimeout, "Inference deadline expired during multimodal evaluation");
            }
            if (cancel.is_cancelled()) {
                reset_context();
                return cancel_err();
            }
            if (eval_rc != 0) {
                reset_context();
                return Error::make(ErrorCode::InferenceFailed,
                                   "mtmd_helper_eval_chunks failed (rc=" + std::to_string(eval_rc) + ")");
            }
            prefill_end_pos = new_n_past;
#else
            return Error::make(ErrorCode::UnsupportedFeature,
                               "This binary was compiled without libmtmd GGUF vision support");
#endif
        } else {
            for (size_t offset = common_prefix; offset < prompt_tokens.size(); offset += n_batch) {
                if (cancel.is_cancelled()) {
                    reset_context();
                    return cancel_err();
                }
                if (deadline_exceeded()) {
                    reset_context();
                    return Error::make(ErrorCode::InferenceTimeout, "Inference deadline expired during prompt prefill");
                }
                const size_t chunk_end = std::min(prompt_tokens.size(), offset + static_cast<size_t>(n_batch));
                llama_batch_ext_clear(batch_.get());
                for (size_t i = offset; i < chunk_end; ++i) {
                    int32_t idx = llama_batch_ext_add_token(batch_.get(), 0, prompt_tokens[i]);
                    if (idx < 0) {
                        reset_context();
                        return Error::make(ErrorCode::InferenceFailed, "Failed to add token to llama_batch_ext");
                    }
                    const llama_pos pos = static_cast<llama_pos>(i);
                    llama_batch_ext_set_pos(batch_.get(), idx, &pos);
                    const bool need_logits = (i + 1 == prompt_tokens.size());
                    llama_batch_ext_set_output_logits(batch_.get(), idx, need_logits);
                }
                const int32_t rc = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
                if (abort_ctx.timed_out.load(std::memory_order_acquire) || deadline_exceeded()) {
                    reset_context();
                    return Error::make(ErrorCode::InferenceTimeout, "Inference deadline expired during prompt prefill");
                }
                if (rc == 2 || cancel.is_cancelled()) {
                    reset_context();
                    return cancel_err();
                }
                if (rc != 0) {
                    reset_context();
                    return Error::make(ErrorCode::InferenceFailed,
                                       "llama_process failed during prompt prefill (rc=" + std::to_string(rc) + ")");
                }
            }
        }
        // Synchronize GPU/accelerator queue so prompt_eval_ms accurately measures
        // actual prefill compute time rather than asynchronous command submission.
        llama_synchronize(ctx_.get());
        const auto t_prefill_end = Clock::now();
        const double prompt_eval_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

        // 5. Build fresh sampler chain per call for deterministic cached-vs-fresh parity
        auto sparams = llama_sampler_chain_default_params();
        sparams.no_perf = true;
        std::unique_ptr<llama_sampler, SamplerDeleter> smpl(llama_sampler_chain_init(sparams));
        if (!smpl) {
            reset_context();
            return Error::make(ErrorCode::InternalError, "Failed to initialize llama sampler chain");
        }

        if (!sampling.gbnf_grammar.empty()) {
            llama_sampler* grm = llama_sampler_init_grammar(vocab_, sampling.gbnf_grammar.c_str(), "root");
            if (!grm) {
                reset_context();
                return Error::make(ErrorCode::InvalidArgument,
                                   "Failed to compile GBNF grammar for structured generation");
            }
            llama_sampler_chain_add(smpl.get(), grm);
        }

        if (sampling.repeat_penalty != 1.0f || sampling.frequency_penalty != 0.0f || sampling.presence_penalty != 0.0f) {
            llama_sampler_chain_add(
                smpl.get(),
                llama_sampler_init_penalties(
                    llama_vocab_n_tokens(vocab_),
                    sampling.repeat_last_n,
                    sampling.repeat_penalty,
                    sampling.frequency_penalty,
                    sampling.presence_penalty));
        }

        if (sampling.temperature <= 0.0f) {
            llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());
        } else {
            if (sampling.top_k > 0) {
                llama_sampler_chain_add(smpl.get(), llama_sampler_init_top_k(sampling.top_k));
            }
            if (sampling.top_p < 1.0f) {
                llama_sampler_chain_add(smpl.get(), llama_sampler_init_top_p(sampling.top_p, 1));
            }
            if (sampling.min_p > 0.0f) {
                llama_sampler_chain_add(smpl.get(), llama_sampler_init_min_p(sampling.min_p, 1));
            }
            llama_sampler_chain_add(smpl.get(), llama_sampler_init_temp(sampling.temperature));
            uint32_t seed = sampling.seed.has_value() ? *sampling.seed : std::random_device{}();
            llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(seed));
        }

        // 6. Autoregressive generation loop with streaming UTF-8 & stop-sequence holdback
        size_t max_stop_len = 0;
        for (const auto& s : sampling.stop_sequences) {
            max_stop_len = std::max(max_stop_len, s.size());
        }

        struct EmittedTokenSpan {
            int32_t token_id = 0;
            size_t byte_start = 0;
            size_t byte_end = 0;
        };

        StreamingUtf8Decoder utf8;
        std::string full_output;
        std::string pending_emit;
        std::vector<EmittedTokenSpan> token_spans;
        std::vector<int32_t> pending_utf8_tokens;
        std::vector<int32_t> committed_tokens;
        token_spans.reserve(std::min<uint32_t>(effective_max_tokens, 4096));
        committed_tokens.reserve(std::min<uint32_t>(effective_max_tokens, 4096));
        size_t total_decoded_bytes = 0;

        FinishReason finish_reason = FinishReason::Length;
        bool timed_out = false;
        bool kv_shifted = false;
        bool stopped_by_sequence = false;
        std::string matched_stop;
        double ttft_ms = 0.0;
        bool got_first_token = false;
        llama_pos cur_pos = prefill_end_pos;

        const auto t_gen_start = Clock::now();
        bool speculative_active = false;
        uint32_t spec_proposed_tokens = 0;
        uint32_t spec_accepted_tokens = 0;

        // Shared token-emission helper (UTF-8 streaming, stop-sequence holdback, callback)
        // Returns true if generation should continue, false if finished (EOG, stop, cancel).
        auto emit_sampled_token = [&](llama_token tok) -> bool {
            if (!got_first_token) {
                ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_req_start).count();
                got_first_token = true;
            }
            if (llama_vocab_is_eog(vocab_, tok)) {
                finish_reason = FinishReason::Stop;
                return false;
            }

            char piece_buf[256];
            int32_t n_piece = llama_token_to_piece(vocab_, tok, piece_buf, sizeof(piece_buf), 0, false);
            std::string raw_piece;
            if (n_piece < 0) {
                raw_piece.resize(static_cast<size_t>(-n_piece));
                n_piece = llama_token_to_piece(vocab_, tok, raw_piece.data(), -n_piece, 0, false);
                if (n_piece > 0) raw_piece.resize(static_cast<size_t>(n_piece));
                else raw_piece.clear();
            } else if (n_piece > 0) {
                raw_piece.assign(piece_buf, static_cast<size_t>(n_piece));
            } else {
                int32_t sp_len = llama_token_to_piece(vocab_, tok, piece_buf, sizeof(piece_buf), 0, true);
                if (sp_len > 0 && sp_len < static_cast<int32_t>(sizeof(piece_buf))) {
                    std::string_view sp(piece_buf, static_cast<size_t>(sp_len));
                    if (sp == "<think>" || sp == "</think>" ||
                        sp == "<thought>" || sp == "</thought>" ||
                        sp == "<|channel>" || sp == "<channel|>" ||
                        sp == "<tool_call>" || sp == "</tool_call>" ||
                        sp == "<function_call>" || sp == "</function_call>") {
                        raw_piece.assign(sp.data(), sp.size());
                    }
                }
            }

            std::string decoded = utf8.push(raw_piece);
            if (decoded.empty()) {
                pending_utf8_tokens.push_back(tok);
            } else {
                const size_t span_start = total_decoded_bytes;
                const size_t span_end = total_decoded_bytes + decoded.size();
                total_decoded_bytes = span_end;
                for (int32_t pt : pending_utf8_tokens) {
                    token_spans.push_back({pt, span_start, span_end});
                }
                pending_utf8_tokens.clear();
                token_spans.push_back({tok, span_start, span_end});
            }
            pending_emit += decoded;

            bool hit_stop = false;
            size_t earliest_pos = std::string::npos;
            for (const auto& stop : sampling.stop_sequences) {
                if (stop.empty()) continue;
                size_t pos = pending_emit.find(stop);
                if (pos != std::string::npos && (earliest_pos == std::string::npos || pos < earliest_pos)) {
                    earliest_pos = pos;
                    matched_stop = stop;
                    hit_stop = true;
                }
            }
            if (hit_stop) {
                std::string safe_chunk = pending_emit.substr(0, earliest_pos);
                if (!safe_chunk.empty()) {
                    full_output += safe_chunk;
                    if (on_event) {
                        GenerationEvent ev;
                        ev.type = GenerationEventType::TextDelta;
                        ev.text = safe_chunk;
                        if (!on_event(ev)) {
                            finish_reason = FinishReason::Cancelled;
                            pending_emit.clear();
                            return false;
                        }
                    }
                }
                pending_emit.clear();
                stopped_by_sequence = true;
                finish_reason = FinishReason::Stop;
                return false;
            }

            const size_t holdback = (max_stop_len > 1) ? (max_stop_len - 1) : 0;
            if (pending_emit.size() > holdback) {
                size_t emit_len = pending_emit.size() - holdback;
                while (emit_len > 0 &&
                       (static_cast<unsigned char>(pending_emit[emit_len]) & 0xC0U) == 0x80U) {
                    --emit_len;
                }
                if (emit_len > 0) {
                    std::string safe_chunk = pending_emit.substr(0, emit_len);
                    pending_emit.erase(0, emit_len);
                    full_output += safe_chunk;
                    if (on_event) {
                        GenerationEvent ev;
                        ev.type = GenerationEventType::TextDelta;
                        ev.text = safe_chunk;
                        if (!on_event(ev)) {
                            finish_reason = FinishReason::Cancelled;
                            pending_emit.clear();
                            return false;
                        }
                    }
                }
            }
            return true;
        };

        // Speculative decoding engages when a compatible draft model is loaded, no vision/grammar
        // constraints are active, and KV memory supports partial rollback.
        const bool can_speculate =
            draft_ctx_ && draft_batch_ && draft_vocab_ && mem &&
            gen_opts.images.empty() && sampling.gbnf_grammar.empty() &&
            effective_max_tokens > 1;

        if (can_speculate) {
            llama_memory_t dmem = llama_get_memory(draft_ctx_.get());
            if (dmem) llama_memory_clear(dmem, false);
            const uint32_t d_n_ctx = llama_n_ctx(draft_ctx_.get());
            const uint32_t d_n_batch = llama_n_batch(draft_ctx_.get());

            // Prefill draft model with prompt_tokens (honoring cancel + unified deadline)
            bool draft_ok = (prompt_tokens.size() + 2 < d_n_ctx);
            for (size_t off = 0; draft_ok && off < prompt_tokens.size(); off += d_n_batch) {
                if (cancel.is_cancelled()) { finish_reason = FinishReason::Cancelled; draft_ok = false; break; }
                if (deadline_exceeded()) { timed_out = true; finish_reason = FinishReason::Error; draft_ok = false; break; }
                const size_t end = std::min(prompt_tokens.size(), off + static_cast<size_t>(d_n_batch));
                llama_batch_ext_clear(draft_batch_.get());
                for (size_t i = off; i < end; ++i) {
                    int32_t idx = llama_batch_ext_add_token(draft_batch_.get(), 0, prompt_tokens[i]);
                    if (idx < 0) { draft_ok = false; break; }
                    const llama_pos p = static_cast<llama_pos>(i);
                    llama_batch_ext_set_pos(draft_batch_.get(), idx, &p);
                    llama_batch_ext_set_output_logits(draft_batch_.get(), idx, false);
                }
                if (draft_ok && llama_process(draft_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, draft_batch_.get()) != 0) {
                    draft_ok = false;
                }
            }
            if (finish_reason == FinishReason::Cancelled || timed_out) {
                speculative_active = true; // skip fallback loop so we return cancel/timeout immediately
                draft_ok = false;
            }

            if (draft_ok) {
                speculative_active = true;
                bool spec_enabled = true;
                llama_pos draft_pos = static_cast<llama_pos>(prompt_tokens.size());
                auto dsparams = llama_sampler_chain_default_params();
                dsparams.no_perf = true;
                std::unique_ptr<llama_sampler, SamplerDeleter> dsmpl(llama_sampler_chain_init(dsparams));
                llama_sampler_chain_add(dsmpl.get(), llama_sampler_init_greedy());

                // Sample first authoritative token from target prefill logits
                uint32_t generated = 0;
                llama_token last_accepted = llama_sampler_sample(smpl.get(), ctx_.get(), -1);
                ++generated;
                bool keep_going = emit_sampled_token(last_accepted);

                while (keep_going && generated < effective_max_tokens) {
                    if (cancel.is_cancelled()) { finish_reason = FinishReason::Cancelled; break; }
                    if (deadline_exceeded()) { timed_out = true; finish_reason = FinishReason::Error; break; }

                    const uint32_t remaining = effective_max_tokens - generated;
                    const uint32_t max_k_ctx =
                        (static_cast<uint32_t>(cur_pos) + 2 < n_ctx &&
                         static_cast<uint32_t>(draft_pos) + 2 < d_n_ctx)
                            ? std::min<uint32_t>(
                                  n_ctx - static_cast<uint32_t>(cur_pos) - 2,
                                  d_n_ctx - static_cast<uint32_t>(draft_pos) - 2)
                            : 0;
                    const uint32_t K = std::min<uint32_t>(
                        std::max<uint32_t>(1, opts_.draft_max_tokens),
                        std::min<uint32_t>({remaining, max_k_ctx, n_batch > 1 ? n_batch - 1 : 1, 16u}));

                    if (!spec_enabled || K == 0) {
                        // Standard single-token target fallback (adaptive disable or near ctx boundary)
                        if (static_cast<uint32_t>(cur_pos) >= n_ctx) {
                            finish_reason = FinishReason::Length;
                            break;
                        }
                        llama_batch_ext_clear(batch_.get());
                        int32_t idx = llama_batch_ext_add_token(batch_.get(), 0, last_accepted);
                        if (idx < 0) { reset_context(); return Error::make(ErrorCode::InferenceFailed, "Target batch add failed"); }
                        llama_batch_ext_set_pos(batch_.get(), idx, &cur_pos);
                        llama_batch_ext_set_output_logits(batch_.get(), idx, true);
                        ++cur_pos;
                        const int32_t rc = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
                        if (abort_ctx.timed_out.load(std::memory_order_acquire) || deadline_exceeded()) {
                            timed_out = true; finish_reason = FinishReason::Error; break;
                        }
                        if (rc == 2 || cancel.is_cancelled()) { finish_reason = FinishReason::Cancelled; break; }
                        if (rc != 0) { reset_context(); return Error::make(ErrorCode::InferenceFailed, "Target decode failed"); }
                        committed_tokens.push_back(last_accepted);

                        last_accepted = llama_sampler_sample(smpl.get(), ctx_.get(), -1);
                        ++generated;
                        keep_going = emit_sampled_token(last_accepted);
                        continue;
                    }

                    // 1. Draft proposes up to K tokens sequentially (honoring cancel + deadline)
                    std::vector<llama_token> draft_tokens;
                    draft_tokens.reserve(K);
                    llama_token d_in = last_accepted;
                    for (uint32_t j = 0; j < K; ++j) {
                        if (cancel.is_cancelled()) { finish_reason = FinishReason::Cancelled; keep_going = false; break; }
                        if (deadline_exceeded()) { timed_out = true; finish_reason = FinishReason::Error; keep_going = false; break; }
                        llama_batch_ext_clear(draft_batch_.get());
                        int32_t didx = llama_batch_ext_add_token(draft_batch_.get(), 0, d_in);
                        if (didx < 0) break;
                        llama_batch_ext_set_pos(draft_batch_.get(), didx, &draft_pos);
                        llama_batch_ext_set_output_logits(draft_batch_.get(), didx, true);
                        ++draft_pos;
                        if (llama_process(draft_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, draft_batch_.get()) != 0) {
                            break;
                        }
                        llama_token dtok = llama_sampler_sample(dsmpl.get(), draft_ctx_.get(), didx);
                        draft_tokens.push_back(dtok);
                        d_in = dtok;
                        if (llama_vocab_is_eog(draft_vocab_, dtok)) break;
                    }
                    if (!keep_going) break;
                    const size_t m = draft_tokens.size();
                    if (m == 0) {
                        spec_enabled = false;
                        continue;
                    }

                    // 2. Target verifies [last_accepted, draft_tokens[0..m-1]] in ONE batched forward pass
                    llama_batch_ext_clear(batch_.get());
                    std::vector<int32_t> target_indices;
                    target_indices.reserve(m + 1);
                    {
                        int32_t idx0 = llama_batch_ext_add_token(batch_.get(), 0, last_accepted);
                        if (idx0 < 0) { reset_context(); return Error::make(ErrorCode::InferenceFailed, "Speculative target batch add failed"); }
                        llama_pos p0 = cur_pos;
                        llama_batch_ext_set_pos(batch_.get(), idx0, &p0);
                        llama_batch_ext_set_output_logits(batch_.get(), idx0, true);
                        target_indices.push_back(idx0);
                    }
                    for (size_t j = 0; j < m; ++j) {
                        int32_t idxj = llama_batch_ext_add_token(batch_.get(), 0, draft_tokens[j]);
                        if (idxj < 0) { reset_context(); return Error::make(ErrorCode::InferenceFailed, "Speculative target batch add failed"); }
                        llama_pos pj = cur_pos + static_cast<llama_pos>(1 + j);
                        llama_batch_ext_set_pos(batch_.get(), idxj, &pj);
                        llama_batch_ext_set_output_logits(batch_.get(), idxj, true);
                        target_indices.push_back(idxj);
                    }

                    const int32_t rc = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
                    if (abort_ctx.timed_out.load(std::memory_order_acquire) || deadline_exceeded()) {
                        timed_out = true; finish_reason = FinishReason::Error; break;
                    }
                    if (rc == 2 || cancel.is_cancelled()) { finish_reason = FinishReason::Cancelled; break; }
                    if (rc != 0) {
                        reset_context();
                        return Error::make(ErrorCode::InferenceFailed,
                                           "llama_process failed during speculative verification (rc=" + std::to_string(rc) + ")");
                    }

                    // 3. Target-authoritative prefix acceptance + correction/bonus token
                    spec_proposed_tokens += static_cast<uint32_t>(m);
                    committed_tokens.push_back(last_accepted);

                    size_t n_accepted = 0;
                    llama_token next_last_accepted = last_accepted;
                    for (size_t j = 0; j <= m; ++j) {
                        const llama_token target_tok = llama_sampler_sample(smpl.get(), ctx_.get(), target_indices[j]);
                        ++generated;
                        const bool cont = emit_sampled_token(target_tok);
                        if (!cont || generated >= effective_max_tokens) {
                            keep_going = false;
                            if (j < m && target_tok == draft_tokens[j]) {
                                ++n_accepted;
                                ++spec_accepted_tokens;
                            }
                            next_last_accepted = target_tok;
                            break;
                        }
                        if (j < m && target_tok == draft_tokens[j]) {
                            ++n_accepted;
                            ++spec_accepted_tokens;
                            committed_tokens.push_back(target_tok);
                        } else {
                            // Mismatch correction token (j < m) or bonus token (j == m)
                            next_last_accepted = target_tok;
                            break;
                        }
                    }

                    // 4. Exact KV cache rollback on target and draft (check return values explicitly!)
                    const llama_pos new_pos = cur_pos + static_cast<llama_pos>(1 + n_accepted);
                    if (!llama_memory_seq_rm(mem, 0, new_pos, -1)) {
                        reset_context();
                        return Error::make(
                            ErrorCode::InferenceFailed,
                            "Target KV cache rollback (llama_memory_seq_rm) failed during speculative decoding");
                    }
                    cur_pos = new_pos;

                    if (dmem) {
                        if (draft_pos > new_pos) {
                            if (!llama_memory_seq_rm(dmem, 0, new_pos, -1)) {
                                spec_enabled = false;
                            } else {
                                draft_pos = new_pos;
                            }
                        } else if (draft_pos < new_pos && m > 0) {
                            // All m draft tokens accepted: sync draft KV with draft_tokens[m-1] at draft_pos
                            llama_batch_ext_clear(draft_batch_.get());
                            int32_t sidx = llama_batch_ext_add_token(draft_batch_.get(), 0, draft_tokens[m - 1]);
                            if (sidx >= 0) {
                                llama_batch_ext_set_pos(draft_batch_.get(), sidx, &draft_pos);
                                llama_batch_ext_set_output_logits(draft_batch_.get(), sidx, false);
                                if (llama_process(draft_ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, draft_batch_.get()) == 0) {
                                    ++draft_pos;
                                } else {
                                    spec_enabled = false;
                                }
                            }
                        }
                    }
                    last_accepted = next_last_accepted;

                    // Adaptive disable if draft acceptance rate is too low
                    if (spec_proposed_tokens >= 16 && spec_accepted_tokens * 10 < spec_proposed_tokens) {
                        spec_enabled = false;
                    }
                }
            }
        }

        if (!speculative_active) {
            for (uint32_t step = 0; step < effective_max_tokens; ++step) {
                if (cancel.is_cancelled()) {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                if (deadline_exceeded()) {
                    timed_out = true;
                    finish_reason = FinishReason::Error;
                    break;
                }

                const llama_token tok = llama_sampler_sample(smpl.get(), ctx_.get(), -1);
                if (!emit_sampled_token(tok)) {
                    break;
                }

                // Context check before feeding next token back in
                if (step + 1 >= effective_max_tokens) {
                    finish_reason = FinishReason::Length;
                    break;
                }
                if (static_cast<uint32_t>(cur_pos) >= n_ctx) {
                    if (opts_.allow_context_shift && opts_.overflow_policy == ContextOverflowPolicy::Shift && can_shift && mem) {
                        const llama_pos n_keep = std::min<llama_pos>(64, static_cast<llama_pos>(n_ctx / 8));
                        const llama_pos n_discard = std::max<llama_pos>(1, (cur_pos - n_keep) / 2);
                        llama_memory_seq_rm(mem, 0, n_keep, n_keep + n_discard);
                        llama_memory_seq_add(mem, 0, n_keep + n_discard, cur_pos, -n_discard);
                        cur_pos -= n_discard;
                        kv_shifted = true;
                    } else {
                        finish_reason = FinishReason::Length;
                        break;
                    }
                }

                // Decode newly sampled token
                llama_batch_ext_clear(batch_.get());
                int32_t idx = llama_batch_ext_add_token(batch_.get(), 0, tok);
                if (idx < 0) {
                    reset_context();
                    return Error::make(ErrorCode::InferenceFailed, "Failed to queue sampled token into batch");
                }
                llama_batch_ext_set_pos(batch_.get(), idx, &cur_pos);
                llama_batch_ext_set_output_logits(batch_.get(), idx, true);
                ++cur_pos;

                const int32_t rc = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
                if (abort_ctx.timed_out.load(std::memory_order_acquire) || deadline_exceeded()) {
                    timed_out = true;
                    finish_reason = FinishReason::Error;
                    break;
                }
                if (rc == 2 || cancel.is_cancelled()) {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                if (rc != 0) {
                    reset_context();
                    return Error::make(ErrorCode::InferenceFailed,
                                       "llama_process failed during token generation (rc=" + std::to_string(rc) + ")");
                }
                // Invariant: only tokens successfully committed to backend KV state enter committed_tokens.
                committed_tokens.push_back(tok);
            }
        }

        // Flush remaining UTF-8 & stop-sequence holdback buffer
        if (!stopped_by_sequence) {
            std::string flushed = utf8.flush();
            if (!flushed.empty()) {
                const size_t span_start = total_decoded_bytes;
                const size_t span_end = total_decoded_bytes + flushed.size();
                total_decoded_bytes = span_end;
                for (int32_t pt : pending_utf8_tokens) {
                    token_spans.push_back({pt, span_start, span_end});
                }
                pending_utf8_tokens.clear();
                pending_emit += flushed;
            } else if (!pending_utf8_tokens.empty()) {
                for (int32_t pt : pending_utf8_tokens) {
                    token_spans.push_back({pt, total_decoded_bytes, total_decoded_bytes});
                }
                pending_utf8_tokens.clear();
            }
            if (!pending_emit.empty() && finish_reason != FinishReason::Cancelled && !timed_out) {
                full_output += pending_emit;
                if (on_event) {
                    GenerationEvent ev;
                    ev.type = GenerationEventType::TextDelta;
                    ev.text = pending_emit;
                    on_event(ev);
                }
            }
        }

        const auto t_end = Clock::now();
        const double gen_ms = std::chrono::duration<double, std::milli>(t_end - t_gen_start).count();
        const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_req_start).count();

        // Update KV cache tracking state (never retain shifted, cancelled, timed-out, multimodal, or disabled KV state)
        if (finish_reason == FinishReason::Cancelled || timed_out || kv_shifted || !gen_opts.images.empty() ||
            gen_opts.prefix_cache_policy == PrefixCachePolicy::Off || gen_opts.boundary_id.empty()) {
            reset_context();
        } else {
            last_cache_key_ = cur_key;
            last_tokens_ = prompt_tokens;
            last_tokens_.insert(last_tokens_.end(), committed_tokens.begin(), committed_tokens.end());
            context_used_ = static_cast<uint32_t>(cur_pos);
        }

        if (timed_out) {
            return Error::make(ErrorCode::InferenceTimeout, "Inference deadline expired during token generation");
        }
        if (finish_reason == FinishReason::Cancelled) {
            return cancel_err();
        }

        std::vector<int32_t> emitted_completion_tokens;
        if (!stopped_by_sequence) {
            emitted_completion_tokens.reserve(token_spans.size());
            for (const auto& sp : token_spans) {
                emitted_completion_tokens.push_back(sp.token_id);
            }
        } else {
            const size_t emitted_bytes = full_output.size();
            size_t covered_bytes = 0;
            emitted_completion_tokens.reserve(token_spans.size());
            for (const auto& sp : token_spans) {
                if (sp.byte_end <= emitted_bytes && sp.byte_start < emitted_bytes) {
                    emitted_completion_tokens.push_back(sp.token_id);
                    covered_bytes = std::max(covered_bytes, sp.byte_end);
                } else if (sp.byte_end > emitted_bytes) {
                    break;
                }
            }
            if (covered_bytes < emitted_bytes) {
                auto rem = tokenize(full_output.substr(covered_bytes), false, false);
                if (rem.ok()) {
                    emitted_completion_tokens.insert(
                        emitted_completion_tokens.end(), rem.value().begin(), rem.value().end());
                }
            }
        }

        GenerationResult result;
        result.model = metadata_.alias.empty() ? metadata_.id : metadata_.alias;
        result.backend_name = "gguf";
        result.text = std::move(full_output);
        result.finish_reason = finish_reason;
        result.stop_sequence_matched = matched_stop;
        result.usage.prompt_tokens = effective_prompt_tokens;
        result.usage.completion_tokens = static_cast<uint32_t>(emitted_completion_tokens.size());
        result.usage.total_tokens = result.usage.prompt_tokens + result.usage.completion_tokens;
        result.usage.cached_tokens = static_cast<uint32_t>(common_prefix);
        result.metrics.image_preprocess_ms = image_preprocess_ms;
        result.metrics.speculative_active = speculative_active;
        result.metrics.draft_proposed_tokens = spec_proposed_tokens;
        result.metrics.draft_accepted_tokens = spec_accepted_tokens;
        result.prompt_token_ids = prompt_tokens;
        result.completion_token_ids = std::move(emitted_completion_tokens);

        result.metrics.ttft_ms = got_first_token ? ttft_ms : total_ms;
        result.metrics.prompt_eval_ms = prompt_eval_ms;
        result.metrics.generation_ms = gen_ms;
        result.metrics.total_ms = total_ms;
        result.metrics.prefix_cache_reused = (common_prefix > 0);
        result.metrics.full_prefill_reason = (common_prefix > 0) ? "" : full_prefill_reason;
        result.metrics.prompt_tok_per_sec =
            (prompt_eval_ms > 0.0 && tokens_to_eval > 0)
                ? (static_cast<double>(tokens_to_eval) / (prompt_eval_ms / 1000.0))
                : 0.0;
        result.metrics.gen_tok_per_sec =
            (gen_ms > 0.0 && !result.completion_token_ids.empty())
                ? (static_cast<double>(result.completion_token_ids.size()) / (gen_ms / 1000.0))
                : 0.0;
        result.metrics.rss_bytes = current_process_rss_bytes();
        return result;
    }

    Result<EmbeddingResult> embed(
        const std::vector<std::string>& inputs,
        const CancelToken& cancel,
        std::optional<std::chrono::steady_clock::time_point> deadline) override {
        if (!opts_.embeddings) {
            return Error::make(ErrorCode::UnsupportedFeature,
                               "Model session was not loaded with embeddings enabled (--embeddings)");
        }
        const auto t_start = Clock::now();
        const int32_t n_embd = llama_model_n_embd(model_);
        const uint32_t n_ctx = llama_n_ctx(ctx_.get());
        const auto pooling = llama_pooling_type(ctx_.get());

        EmbeddingResult res;
        llama_set_embeddings(ctx_.get(), true);

        for (const auto& text : inputs) {
            if (cancel.is_cancelled()) return Error::make(ErrorCode::Cancelled, "Embedding cancelled");
            if (deadline.has_value() && Clock::now() >= *deadline) {
                return Error::make(ErrorCode::InferenceTimeout, "Embedding deadline expired");
            }
            auto toks = tokenize(text, true, true);
            if (!toks.ok()) return toks.error();
            if (toks.value().empty()) {
                return Error::make(ErrorCode::InvalidArgument, "Embedding input tokenized to 0 tokens");
            }
            if (toks.value().size() > n_ctx) {
                return Error::make(ErrorCode::ContextOverflow, "Embedding input exceeds context length");
            }
            reset_context();
            llama_batch_ext_clear(batch_.get());
            for (size_t i = 0; i < toks.value().size(); ++i) {
                int32_t idx = llama_batch_ext_add_token(batch_.get(), 0, toks.value()[i]);
                llama_pos pos = static_cast<llama_pos>(i);
                llama_batch_ext_set_pos(batch_.get(), idx, &pos);
                llama_batch_ext_set_output_embd(batch_.get(), idx, true);
            }
            const auto ptype = llama_model_has_encoder(model_) && !llama_model_has_decoder(model_)
                                   ? LLAMA_PROCESS_TYPE_ENCODE
                                   : LLAMA_PROCESS_TYPE_DECODE;
            if (llama_process(ctx_.get(), ptype, batch_.get()) != 0) {
                reset_context();
                return Error::make(ErrorCode::InferenceFailed, "Failed to compute embeddings");
            }
            const float* emb = (pooling != LLAMA_POOLING_TYPE_NONE)
                                   ? llama_get_embeddings_seq(ctx_.get(), 0)
                                   : llama_get_embeddings_ith(ctx_.get(), -1);
            if (!emb) {
                reset_context();
                return Error::make(ErrorCode::UnsupportedFeature,
                                   "Loaded model did not produce embedding vectors");
            }
            res.embeddings.emplace_back(emb, emb + n_embd);
            res.usage.prompt_tokens += static_cast<uint32_t>(toks.value().size());
        }
        res.usage.total_tokens = res.usage.prompt_tokens;
        res.metrics.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return res;
    }

    Result<void> reset_context() override {
        if (batch_) {
            llama_batch_ext_clear(batch_.get());
        }
        if (ctx_) {
            if (auto mem = llama_get_memory(ctx_.get())) {
                llama_memory_clear(mem, false);
            }
        }
        if (draft_batch_) {
            llama_batch_ext_clear(draft_batch_.get());
        }
        if (draft_ctx_) {
            if (auto dmem = llama_get_memory(draft_ctx_.get())) {
                llama_memory_clear(dmem, false);
            }
        }
        last_tokens_.clear();
        last_cache_key_ = {};
        context_used_ = 0;
        return Result<void>::success();
    }

    uint32_t context_capacity() const override {
        return ctx_ ? llama_n_ctx(ctx_.get()) : 0;
    }

    uint32_t context_used() const override {
        return context_used_;
    }

    SessionMemoryStats memory_stats() const override {
        SessionMemoryStats s;
        s.model_bytes = model_ ? llama_model_size(model_) : 0;
        s.kv_cache_bytes = ctx_ ? llama_state_get_size(ctx_.get()) : 0;
        s.total_rss_bytes = current_process_rss_bytes();
        s.context_used_tokens = context_used_;
        s.context_capacity_tokens = context_capacity();
        return s;
    }

private:
    llama_model* model_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    ModelMetadata metadata_;
    ModelLoadOptions opts_;
    std::unique_ptr<llama_context, ContextDeleter> ctx_;
    std::unique_ptr<llama_batch_ext, BatchExtDeleter> batch_;
    std::string session_id_ = "gguf-sess-0";
    CacheCompatibilityKey last_cache_key_;
    std::vector<int32_t> last_tokens_;
    uint32_t context_used_ = 0;
    uint64_t model_epoch_ = 0;
#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
    mtmd_context* mtmd_ctx_ = nullptr;
#endif
    const llama_vocab* draft_vocab_ = nullptr;
    std::unique_ptr<llama_context, ContextDeleter> draft_ctx_;
    std::unique_ptr<llama_batch_ext, BatchExtDeleter> draft_batch_;
};

// ============================================================================
// GgufBatchedSession — True multi-sequence continuous batching (n_seq_max > 1)
//
// A single dedicated worker thread owns llama_context and llama_batch_ext,
// dynamically admitting queued requests into free sequence slots (seq_id 0..N-1),
// combining chunked prefills and multi-sequence decodes into unified
// llama_process() calls, and releasing per-sequence KV slots immediately on
// completion, cancellation, or deadline expiry without disturbing other slots.
// ============================================================================
class GgufBatchedSession final : public InferenceSession {
public:
    GgufBatchedSession(
        llama_model* model,
        ModelMetadata metadata,
        ModelLoadOptions opts,
        std::unique_ptr<llama_context, ContextDeleter> ctx,
        std::unique_ptr<llama_batch_ext, BatchExtDeleter> batch,
        uint32_t max_sequences,
        uint32_t per_slot_ctx)
        : model_(model),
          vocab_(llama_model_get_vocab(model)),
          metadata_(std::move(metadata)),
          opts_(std::move(opts)),
          ctx_(std::move(ctx)),
          batch_(std::move(batch)),
          max_sequences_(max_sequences),
          per_slot_ctx_(per_slot_ctx) {
        worker_ = std::thread([this]() { worker_loop(); });
    }

    ~GgufBatchedSession() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    Result<std::vector<int32_t>> tokenize(
        const std::string& text, bool add_special, bool parse_special) override {
        if (!vocab_) return Error::make(ErrorCode::InternalError, "Vocabulary not initialized");
        if (text.size() > static_cast<size_t>(INT32_MAX / 2)) {
            return Error::make(ErrorCode::InvalidArgument, "Input text too large to tokenize");
        }
        int32_t n = llama_tokenize(
            vocab_, text.data(), static_cast<int32_t>(text.size()),
            nullptr, 0, add_special, parse_special);
        if (n == INT32_MIN) {
            return Error::make(ErrorCode::InvalidArgument, "Tokenization size overflow");
        }
        const int32_t needed = (n < 0) ? -n : n;
        std::vector<llama_token> toks(static_cast<size_t>(needed));
        int32_t actual = llama_tokenize(
            vocab_, text.data(), static_cast<int32_t>(text.size()),
            toks.data(), needed, add_special, parse_special);
        if (actual < 0) {
            return Error::make(ErrorCode::InternalError, "Tokenization failed");
        }
        toks.resize(static_cast<size_t>(actual));
        return std::vector<int32_t>(toks.begin(), toks.end());
    }

    Result<std::string> detokenize(
        const std::vector<int32_t>& tokens, bool remove_special) override {
        if (!vocab_) return Error::make(ErrorCode::InternalError, "Vocabulary not initialized");
        if (tokens.empty()) return std::string{};
        int32_t cap = static_cast<int32_t>(std::min<size_t>(tokens.size() * 8 + 64, 16 * 1024 * 1024));
        std::string buf(static_cast<size_t>(cap), '\0');
        int32_t n = llama_detokenize(
            vocab_, tokens.data(), static_cast<int32_t>(tokens.size()),
            buf.data(), cap, remove_special, false);
        if (n < 0) {
            const int32_t needed = -n;
            if (needed > 64 * 1024 * 1024) {
                return Error::make(ErrorCode::InternalError, "Detokenized text exceeds safety bound");
            }
            buf.resize(static_cast<size_t>(needed));
            n = llama_detokenize(
                vocab_, tokens.data(), static_cast<int32_t>(tokens.size()),
                buf.data(), needed, remove_special, false);
            if (n < 0) return Error::make(ErrorCode::InternalError, "Detokenization failed");
        }
        buf.resize(static_cast<size_t>(n));
        return buf;
    }

    Result<std::string> apply_chat_template(
        const std::vector<Message>& messages,
        bool add_generation_prompt,
        const std::string& override_template) override {
        const char* tmpl = override_template.empty()
                               ? llama_model_chat_template(model_, nullptr)
                               : override_template.c_str();
        if (!tmpl || *tmpl == '\0') {
            return Error::make(ErrorCode::UnsupportedFeature,
                               "Model does not contain an embedded GGUF chat template");
        }
        std::vector<std::string> roles;
        std::vector<std::string> contents;
        roles.reserve(messages.size());
        contents.reserve(messages.size());
        std::vector<llama_chat_message> cmsgs;
        cmsgs.reserve(messages.size());
        for (const auto& m : messages) {
            roles.emplace_back(m.role == Role::Developer ? "system" : role_name(m.role));
            contents.emplace_back(m.content);
            cmsgs.push_back(llama_chat_message{roles.back().c_str(), contents.back().c_str()});
        }
        int32_t needed = llama_chat_apply_template(
            tmpl, cmsgs.data(), cmsgs.size(), add_generation_prompt, nullptr, 0);
        if (needed < 0) {
            return Error::make(ErrorCode::UnsupportedFeature,
                               "llama_chat_apply_template does not support this Jinja template format");
        }
        std::string out(static_cast<size_t>(needed) + 1, '\0');
        int32_t written = llama_chat_apply_template(
            tmpl, cmsgs.data(), cmsgs.size(), add_generation_prompt,
            out.data(), static_cast<int32_t>(out.size()));
        if (written < 0) {
            return Error::make(ErrorCode::InternalError, "Failed to apply GGUF chat template");
        }
        out.resize(static_cast<size_t>(written));
        return out;
    }

    Result<GenerationResult> generate_prompt(
        const std::string& formatted_prompt,
        const SamplingParams& sampling,
        const CancelToken& cancel,
        const StreamCallback& on_event,
        const SessionGenerateOptions& gen_opts) override {

        if (!gen_opts.images.empty()) {
            return Error::make(
                ErrorCode::UnsupportedFeature,
                "Multimodal vision inputs are not supported in continuous batching mode (max_parallel_sequences > 1)");
        }
        if (cancel.is_cancelled()) {
            const auto code = cancel.is_client_disconnected() ? ErrorCode::ClientDisconnected : ErrorCode::Cancelled;
            return Error::make(code, "Generation cancelled");
        }
        if (gen_opts.deadline.has_value() && Clock::now() >= *gen_opts.deadline) {
            return Error::make(ErrorCode::InferenceTimeout, "Inference deadline expired before tokenization");
        }

        // Tokenize on caller thread (read-only vocab_)
        bool effective_add_bos = gen_opts.add_bos;
        if (effective_add_bos && vocab_) {
            const llama_token bos_tok = llama_vocab_bos(vocab_);
            if (bos_tok != LLAMA_TOKEN_NULL) {
                char bos_buf[64];
                int32_t blen = llama_token_to_piece(vocab_, bos_tok, bos_buf, sizeof(bos_buf), 0, true);
                if (blen > 0 && blen < static_cast<int32_t>(sizeof(bos_buf))) {
                    std::string_view bos_sv(bos_buf, static_cast<size_t>(blen));
                    if (formatted_prompt.size() >= bos_sv.size() &&
                        formatted_prompt.compare(0, bos_sv.size(), bos_sv) == 0) {
                        effective_add_bos = false;
                    }
                }
            }
        }
        auto tok_res = tokenize(formatted_prompt, effective_add_bos, true);
        if (!tok_res.ok()) return tok_res.error();
        if (tok_res.value().empty()) {
            return Error::make(ErrorCode::InvalidArgument, "Prompt tokenized to zero tokens");
        }

        // Enforce per-slot context budget
        ContextManager ctx_mgr(
            static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_ctx_train(model_))),
            per_slot_ctx_,
            opts_.overflow_policy,
            false);
        auto budget_res = ctx_mgr.check_budget(
            static_cast<uint32_t>(tok_res.value().size()),
            static_cast<uint32_t>(sampling.max_tokens),
            1);
        if (!budget_res.ok()) return budget_res.error();

        auto req = std::make_shared<BatchedRequest>();
        req->prompt_tokens = std::move(tok_res.value());
        req->sampling = sampling;
        req->effective_max_tokens = budget_res.value().available_output_tokens;
        req->cancel = cancel;
        req->on_event = on_event;
        req->deadline = gen_opts.deadline;
        req->t_req_start = Clock::now();

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                return Error::make(ErrorCode::ServerShuttingDown, "Batched session is shutting down");
            }
            pending_.push_back(req);
        }
        cv_.notify_one();

        std::unique_lock<std::mutex> dlk(req->done_mu);
        req->done_cv.wait(dlk, [&] { return req->finished; });
        return std::move(req->result);
    }

    Result<EmbeddingResult> embed(
        const std::vector<std::string>&,
        const CancelToken&,
        std::optional<std::chrono::steady_clock::time_point>) override {
        return Error::make(
            ErrorCode::UnsupportedFeature,
            "Embeddings are not supported in continuous batching mode (max_parallel_sequences > 1)");
    }

    Result<void> reset_context() override {
        // Batched sequences clean up their own seq_id KV entries on completion.
        return Result<void>::success();
    }

    uint32_t context_capacity() const override { return per_slot_ctx_; }
    uint32_t context_used() const override { return active_tokens_.load(std::memory_order_relaxed); }

    SessionMemoryStats memory_stats() const override {
        SessionMemoryStats s;
        s.model_bytes = model_ ? llama_model_size(model_) : 0;
        s.kv_cache_bytes = ctx_ ? llama_state_get_size(ctx_.get()) : 0;
        s.total_rss_bytes = current_process_rss_bytes();
        s.context_used_tokens = active_tokens_.load(std::memory_order_relaxed);
        s.context_capacity_tokens = per_slot_ctx_ * max_sequences_;
        return s;
    }

private:
    struct BatchedRequest {
        std::vector<int32_t> prompt_tokens;
        SamplingParams sampling;
        uint32_t effective_max_tokens = 0;
        CancelToken cancel;
        StreamCallback on_event;
        std::optional<Clock::time_point> deadline;
        Clock::time_point t_req_start;

        std::mutex done_mu;
        std::condition_variable done_cv;
        bool finished = false;
        Result<GenerationResult> result = Error::make(ErrorCode::InternalError, "Unfinished");

        void complete(Result<GenerationResult> res) {
            {
                std::lock_guard<std::mutex> lk(done_mu);
                if (finished) return;
                result = std::move(res);
                finished = true;
            }
            done_cv.notify_all();
        }
    };

    struct SeqSlot {
        llama_seq_id seq_id = 0;
        std::shared_ptr<BatchedRequest> req;
        size_t prompt_offset = 0;
        llama_pos cur_pos = 0;
        bool prefill_done = false;
        std::unique_ptr<llama_sampler, SamplerDeleter> smpl;
        StreamingUtf8Decoder utf8;
        std::string full_output;
        std::string pending_emit;
        size_t max_stop_len = 0;
        std::vector<int32_t> committed_tokens;
        uint32_t generated_count = 0;
        llama_token next_token = LLAMA_TOKEN_NULL;
        Clock::time_point t_prefill_start;
        Clock::time_point t_prefill_end;
        Clock::time_point t_gen_start;
        double ttft_ms = 0.0;
        bool got_first_token = false;
        int32_t batch_idx = -1;

        void reset() {
            req.reset();
            prompt_offset = 0;
            cur_pos = 0;
            prefill_done = false;
            smpl.reset();
            utf8 = StreamingUtf8Decoder{};
            full_output.clear();
            pending_emit.clear();
            max_stop_len = 0;
            committed_tokens.clear();
            generated_count = 0;
            next_token = LLAMA_TOKEN_NULL;
            ttft_ms = 0.0;
            got_first_token = false;
            batch_idx = -1;
        }
    };

    static std::string decode_token_piece(const llama_vocab* vocab, llama_token tok) {
        char piece_buf[256];
        int32_t n_piece = llama_token_to_piece(vocab, tok, piece_buf, sizeof(piece_buf), 0, false);
        if (n_piece < 0) {
            std::string raw(static_cast<size_t>(-n_piece), '\0');
            n_piece = llama_token_to_piece(vocab, tok, raw.data(), -n_piece, 0, false);
            if (n_piece > 0) raw.resize(static_cast<size_t>(n_piece));
            else raw.clear();
            return raw;
        }
        if (n_piece > 0) {
            return std::string(piece_buf, static_cast<size_t>(n_piece));
        }
        int32_t sp_len = llama_token_to_piece(vocab, tok, piece_buf, sizeof(piece_buf), 0, true);
        if (sp_len > 0 && sp_len < static_cast<int32_t>(sizeof(piece_buf))) {
            std::string_view sp(piece_buf, static_cast<size_t>(sp_len));
            if (sp == "<think>" || sp == "</think>" ||
                sp == "<thought>" || sp == "</thought>" ||
                sp == "<|channel>" || sp == "<channel|>" ||
                sp == "<tool_call>" || sp == "</tool_call>" ||
                sp == "<function_call>" || sp == "</function_call>") {
                return std::string(sp);
            }
        }
        return {};
    }

    Result<std::unique_ptr<llama_sampler, SamplerDeleter>> make_sampler(const SamplingParams& sampling) {
        auto sparams = llama_sampler_chain_default_params();
        sparams.no_perf = true;
        std::unique_ptr<llama_sampler, SamplerDeleter> smpl(llama_sampler_chain_init(sparams));
        if (!smpl) {
            return Error::make(ErrorCode::InternalError, "Failed to initialize llama sampler chain");
        }
        if (!sampling.gbnf_grammar.empty()) {
            llama_sampler* grm = llama_sampler_init_grammar(vocab_, sampling.gbnf_grammar.c_str(), "root");
            if (!grm) {
                return Error::make(ErrorCode::InvalidArgument,
                                   "Failed to compile GBNF grammar for structured generation");
            }
            llama_sampler_chain_add(smpl.get(), grm);
        }
        if (sampling.repeat_penalty != 1.0f || sampling.frequency_penalty != 0.0f || sampling.presence_penalty != 0.0f) {
            llama_sampler_chain_add(
                smpl.get(),
                llama_sampler_init_penalties(
                    llama_vocab_n_tokens(vocab_),
                    sampling.repeat_last_n,
                    sampling.repeat_penalty,
                    sampling.frequency_penalty,
                    sampling.presence_penalty));
        }
        if (sampling.temperature <= 0.0f) {
            llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());
        } else {
            if (sampling.top_k > 0) llama_sampler_chain_add(smpl.get(), llama_sampler_init_top_k(sampling.top_k));
            if (sampling.top_p < 1.0f) llama_sampler_chain_add(smpl.get(), llama_sampler_init_top_p(sampling.top_p, 1));
            if (sampling.min_p > 0.0f) llama_sampler_chain_add(smpl.get(), llama_sampler_init_min_p(sampling.min_p, 1));
            llama_sampler_chain_add(smpl.get(), llama_sampler_init_temp(sampling.temperature));
            uint32_t seed = sampling.seed.has_value() ? *sampling.seed : std::random_device{}();
            llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(seed));
        }
        return smpl;
    }

    void worker_loop() {
        std::vector<SeqSlot> slots(max_sequences_);
        for (uint32_t i = 0; i < max_sequences_; ++i) {
            slots[i].seq_id = static_cast<llama_seq_id>(i);
        }
        const uint32_t n_batch = llama_n_batch(ctx_.get());
        llama_memory_t mem = llama_get_memory(ctx_.get());

        auto release_slot = [&](SeqSlot& slot) {
            if (mem) {
                llama_memory_seq_rm(mem, slot.seq_id, -1, -1);
            }
            slot.reset();
        };

        auto finish_slot_ok = [&](SeqSlot& slot, FinishReason reason, const std::string& matched_stop) {
            // Flush any remaining holdback / UTF-8 tail
            std::string tail = slot.utf8.flush();
            if (!tail.empty()) slot.pending_emit += tail;
            if (!slot.pending_emit.empty() && reason != FinishReason::Cancelled) {
                slot.full_output += slot.pending_emit;
                if (slot.req->on_event) {
                    GenerationEvent ev;
                    ev.type = GenerationEventType::TextDelta;
                    ev.text = slot.pending_emit;
                    if (!slot.req->on_event(ev)) {
                        slot.req->cancel.cancel();
                        reason = FinishReason::Cancelled;
                    }
                }
                slot.pending_emit.clear();
            }

            if (reason == FinishReason::Cancelled || slot.req->cancel.is_cancelled()) {
                const auto code = slot.req->cancel.is_client_disconnected()
                                      ? ErrorCode::ClientDisconnected
                                      : ErrorCode::Cancelled;
                slot.req->complete(Error::make(code, "Generation cancelled"));
                release_slot(slot);
                return;
            }

            const auto t_end = Clock::now();
            GenerationResult res;
            res.model = metadata_.alias.empty() ? metadata_.id : metadata_.alias;
            res.backend_name = "gguf";
            res.text = std::move(slot.full_output);
            res.finish_reason = reason;
            res.stop_sequence_matched = matched_stop;
            res.prompt_token_ids = slot.req->prompt_tokens;
            res.completion_token_ids = std::move(slot.committed_tokens);
            res.usage.prompt_tokens = static_cast<uint32_t>(slot.req->prompt_tokens.size());
            res.usage.completion_tokens = slot.generated_count;
            res.usage.total_tokens = res.usage.prompt_tokens + res.usage.completion_tokens;
            res.metrics.prompt_eval_ms =
                std::chrono::duration<double, std::milli>(slot.t_prefill_end - slot.t_prefill_start).count();
            res.metrics.generation_ms =
                std::chrono::duration<double, std::milli>(t_end - slot.t_gen_start).count();
            res.metrics.total_ms =
                std::chrono::duration<double, std::milli>(t_end - slot.req->t_req_start).count();
            res.metrics.ttft_ms = slot.ttft_ms;
            res.metrics.prompt_tok_per_sec =
                res.metrics.prompt_eval_ms > 0.0
                    ? (static_cast<double>(res.usage.prompt_tokens) * 1000.0 / res.metrics.prompt_eval_ms)
                    : 0.0;
            res.metrics.gen_tok_per_sec =
                res.metrics.generation_ms > 0.0
                    ? (static_cast<double>(res.usage.completion_tokens) * 1000.0 / res.metrics.generation_ms)
                    : 0.0;
            res.metrics.rss_bytes = current_process_rss_bytes();
            res.metrics.prefix_cache_reused = false;
            res.metrics.full_prefill_reason = "continuous_batching";

            slot.req->complete(std::move(res));
            release_slot(slot);
        };

        while (true) {
            // 1. Check active count & admit queued requests into free slots
            size_t active_count = 0;
            for (const auto& s : slots) {
                if (s.req) ++active_count;
            }
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (active_count == 0 && pending_.empty()) {
                    cv_.wait(lk, [&] { return stop_ || !pending_.empty(); });
                }
                if (stop_ && active_count == 0) {
                    while (!pending_.empty()) {
                        auto r = std::move(pending_.front());
                        pending_.pop_front();
                        r->complete(Error::make(ErrorCode::ServerShuttingDown, "Batched session stopped"));
                    }
                    break;
                }
                for (auto& slot : slots) {
                    if (slot.req || pending_.empty()) continue;
                    auto req = std::move(pending_.front());
                    pending_.pop_front();
                    lk.unlock();

                    auto smpl_res = make_sampler(req->sampling);
                    if (!smpl_res.ok()) {
                        req->complete(smpl_res.error());
                    } else {
                        if (mem) llama_memory_seq_rm(mem, slot.seq_id, -1, -1);
                        slot.req = std::move(req);
                        slot.smpl = std::move(smpl_res.value());
                        slot.t_prefill_start = Clock::now();
                        for (const auto& st : slot.req->sampling.stop_sequences) {
                            slot.max_stop_len = std::max(slot.max_stop_len, st.size());
                        }
                        ++active_count;
                    }
                    lk.lock();
                }
            }

            if (active_count == 0) continue;

            // 2. Evict cancelled or expired slots before building the batch
            uint32_t total_used = 0;
            for (auto& slot : slots) {
                if (!slot.req) continue;
                if (slot.req->cancel.is_cancelled()) {
                    const auto code = slot.req->cancel.is_client_disconnected()
                                          ? ErrorCode::ClientDisconnected
                                          : ErrorCode::Cancelled;
                    slot.req->complete(Error::make(code, "Generation cancelled"));
                    release_slot(slot);
                    continue;
                }
                if (slot.req->deadline.has_value() && Clock::now() >= *slot.req->deadline) {
                    slot.req->complete(Error::make(ErrorCode::InferenceTimeout, "Inference deadline expired"));
                    release_slot(slot);
                    continue;
                }
                total_used += static_cast<uint32_t>(slot.cur_pos);
            }
            active_tokens_.store(total_used, std::memory_order_relaxed);

            // 3. Build one unified llama_batch_ext combining decode tokens + chunked prefills
            llama_batch_ext_clear(batch_.get());
            uint32_t tokens_in_batch = 0;

            // Decode slots first (1 token each, guaranteed low-latency progress)
            for (auto& slot : slots) {
                slot.batch_idx = -1;
                if (!slot.req || !slot.prefill_done) continue;
                if (tokens_in_batch >= n_batch) break;
                int32_t idx = llama_batch_ext_add_token(batch_.get(), slot.seq_id, slot.next_token);
                if (idx < 0) break;
                const llama_pos pos = slot.cur_pos++;
                llama_batch_ext_set_pos(batch_.get(), idx, &pos);
                llama_batch_ext_set_output_logits(batch_.get(), idx, true);
                slot.batch_idx = idx;
                ++tokens_in_batch;
            }

            // Fill remaining batch capacity with prefill chunks from prefilling slots
            for (auto& slot : slots) {
                if (!slot.req || slot.prefill_done) continue;
                if (tokens_in_batch >= n_batch) break;
                const uint32_t remaining_batch = n_batch - tokens_in_batch;
                const size_t remaining_prompt = slot.req->prompt_tokens.size() - slot.prompt_offset;
                const size_t chunk = std::min<size_t>(remaining_prompt, remaining_batch);
                for (size_t i = 0; i < chunk; ++i) {
                    const size_t tok_i = slot.prompt_offset + i;
                    int32_t idx = llama_batch_ext_add_token(batch_.get(), slot.seq_id, slot.req->prompt_tokens[tok_i]);
                    if (idx < 0) break;
                    const llama_pos pos = slot.cur_pos++;
                    llama_batch_ext_set_pos(batch_.get(), idx, &pos);
                    const bool is_last = (tok_i + 1 == slot.req->prompt_tokens.size());
                    llama_batch_ext_set_output_logits(batch_.get(), idx, is_last);
                    if (is_last) {
                        slot.batch_idx = idx;
                    }
                    ++tokens_in_batch;
                }
                slot.prompt_offset += chunk;
                if (slot.prompt_offset >= slot.req->prompt_tokens.size()) {
                    slot.t_prefill_end = Clock::now();
                    slot.t_gen_start = slot.t_prefill_end;
                }
            }

            if (tokens_in_batch == 0) continue;

            // 4. Execute single batched forward pass for ALL active sequences
            const int32_t rc = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
            if (rc != 0) {
                for (auto& slot : slots) {
                    if (!slot.req) continue;
                    slot.req->complete(Error::make(
                        ErrorCode::InferenceFailed,
                        "Batched llama_process failed (rc=" + std::to_string(rc) + ")"));
                    release_slot(slot);
                }
                if (mem) llama_memory_clear(mem, false);
                continue;
            }

            // 5. Sample next token for every slot that produced logits in this batch
            for (auto& slot : slots) {
                if (!slot.req || slot.batch_idx < 0) continue;
                if (slot.req->effective_max_tokens == 0) {
                    finish_slot_ok(slot, FinishReason::Length, {});
                    continue;
                }
                const llama_token tok = llama_sampler_sample(slot.smpl.get(), ctx_.get(), slot.batch_idx);
                if (!slot.got_first_token) {
                    slot.ttft_ms = std::chrono::duration<double, std::milli>(
                                       Clock::now() - slot.req->t_req_start)
                                       .count();
                    slot.got_first_token = true;
                }
                if (llama_vocab_is_eog(vocab_, tok)) {
                    finish_slot_ok(slot, FinishReason::Stop, {});
                    continue;
                }

                const std::string raw_piece = decode_token_piece(vocab_, tok);
                const std::string decoded = slot.utf8.push(raw_piece);
                slot.pending_emit += decoded;
                slot.committed_tokens.push_back(tok);
                ++slot.generated_count;

                // Stop sequence check
                bool hit_stop = false;
                size_t earliest_pos = std::string::npos;
                std::string matched_stop;
                for (const auto& stop : slot.req->sampling.stop_sequences) {
                    if (stop.empty()) continue;
                    size_t pos = slot.pending_emit.find(stop);
                    if (pos != std::string::npos && (earliest_pos == std::string::npos || pos < earliest_pos)) {
                        earliest_pos = pos;
                        matched_stop = stop;
                        hit_stop = true;
                    }
                }
                if (hit_stop) {
                    std::string safe_chunk = slot.pending_emit.substr(0, earliest_pos);
                    slot.pending_emit.clear();
                    if (!safe_chunk.empty()) {
                        slot.full_output += safe_chunk;
                        if (slot.req->on_event) {
                            GenerationEvent ev;
                            ev.type = GenerationEventType::TextDelta;
                            ev.text = safe_chunk;
                            if (!slot.req->on_event(ev)) {
                                slot.req->cancel.cancel();
                            }
                        }
                    }
                    finish_slot_ok(slot, FinishReason::Stop, matched_stop);
                    continue;
                }

                // Stream safe prefix outside stop-sequence holdback
                if (slot.pending_emit.size() > slot.max_stop_len) {
                    const size_t emit_len = slot.pending_emit.size() - slot.max_stop_len;
                    std::string chunk = slot.pending_emit.substr(0, emit_len);
                    slot.pending_emit.erase(0, emit_len);
                    slot.full_output += chunk;
                    if (slot.req->on_event) {
                        GenerationEvent ev;
                        ev.type = GenerationEventType::TextDelta;
                        ev.text = chunk;
                        if (!slot.req->on_event(ev)) {
                            slot.req->cancel.cancel();
                            finish_slot_ok(slot, FinishReason::Cancelled, {});
                            continue;
                        }
                    }
                }

                if (slot.generated_count >= slot.req->effective_max_tokens ||
                    static_cast<uint32_t>(slot.cur_pos) >= per_slot_ctx_) {
                    finish_slot_ok(slot, FinishReason::Length, {});
                    continue;
                }

                slot.next_token = tok;
                slot.prefill_done = true;
            }
        }
    }

    llama_model* model_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    ModelMetadata metadata_;
    ModelLoadOptions opts_;
    std::unique_ptr<llama_context, ContextDeleter> ctx_;
    std::unique_ptr<llama_batch_ext, BatchExtDeleter> batch_;
    uint32_t max_sequences_ = 1;
    uint32_t per_slot_ctx_ = 4096;

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<BatchedRequest>> pending_;
    bool stop_ = false;
    std::atomic<uint32_t> active_tokens_{0};
    std::thread worker_;
};

class GgufBackend final : public InferenceBackend {
public:
    ~GgufBackend() override { shutdown(); }

    BackendType type() const noexcept override { return BackendType::GGUF; }
    std::string name() const override { return "gguf"; }

    Result<void> initialize() override {
        if (initialized_) return Result<void>::success();
        acquire_llama_backend();
        initialized_ = true;
        return Result<void>::success();
    }

    void shutdown() override {
        unload_model();
        if (initialized_) {
            release_llama_backend();
            initialized_ = false;
        }
    }

    std::vector<DeviceInfo> discover_devices() const override {
        std::vector<DeviceInfo> devices;
        const size_t count = ggml_backend_dev_count();
        for (size_t i = 0; i < count; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!dev) continue;
            const char* dname = ggml_backend_dev_name(dev);
            const char* desc = ggml_backend_dev_description(dev);
            // Skip unusable/uninitialized GPU devices (e.g., restricted environments without Metal/GPU access)
            if ((!dname || *dname == '\0') && (!desc || *desc == '\0')) continue;
            DeviceInfo info;
            info.id = (dname && *dname) ? dname : ("dev_" + std::to_string(i));
            info.name = (desc && *desc) ? desc : info.id;
            info.type = dev_type_str(ggml_backend_dev_type(dev));

            std::string lower_id = info.id;
            std::transform(lower_id.begin(), lower_id.end(), lower_id.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (lower_id.find("metal") != std::string::npos || lower_id.find("mtl") != std::string::npos) {
                info.backend = "Metal";
                info.vendor = "Apple";
                info.unified_memory = true;
            } else if (lower_id.find("cuda") != std::string::npos) {
                info.backend = "CUDA";
                info.vendor = "NVIDIA";
            } else if (lower_id.find("vulkan") != std::string::npos) {
                info.backend = "Vulkan";
                info.vendor = "Vulkan";
            } else if (lower_id.find("rocm") != std::string::npos || lower_id.find("hip") != std::string::npos) {
                info.backend = "HIP/ROCm";
                info.vendor = "AMD";
            } else if (lower_id.find("sycl") != std::string::npos) {
                info.backend = "SYCL";
                info.vendor = "Intel";
            } else {
                info.backend = "CPU";
                info.vendor = "Host";
            }

            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            info.memory_free_bytes = free_b;
            info.memory_total_bytes = total_b;
            devices.push_back(std::move(info));
        }
        return devices;
    }

    BackendCapabilities capabilities() const override {
        BackendCapabilities c;
        c.backend_name = "gguf (llama.cpp)";
        c.backend_version = llama_version() ? llama_version() : "unknown";
        c.available = true;
        c.supports_streaming = true;
        c.supports_gpu_offload = llama_supports_gpu_offload();
        c.supports_multi_gpu = llama_max_devices() > 1;
        c.supports_mmap = llama_supports_mmap();
        c.supports_mlock = llama_supports_mlock();
        c.supports_flash_attention = true;
        c.supports_kv_quantization = true;
        c.supports_context_shift = true;
        c.supports_prefix_cache = true;
        c.supports_structured_output = true;
        c.supports_native_json_schema = false;
        c.supports_grammar = true;
        c.supports_tool_calling = true;
        c.supports_embeddings = true;
        c.supports_speculative_decoding = (draft_model_ != nullptr);
        c.supports_cancellation = true;
        c.max_parallel_sessions = active_parallel_sequences_;
        c.supports_simultaneous_generation = (active_parallel_sequences_ > 1);
        c.supports_multiple_contexts = false;
        c.supports_continuous_batching = (active_parallel_sequences_ > 1);
        c.continuous_batching_capacity = active_parallel_sequences_;
        c.requires_serialized_execution = (active_parallel_sequences_ <= 1);
        for (const auto& d : discover_devices()) {
            c.supported_devices.push_back(d.id + " (" + d.name + ")");
        }
        return c;
    }

    Result<ModelMetadata> inspect_model(const std::string& path) const override {
        return inspect_gguf_file(path);
    }

    Result<MemoryEstimate> estimate_memory(
        const ModelMetadata& meta,
        const ModelLoadOptions& opts,
        uint32_t parallel_sessions) const override {
        return estimate_model_memory(meta, opts, parallel_sessions);
    }

    Result<ModelMetadata> load_model(
        const std::string& path,
        const ModelLoadOptions& opts) override {
        if (!initialized_) {
            auto r = initialize();
            if (!r.ok()) return r.error();
        }

        // Validate shards & metadata before allocating anything
        auto meta_res = inspect_gguf_file(path);
        if (!meta_res.ok()) return meta_res.error();
        ModelMetadata meta = meta_res.value();

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = opts.gpu_layers; // negative => all layers in llama.cpp v1.1.1

        if (opts.use_mmap && opts.use_mlock) mparams.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK;
        else if (opts.use_mmap)              mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
        else if (opts.use_mlock)             mparams.load_mode = LLAMA_LOAD_MODE_MLOCK;
        else                                 mparams.load_mode = LLAMA_LOAD_MODE_NONE;

        std::vector<ggml_backend_dev_t> selected_devs;
        if (opts.gpu_layers == 0 && (opts.device.empty() || opts.device == "auto")) {
            if (auto cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
                selected_devs.push_back(cpu_dev);
                selected_devs.push_back(nullptr);
                mparams.devices = selected_devs.data();
            }
        } else if (!opts.device.empty() && opts.device != "auto") {
            ggml_backend_dev_t dev = ggml_backend_dev_by_name(opts.device.c_str());
            if (!dev) {
                // Case-insensitive substring fallback among registered devices
                std::string want = opts.device;
                std::transform(want.begin(), want.end(), want.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                const size_t n = ggml_backend_dev_count();
                for (size_t i = 0; i < n; ++i) {
                    auto d = ggml_backend_dev_get(i);
                    std::string dn = ggml_backend_dev_name(d) ? ggml_backend_dev_name(d) : "";
                    std::transform(dn.begin(), dn.end(), dn.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if (dn == want || dn.find(want) != std::string::npos) {
                        dev = d;
                        break;
                    }
                }
            }
            if (!dev) {
                return Error::make(
                    ErrorCode::InvalidArgument,
                    "Requested device '" + opts.device + "' is not available (refusing silent fallback)",
                    "Run 'llminfer devices' to see available devices", "device");
            }
            selected_devs.push_back(dev);
            selected_devs.push_back(nullptr);
            mparams.devices = selected_devs.data();
        }

        if (!opts.tensor_split.empty()) {
            mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;
            mparams.tensor_split = opts.tensor_split.data();
        }

        unload_model();
        const auto t0 = Clock::now();
        llama_model* raw_model = llama_model_load_from_file(meta.path.c_str(), mparams);
        const auto t1 = Clock::now();
        last_load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (!raw_model) {
            return Error::make(
                ErrorCode::ModelLoadFailed,
                "Failed to load GGUF model via llama.cpp: " + meta.path,
                "Check available memory, device compatibility, and model integrity");
        }

        model_.reset(raw_model);

        // Enrich metadata from live llama_model
        meta.context_length = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_ctx_train(model_.get())));
        meta.embedding_length = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_embd(model_.get())));
        meta.layer_count = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_layer(model_.get())));
        meta.head_count = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_head(model_.get())));
        meta.head_count_kv = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_head_kv(model_.get())));
        if (const auto* v = llama_model_get_vocab(model_.get())) {
            meta.vocab_size = static_cast<uint32_t>(std::max<int32_t>(0, llama_vocab_n_tokens(v)));
        }
        meta.parameter_count = llama_model_n_params(model_.get());
        if (const char* tmpl = llama_model_chat_template(model_.get(), nullptr); tmpl && *tmpl) {
            meta.chat_template = tmpl;
            meta.has_chat_template = true;
        }
        if (!opts.mmproj_path.empty()) {
#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
            mtmd_helper_log_set(llama_log_bridge, nullptr);
            mtmd_context_params mp = mtmd_context_params_default();
            mp.use_gpu = opts.mmproj_use_gpu && (opts.gpu_layers != 0);
            mp.n_threads = (opts.threads > 0) ? opts.threads : 4;
            mp.print_timings = false;
            mtmd_context* raw_mtmd = mtmd_init_from_file(opts.mmproj_path.c_str(), model_.get(), mp);
            if (!raw_mtmd) {
                unload_model();
                return Error::make(
                    ErrorCode::ModelLoadFailed,
                    "Failed to initialize multimodal projector (mmproj): " + opts.mmproj_path,
                    "Verify the mmproj file matches the selected model architecture");
            }
            if (!mtmd_support_vision(raw_mtmd)) {
                mtmd_free(raw_mtmd);
                unload_model();
                return Error::make(
                    ErrorCode::ModelInvalid,
                    "Loaded multimodal projector does not support vision inputs: " + opts.mmproj_path);
            }
            mtmd_ctx_.reset(raw_mtmd);
            meta.supports_vision = true;
            meta.mmproj_path = opts.mmproj_path;
#else
            unload_model();
            return Error::make(
                ErrorCode::UnsupportedFeature,
                "Multimodal projector requested, but this binary was compiled without libmtmd support");
#endif
        }
        if (!opts.draft_model_path.empty()) {
            auto draft_meta = inspect_gguf_file(opts.draft_model_path);
            if (!draft_meta.ok()) {
                unload_model();
                return draft_meta.error();
            }
            llama_model* raw_draft = llama_model_load_from_file(draft_meta.value().path.c_str(), mparams);
            if (!raw_draft) {
                unload_model();
                return Error::make(
                    ErrorCode::ModelLoadFailed,
                    "Failed to load speculative draft GGUF model: " + opts.draft_model_path);
            }
            const llama_vocab* tv = llama_model_get_vocab(model_.get());
            const llama_vocab* dv = llama_model_get_vocab(raw_draft);
            auto vocabs_compatible = [](const llama_vocab* a, const llama_vocab* b) -> bool {
                if (!a || !b) return false;
                const int32_t na = llama_vocab_n_tokens(a);
                const int32_t nb = llama_vocab_n_tokens(b);
                if (na <= 0 || na != nb) return false;
                if (llama_vocab_type(a) != llama_vocab_type(b)) return false;
                if (llama_vocab_bos(a) != llama_vocab_bos(b) ||
                    llama_vocab_eos(a) != llama_vocab_eos(b) ||
                    llama_vocab_eot(a) != llama_vocab_eot(b)) {
                    return false;
                }
                // Verify token text, EOG status, and attributes across head, tail, and stride samples
                const int32_t step = std::max<int32_t>(1, na / 256);
                auto check_id = [&](llama_token tid) -> bool {
                    if (llama_vocab_is_eog(a, tid) != llama_vocab_is_eog(b, tid)) return false;
                    if (llama_vocab_get_attr(a, tid) != llama_vocab_get_attr(b, tid)) return false;
                    const char* ta = llama_vocab_get_text(a, tid);
                    const char* tb = llama_vocab_get_text(b, tid);
                    if ((ta == nullptr) != (tb == nullptr)) return false;
                    if (ta && std::strcmp(ta, tb) != 0) return false;
                    return true;
                };
                for (int32_t i = 0; i < std::min<int32_t>(na, 64); ++i) {
                    if (!check_id(i)) return false;
                }
                for (int32_t i = std::max<int32_t>(0, na - 64); i < na; ++i) {
                    if (!check_id(i)) return false;
                }
                for (int32_t i = 0; i < na; i += step) {
                    if (!check_id(i)) return false;
                }
                return true;
            };
            if (!vocabs_compatible(tv, dv)) {
                llama_model_free(raw_draft);
                unload_model();
                return Error::make(
                    ErrorCode::ModelInvalid,
                    "Speculative draft model vocabulary/tokenizer is incompatible with target model",
                    "Target and draft models must share identical vocabulary type, size, special tokens, and token-ID mappings");
            }
            draft_model_.reset(raw_draft);
        }
        loaded_meta_ = meta;
        const bool can_batch = (opts.max_parallel_sequences > 1 &&
                                opts.mmproj_path.empty() &&
                                opts.draft_model_path.empty() &&
                                !opts.embeddings);
        active_parallel_sequences_ = can_batch ? std::min<uint32_t>(opts.max_parallel_sequences, 16) : 1;
        ++model_epoch_;
        return meta;
    }

    Result<void> unload_model() override {
#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
        mtmd_ctx_.reset();
#endif
        draft_model_.reset();
        model_.reset();
        loaded_meta_.reset();
        active_parallel_sequences_ = 1;
        ++model_epoch_;
        return Result<void>::success();
    }

    bool is_model_loaded() const override { return model_ != nullptr; }

    const ModelMetadata* loaded_model_metadata() const override {
        return loaded_meta_.has_value() ? &(*loaded_meta_) : nullptr;
    }

    double last_model_load_ms() const override { return last_load_ms_; }

    Result<std::unique_ptr<InferenceSession>> create_session(const ModelLoadOptions& opts) override {
        if (!model_ || !loaded_meta_) {
            return Error::make(ErrorCode::SessionCreateFailed, "No GGUF model is currently loaded");
        }

        llama_context_params cparams = llama_context_default_params();
        const uint32_t model_ctx = loaded_meta_->context_length > 0 ? loaded_meta_->context_length : 4096;
        const bool use_batching = (opts.max_parallel_sequences > 1 &&
                                   opts.mmproj_path.empty() &&
                                   opts.draft_model_path.empty() &&
                                   !opts.embeddings);
        const uint32_t n_seq = use_batching ? std::min<uint32_t>(opts.max_parallel_sequences, 16) : 1;
        const uint32_t per_slot_ctx = (opts.context_size > 0) ? opts.context_size : std::min<uint32_t>(model_ctx, 8192);
        cparams.n_ctx = per_slot_ctx * n_seq;
        cparams.n_batch = std::min<uint32_t>(std::max<uint32_t>(opts.batch_size, n_seq * 64), cparams.n_ctx);
        cparams.n_ubatch = std::min<uint32_t>(opts.microbatch_size, cparams.n_batch);
        cparams.n_seq_max = n_seq;
        active_parallel_sequences_ = n_seq;

        const uint32_t hw_threads = std::max<uint32_t>(1, std::thread::hardware_concurrency());
        cparams.n_threads = (opts.threads > 0) ? opts.threads : static_cast<int32_t>(std::min<uint32_t>(hw_threads, 8));
        cparams.n_threads_batch = (opts.threads_batch > 0) ? opts.threads_batch : static_cast<int32_t>(hw_threads);

        switch (opts.flash_attention) {
            case FlashAttentionMode::Auto:     cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO; break;
            case FlashAttentionMode::Enabled:  cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; break;
            case FlashAttentionMode::Disabled: cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; break;
        }
        cparams.type_k = parse_kv_ggml_type(opts.kv_cache_type_k);
        cparams.type_v = parse_kv_ggml_type(opts.kv_cache_type_v);
        cparams.embeddings = opts.embeddings;
        cparams.no_perf = false;
        if (opts.gpu_layers == 0) {
            cparams.offload_kqv = false;
            cparams.op_offload = false;
        }

        std::unique_ptr<llama_context, ContextDeleter> ctx(llama_init_from_model(model_.get(), cparams));
        if (!ctx) {
            return Error::make(
                ErrorCode::OutOfMemory,
                "Failed to allocate llama_context (ctx_size=" + std::to_string(cparams.n_ctx) + ")",
                "Try reducing --ctx-size or --gpu-layers");
        }

        std::unique_ptr<llama_batch_ext, BatchExtDeleter> batch(llama_batch_ext_init(ctx.get()));
        if (!batch) {
            return Error::make(ErrorCode::SessionCreateFailed, "Failed to allocate llama_batch_ext");
        }

        if (use_batching) {
            return std::unique_ptr<InferenceSession>(
                new GgufBatchedSession(
                    model_.get(), *loaded_meta_, opts, std::move(ctx), std::move(batch), n_seq, per_slot_ctx));
        }

        std::unique_ptr<llama_context, ContextDeleter> draft_ctx;
        std::unique_ptr<llama_batch_ext, BatchExtDeleter> draft_batch;
        if (draft_model_) {
            llama_context_params dparams = cparams;
            dparams.n_seq_max = 1;
            dparams.embeddings = false;
            draft_ctx.reset(llama_init_from_model(draft_model_.get(), dparams));
            if (!draft_ctx) {
                return Error::make(ErrorCode::OutOfMemory, "Failed to allocate draft llama_context for speculative decoding");
            }
            draft_batch.reset(llama_batch_ext_init(draft_ctx.get()));
            if (!draft_batch) {
                return Error::make(ErrorCode::SessionCreateFailed, "Failed to allocate draft llama_batch_ext");
            }
        }

        return std::unique_ptr<InferenceSession>(
            new GgufSession(
                model_.get(), *loaded_meta_, opts, std::move(ctx), std::move(batch), model_epoch_
#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
                , mtmd_ctx_.get()
#endif
                , draft_model_.get(), std::move(draft_ctx), std::move(draft_batch)
            ));
    }

private:
    bool initialized_ = false;
    std::unique_ptr<llama_model, ModelDeleter> model_;
    std::unique_ptr<llama_model, ModelDeleter> draft_model_;
#if defined(LLMINFER_ENABLE_MTMD) && LLMINFER_ENABLE_MTMD
    std::unique_ptr<mtmd_context, MtmdContextDeleter> mtmd_ctx_;
#endif
    std::optional<ModelMetadata> loaded_meta_;
    double last_load_ms_ = 0.0;
    uint64_t model_epoch_ = 0;
    uint32_t active_parallel_sequences_ = 1;
};

} // namespace

std::unique_ptr<InferenceBackend> create_gguf_backend() {
    return std::make_unique<GgufBackend>();
}

} // namespace llminfer
