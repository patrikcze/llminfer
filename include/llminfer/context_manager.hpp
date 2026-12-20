#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "llminfer/error.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct ContextBudget {
    uint32_t model_max_context = 0;
    uint32_t configured_context = 0;
    uint32_t prompt_tokens = 0;
    uint32_t reserved_output_tokens = 0;
    uint32_t available_output_tokens = 0;
    bool overflow = false;
    bool truncated = false;
};

struct CacheCompatibilityKey {
    std::string model_id;
    std::string tokenizer_id;
    std::string chat_template;
    std::string boundary_id;
    uint32_t context_size = 0;
    std::string kv_cache_config;
    std::string session_id;
    bool add_bos = true;
    uint64_t model_epoch = 0;

    bool operator==(const CacheCompatibilityKey& o) const noexcept {
        return model_id == o.model_id &&
               tokenizer_id == o.tokenizer_id &&
               chat_template == o.chat_template &&
               boundary_id == o.boundary_id &&
               context_size == o.context_size &&
               kv_cache_config == o.kv_cache_config &&
               session_id == o.session_id &&
               add_bos == o.add_bos &&
               model_epoch == o.model_epoch;
    }
};

class ContextManager {
public:
    ContextManager(
        uint32_t model_max_context,
        uint32_t configured_context,
        ContextOverflowPolicy policy,
        bool backend_supports_shift);

    // Evaluates token budget using checked integer arithmetic (never overflows uint32_t).
    // If prompt_tokens + min_output_reserve > configured_context:
    //   - Reject policy -> returns ErrorCode::ContextOverflow with actionable diagnostic.
    //   - Shift policy -> verifies backend_supports_shift; otherwise rejects explicitly.
    //   - TruncateOldest -> signals caller that explicit truncation is permitted.
    Result<ContextBudget> check_budget(
        uint32_t prompt_tokens,
        uint32_t requested_max_tokens,
        uint32_t min_output_reserve = 1) const;

    // Explicitly truncates oldest non-system turns only when policy == TruncateOldest.
    // Never silently truncates under Reject policy.
    Result<std::vector<Message>> apply_overflow_policy(
        const std::vector<Message>& messages,
        const std::function<Result<uint32_t>(const std::vector<Message>&)>& count_tokens_fn,
        uint32_t requested_max_tokens) const;

    // Computes common token prefix length ONLY when cache keys match (same security boundary).
    static size_t compatible_prefix_length(
        const CacheCompatibilityKey& prev_key,
        const std::vector<int32_t>& prev_tokens,
        const CacheCompatibilityKey& cur_key,
        const std::vector<int32_t>& cur_tokens) noexcept;

    // Policy-aware overload: returns 0 immediately when policy == PrefixCachePolicy::Off.
    static size_t compatible_prefix_length(
        PrefixCachePolicy policy,
        const CacheCompatibilityKey& prev_key,
        const std::vector<int32_t>& prev_tokens,
        const CacheCompatibilityKey& cur_key,
        const std::vector<int32_t>& cur_tokens) noexcept;

    // Classifies why a prefix cache miss occurred using canonical full_prefill_reason strings.
    static std::string classify_prefill_miss_reason(
        PrefixCachePolicy policy,
        const CacheCompatibilityKey& prev_key,
        const std::vector<int32_t>& prev_tokens,
        const CacheCompatibilityKey& cur_key) noexcept;

    // Caps common prefix to <= prompt_token_count - 1 so at least 1 final token is evaluated for logits.
    static size_t cap_prefix_for_eval(size_t common_prefix, size_t prompt_token_count) noexcept;

    uint32_t model_max_context() const noexcept { return model_max_context_; }
    uint32_t configured_context() const noexcept { return configured_context_; }
    ContextOverflowPolicy policy() const noexcept { return policy_; }

private:
    uint32_t model_max_context_ = 0;
    uint32_t configured_context_ = 0;
    ContextOverflowPolicy policy_ = ContextOverflowPolicy::Reject;
    bool backend_supports_shift_ = false;
};

} // namespace llminfer
