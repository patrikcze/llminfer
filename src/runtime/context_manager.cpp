#include "llminfer/context_manager.hpp"

#include <algorithm>
#include <limits>

namespace llminfer {

ContextManager::ContextManager(
    uint32_t model_max_context,
    uint32_t configured_context,
    ContextOverflowPolicy policy,
    bool backend_supports_shift)
    : model_max_context_(model_max_context),
      configured_context_(configured_context),
      policy_(policy),
      backend_supports_shift_(backend_supports_shift) {}

Result<ContextBudget> ContextManager::check_budget(
    uint32_t prompt_tokens,
    uint32_t requested_max_tokens,
    uint32_t min_output_reserve) const {

    if (configured_context_ == 0) {
        return Error::make(ErrorCode::InvalidConfig, "Configured context capacity must be > 0");
    }

    // Checked arithmetic to prevent integer overflow
    const uint64_t required_min = static_cast<uint64_t>(prompt_tokens) + static_cast<uint64_t>(min_output_reserve);
    const uint64_t cap = static_cast<uint64_t>(configured_context_);

    ContextBudget budget;
    budget.model_max_context = model_max_context_;
    budget.configured_context = configured_context_;
    budget.prompt_tokens = prompt_tokens;
    budget.reserved_output_tokens = min_output_reserve;

    if (required_min > cap) {
        budget.overflow = true;
        budget.available_output_tokens = 0;

        if (policy_ == ContextOverflowPolicy::Reject) {
            return Error::make(
                ErrorCode::ContextOverflow,
                "Prompt exceeds configured context window (" + std::to_string(prompt_tokens) +
                " prompt tokens + " + std::to_string(min_output_reserve) +
                " reserved > " + std::to_string(configured_context_) + " context capacity)",
                "Shorten the prompt, reset conversation context, increase --ctx-size (model max: " +
                std::to_string(model_max_context_) + "), or explicitly set overflow_policy");
        }
        if (policy_ == ContextOverflowPolicy::Shift) {
            if (!backend_supports_shift_) {
                return Error::make(
                    ErrorCode::UnsupportedFeature,
                    "Context overflow occurred and overflow_policy='shift' was configured, "
                    "but the active backend/model does not support KV cache shifting",
                    "Increase --ctx-size or switch overflow_policy to 'reject' or 'truncate'");
            }
            budget.available_output_tokens = std::min(requested_max_tokens, configured_context_ / 2);
            return budget;
        }
        // TruncateOldest: caller is expected to run apply_overflow_policy()
        return budget;
    }

    const uint32_t remaining = static_cast<uint32_t>(cap - prompt_tokens);
    budget.overflow = false;
    budget.available_output_tokens = std::min(requested_max_tokens, remaining);
    return budget;
}

Result<std::vector<Message>> ContextManager::apply_overflow_policy(
    const std::vector<Message>& messages,
    const std::function<Result<uint32_t>(const std::vector<Message>&)>& count_tokens_fn,
    uint32_t requested_max_tokens) const {

    auto cnt = count_tokens_fn(messages);
    if (!cnt.ok()) return cnt.error();

    const uint32_t min_reserve = 1;
    const uint32_t truncate_reserve = std::min<uint32_t>(std::max<uint32_t>(1, requested_max_tokens),
                                                         std::max<uint32_t>(1, configured_context_ / 4));
    if (static_cast<uint64_t>(cnt.value()) + min_reserve <= configured_context_) {
        return messages;
    }

    if (policy_ == ContextOverflowPolicy::Reject) {
        return Error::make(
            ErrorCode::ContextOverflow,
            "Conversation history exceeds configured context limit (" +
            std::to_string(cnt.value()) + " prompt tokens + " + std::to_string(min_reserve) +
            " reserved > " + std::to_string(configured_context_) + ")",
            "Use /reset, increase --ctx-size, or explicitly configure overflow_policy='truncate'");
    }

    if (policy_ == ContextOverflowPolicy::Shift) {
        if (!backend_supports_shift_) {
            return Error::make(ErrorCode::UnsupportedFeature,
                               "Context shift requested but unsupported by active backend");
        }
        return messages;
    }

    // Explicit TruncateOldest policy: preserve leading system/developer messages and latest user message,
    // drop oldest intermediate turns until prompt fits within configured_context_ - truncate_reserve.
    std::vector<Message> working = messages;
    while (working.size() > 1) {
        size_t drop_idx = working.size();
        for (size_t i = 0; i + 1 < working.size(); ++i) {
            if (working[i].role != Role::System && working[i].role != Role::Developer) {
                drop_idx = i;
                break;
            }
        }
        if (drop_idx == working.size()) break;
        working.erase(working.begin() + static_cast<ptrdiff_t>(drop_idx));

        auto c2 = count_tokens_fn(working);
        if (!c2.ok()) return c2.error();
        if (static_cast<uint64_t>(c2.value()) + truncate_reserve <= configured_context_) {
            return working;
        }
    }

    auto final_cnt = count_tokens_fn(working);
    if (!final_cnt.ok()) return final_cnt.error();
    if (static_cast<uint64_t>(final_cnt.value()) + 1 > configured_context_) {
        return Error::make(
            ErrorCode::ContextOverflow,
            "Even after applying truncate_oldest policy, the remaining prompt (" +
            std::to_string(final_cnt.value()) + " tokens) exceeds context capacity (" +
            std::to_string(configured_context_) + ")");
    }
    return working;
}

size_t ContextManager::compatible_prefix_length(
    const CacheCompatibilityKey& prev_key,
    const std::vector<int32_t>& prev_tokens,
    const CacheCompatibilityKey& cur_key,
    const std::vector<int32_t>& cur_tokens) noexcept {
    // Never reuse KV cache across mismatched security boundaries, models, templates, or context sizes.
    if (!(prev_key == cur_key)) return 0;
    if (cur_key.boundary_id.empty()) return 0;
    const size_t n = std::min(prev_tokens.size(), cur_tokens.size());
    size_t common = 0;
    while (common < n && prev_tokens[common] == cur_tokens[common]) {
        ++common;
    }
    return common;
}

size_t ContextManager::compatible_prefix_length(
    PrefixCachePolicy policy,
    const CacheCompatibilityKey& prev_key,
    const std::vector<int32_t>& prev_tokens,
    const CacheCompatibilityKey& cur_key,
    const std::vector<int32_t>& cur_tokens) noexcept {
    if (policy == PrefixCachePolicy::Off) return 0;
    return compatible_prefix_length(prev_key, prev_tokens, cur_key, cur_tokens);
}

std::string ContextManager::classify_prefill_miss_reason(
    PrefixCachePolicy policy,
    const CacheCompatibilityKey& prev_key,
    const std::vector<int32_t>& prev_tokens,
    const CacheCompatibilityKey& cur_key) noexcept {
    if (policy == PrefixCachePolicy::Off) return "prefix_cache_disabled";
    if (cur_key.boundary_id.empty()) return "no_session_boundary";
    if (prev_tokens.empty()) return "cold_kv_cache";
    if (prev_key.boundary_id != cur_key.boundary_id) return "security_boundary_changed";
    if (!(prev_key == cur_key)) return "cache_key_mismatch";
    return "no_common_token_prefix";
}

size_t ContextManager::cap_prefix_for_eval(size_t common_prefix, size_t prompt_token_count) noexcept {
    if (prompt_token_count == 0) return 0;
    return std::min(common_prefix, prompt_token_count - 1);
}

} // namespace llminfer
