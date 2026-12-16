#pragma once

#include <functional>
#include <string>
#include <vector>

#include "llminfer/error.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

enum class TemplateSelectionPolicy {
    ExplicitOverride,
    NativeModelTemplate,
    VerifiedArchitectureTemplate,
    RawPrompt,
};

inline const char* template_policy_name(TemplateSelectionPolicy p) noexcept {
    switch (p) {
        case TemplateSelectionPolicy::ExplicitOverride: return "explicit_override";
        case TemplateSelectionPolicy::NativeModelTemplate: return "native_model_template";
        case TemplateSelectionPolicy::VerifiedArchitectureTemplate: return "verified_architecture_template";
        case TemplateSelectionPolicy::RawPrompt: return "raw_prompt";
    }
    return "unknown";
}

struct RenderedPrompt {
    std::string prompt;
    std::string template_used;
    std::vector<std::string> default_stop_sequences;
    bool add_bos = true;
    TemplateSelectionPolicy policy = TemplateSelectionPolicy::VerifiedArchitectureTemplate;
    std::string selection_reason;
};

class ChatTemplateEngine {
public:
    // Formats messages into a model-ready prompt using:
    // 1. Explicit override template name or custom format (validated; errors if unknown).
    // 2. Backend/model-provided template via `backend_apply_fn` when available and no tools need special formatting.
    // 3. Architecture-aware verified formatters (qwen/chatml, llama3, gemma, mistral, gpt-oss/harmony).
    // Never silently applies an incompatible ChatML template to an unrelated architecture.
    static Result<RenderedPrompt> render(
        const ModelMetadata& meta,
        const std::vector<Message>& messages,
        const std::vector<ToolDefinition>& tools,
        const ToolChoice& tool_choice,
        const std::string& template_override,
        bool add_generation_prompt = true,
        const std::function<Result<std::string>(const std::vector<Message>&, bool, const std::string&)>& backend_apply_fn = nullptr);

    // Lists supported named built-in template overrides.
    static std::vector<std::string> supported_template_names();

    // Detects the canonical template family from model metadata (chat_template text + architecture).
    static std::string detect_template_family(const ModelMetadata& meta);
};

} // namespace llminfer
