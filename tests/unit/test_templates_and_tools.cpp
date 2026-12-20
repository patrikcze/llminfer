#include <catch2/catch_test_macros.hpp>

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "llminfer/chat_template.hpp"
#include "llminfer/context_manager.hpp"
#include "llminfer/tool_parser.hpp"

using namespace llminfer;

TEST_CASE("Golden chat template reference fixtures across Qwen, Llama3, Gemma, Mistral, and GPT-OSS", "[unit][templates][golden]") {
    const std::vector<Message> basic_msgs = {
        {Role::System, "Be precise.", {}, {}, {}, {}},
        {Role::User, "What is 2+2?", {}, {}, {}, {}},
        {Role::Assistant, "4", {}, {}, {}, {}},
        {Role::User, "And +1?", {}, {}, {}, {}}
    };

    SECTION("Qwen / ChatML exact golden bytes and BOS/stop semantics") {
        ModelMetadata meta;
        meta.id = "qwen3-4b";
        meta.architecture = "qwen3";
        auto r = ChatTemplateEngine::render(meta, basic_msgs, {}, {}, "", true);
        REQUIRE(r.ok());
        const auto& rp = r.value();
        REQUIRE(rp.policy == TemplateSelectionPolicy::VerifiedArchitectureTemplate);
        REQUIRE_FALSE(rp.selection_reason.empty());
        REQUIRE_FALSE(rp.add_bos);
        REQUIRE(rp.default_stop_sequences == std::vector<std::string>{"<|im_end|>", "<|endoftext|>"});
        const std::string expected =
            "<|im_start|>system\nBe precise.<|im_end|>\n"
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
            "<|im_start|>assistant\n4<|im_end|>\n"
            "<|im_start|>user\nAnd +1?<|im_end|>\n"
            "<|im_start|>assistant\n";
        REQUIRE(rp.prompt == expected);
    }

    SECTION("Llama 3 exact golden bytes, single BOS in prompt, and tool->ipython mapping") {
        ModelMetadata meta;
        meta.id = "llama-3.1-8b";
        meta.architecture = "llama";
        std::vector<Message> tool_msgs = {
            {Role::Developer, "Use tools.", {}, {}, {}, {}},
            {Role::User, "Weather?", {}, {}, {}, {}},
            {Role::Tool, "{\"temp\":20}", {}, {}, "call_1", {}}
        };
        auto r = ChatTemplateEngine::render(meta, tool_msgs, {}, {}, "", true);
        REQUIRE(r.ok());
        const auto& rp = r.value();
        REQUIRE_FALSE(rp.add_bos); // <|begin_of_text|> is already embedded -> zero double BOS
        REQUIRE(rp.default_stop_sequences == std::vector<std::string>{"<|eot_id|>", "<|end_of_text|>"});
        const std::string expected =
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n\nUse tools.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\nWeather?<|eot_id|>"
            "<|start_header_id|>ipython<|end_header_id|>\n\n{\"temp\":20}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n";
        REQUIRE(rp.prompt == expected);
    }

    SECTION("Gemma exact golden bytes with system folding and add_bos=true") {
        ModelMetadata meta;
        meta.id = "gemma-4-26b";
        meta.architecture = "gemma4";
        auto r = ChatTemplateEngine::render(meta, basic_msgs, {}, {}, "", true);
        REQUIRE(r.ok());
        const auto& rp = r.value();
        REQUIRE(rp.add_bos);
        REQUIRE(rp.default_stop_sequences == std::vector<std::string>{"<end_of_turn>", "<eos>"});
        const std::string expected =
            "<start_of_turn>user\nBe precise.\n\nWhat is 2+2?<end_of_turn>\n"
            "<start_of_turn>model\n4<end_of_turn>\n"
            "<start_of_turn>user\nAnd +1?<end_of_turn>\n"
            "<start_of_turn>model\n";
        REQUIRE(rp.prompt == expected);
    }

    SECTION("Mistral exact golden bytes and add_bos=true") {
        ModelMetadata meta;
        meta.id = "mistral-7b-instruct";
        meta.architecture = "mistral";
        auto r = ChatTemplateEngine::render(meta, basic_msgs, {}, {}, "", true);
        REQUIRE(r.ok());
        const auto& rp = r.value();
        REQUIRE(rp.add_bos);
        REQUIRE(rp.default_stop_sequences == std::vector<std::string>{"</s>"});
        const std::string expected =
            "[INST] Be precise.\n\nWhat is 2+2? [/INST] 4</s>[INST] And +1? [/INST]";
        REQUIRE(rp.prompt == expected);
    }

    SECTION("GPT-OSS exact golden bytes with final channel suffix") {
        ModelMetadata meta;
        meta.id = "gpt-oss-20b";
        meta.architecture = "gpt-oss";
        auto r = ChatTemplateEngine::render(meta, basic_msgs, {}, {}, "", true);
        REQUIRE(r.ok());
        const auto& rp = r.value();
        REQUIRE_FALSE(rp.add_bos);
        REQUIRE(rp.default_stop_sequences == std::vector<std::string>{"<|return|>", "<|end|>"});
        const std::string expected =
            "<|start|>system<|message|>Be precise.<|end|>"
            "<|start|>user<|message|>What is 2+2?<|end|>"
            "<|start|>assistant<|message|>4<|end|>"
            "<|start|>user<|message|>And +1?<|end|>"
            "<|start|>assistant<|channel|>final<|message|>";
        REQUIRE(rp.prompt == expected);
    }

    SECTION("Native template policy precedence and transparent fallback reporting") {
        ModelMetadata meta;
        meta.id = "gemma-native";
        meta.architecture = "gemma4";
        meta.has_chat_template = true;
        meta.chat_template = "<start_of_turn>";

        // Native backend succeeds -> NativeModelTemplate policy + BOS detection
        auto native_ok = ChatTemplateEngine::render(
            meta, basic_msgs, {}, {}, "", true,
            [](const std::vector<Message>&, bool, const std::string&) -> Result<std::string> {
                return std::string("<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n");
            });
        REQUIRE(native_ok.ok());
        REQUIRE(native_ok.value().policy == TemplateSelectionPolicy::NativeModelTemplate);
        REQUIRE(native_ok.value().add_bos); // no <bos> prefix in native output

        // Native backend fails (unsupported Jinja) -> VerifiedArchitectureTemplate with explicit reason
        auto native_fail = ChatTemplateEngine::render(
            meta, basic_msgs, {}, {}, "", true,
            [](const std::vector<Message>&, bool, const std::string&) -> Result<std::string> {
                return Error::make(ErrorCode::UnsupportedFeature, "unsupported Jinja syntax");
            });
        REQUIRE(native_fail.ok());
        REQUIRE(native_fail.value().policy == TemplateSelectionPolicy::VerifiedArchitectureTemplate);
        REQUIRE(native_fail.value().selection_reason.find("unsupported Jinja syntax") != std::string::npos);

        // Unknown architecture with failing native formatter -> MUST reject explicitly
        ModelMetadata mystery;
        mystery.id = "unknown-model";
        mystery.architecture = "alien_transformer_v9";
        mystery.has_chat_template = true;
        auto unk = ChatTemplateEngine::render(
            mystery, basic_msgs, {}, {}, "", true,
            [](const std::vector<Message>&, bool, const std::string&) -> Result<std::string> {
                return Error::make(ErrorCode::UnsupportedFeature, "unsupported Jinja");
            });
        REQUIRE_FALSE(unk.ok());
        REQUIRE(unk.error().code == ErrorCode::UnsupportedFeature);
        REQUIRE(unk.error().message.find("unsupported Jinja") != std::string::npos);
    }
}

TEST_CASE("ToolCallParser handles Mistral [TOOL_CALLS], Gemma call syntax, mixed reasoning+text+tools, and edge cases", "[unit][tools]") {
    const std::vector<ToolDefinition> tools = {
        {"get_weather", "Get weather", R"({"type":"object","properties":{"city":{"type":"string"}}})"},
        {"search_docs", "Search docs", R"({"type":"object","properties":{"query":{"type":"string"}}})"}
    };

    SECTION("Mistral [TOOL_CALLS] multiple tool calls with Unicode") {
        const std::string raw =
            "Checking now...\n[TOOL_CALLS] "
            "[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Brno 🇨🇿\"}},"
            " {\"name\": \"search_docs\", \"arguments\": {\"query\": \"křemík\"}}]";
        auto p = ToolCallParser::parse(raw, tools, true);
        REQUIRE(p.has_valid_tool_calls);
        REQUIRE_FALSE(p.has_invalid_or_incomplete_tool_calls);
        REQUIRE(p.visible_text == "Checking now...");
        REQUIRE(p.tool_calls.size() == 2);
        REQUIRE(p.tool_calls[0].name == "get_weather");
        REQUIRE(nlohmann::json::parse(p.tool_calls[0].arguments_json)["city"] == "Brno 🇨🇿");
        REQUIRE(p.tool_calls[1].name == "search_docs");
        REQUIRE(nlohmann::json::parse(p.tool_calls[1].arguments_json)["query"] == "křemík");
    }

    SECTION("Gemma <|call:func{...}|> syntax with Gemma string delimiters") {
        const std::string raw =
            "<thought>User asked for Prague weather.</thought>"
            "<|call:get_weather{<|\"|>city<|\"|>:<|\"|>Praha<|\"|>}|>";
        auto p = ToolCallParser::parse(raw, tools, true);
        REQUIRE(p.reasoning_text == "User asked for Prague weather.");
        REQUIRE(p.has_valid_tool_calls);
        REQUIRE(p.tool_calls.size() == 1);
        REQUIRE(p.tool_calls[0].status == ToolCallStatus::Valid);
        REQUIRE(p.tool_calls[0].name == "get_weather");
        REQUIRE(nlohmann::json::parse(p.tool_calls[0].arguments_json)["city"] == "Praha");
    }

    SECTION("Truncated Gemma call is classified as Incomplete, never Valid") {
        const std::string raw = "<|call:get_weather{\"city\":\"Prag";
        auto p = ToolCallParser::parse(raw, tools, true);
        REQUIRE_FALSE(p.has_valid_tool_calls);
        REQUIRE(p.has_invalid_or_incomplete_tool_calls);
        REQUIRE(p.tool_calls.size() == 1);
        REQUIRE(p.tool_calls[0].status == ToolCallStatus::Incomplete);
    }

    SECTION("Gemma 4 <|channel>thought ... <channel|> reasoning delimiter separation (non-empty and empty)") {
        const std::string raw = "<|channel>thought\nInternal check.\n<channel|>TCP is reliable; UDP is fast.";
        auto p = ToolCallParser::parse(raw, tools, true);
        REQUIRE(p.reasoning_text == "Internal check.");
        REQUIRE(p.visible_text == "TCP is reliable; UDP is fast.");
        REQUIRE(p.tool_calls.empty());

        const std::string empty_thought = "<|channel>thought\n<channel|>Hello!";
        auto p2 = ToolCallParser::parse(empty_thought, tools, true);
        REQUIRE(p2.reasoning_text.empty());
        REQUIRE(p2.visible_text == "Hello!");
    }

    SECTION("Ordinary text containing braces is never misclassified as a tool call") {
        const std::string raw = "{not a tool call, just a prose note about sets}";
        auto p = ToolCallParser::parse(raw, tools, true);
        REQUIRE(p.tool_calls.empty());
        REQUIRE(p.visible_text == raw);
    }
}

TEST_CASE("ContextManager enforces exact boundary and explicit TruncateOldest preserving system and latest user turn", "[unit][context]") {
    ContextManager cm_reject(4096, 100, ContextOverflowPolicy::Reject, false);
    // Exact boundary: 100 prompt tokens + 1 reserved > 100 -> MUST reject
    auto exact = cm_reject.check_budget(100, 16, 1);
    REQUIRE_FALSE(exact.ok());
    REQUIRE(exact.error().code == ErrorCode::ContextOverflow);

    // 99 prompt tokens + 1 reserved <= 100 -> fits with 1 output token available
    auto fits = cm_reject.check_budget(99, 16, 1);
    REQUIRE(fits.ok());
    REQUIRE(fits.value().available_output_tokens == 1);

    // Explicit TruncateOldest keeps leading System/Developer + latest User message
    ContextManager cm_trunc(4096, 50, ContextOverflowPolicy::TruncateOldest, false);
    std::vector<Message> history = {
        {Role::System, "SYS", {}, {}, {}, {}},
        {Role::User, "old_user_1", {}, {}, {}, {}},
        {Role::Assistant, "old_asst_1", {}, {}, {}, {}},
        {Role::User, "latest_user", {}, {}, {}, {}}
    };
    auto res = cm_trunc.apply_overflow_policy(
        history,
        [](const std::vector<Message>& ms) -> Result<uint32_t> {
            return static_cast<uint32_t>(ms.size() * 15);
        },
        10);
    REQUIRE(res.ok());
    REQUIRE(res.value().size() == 2);
    REQUIRE(res.value().front().role == Role::System);
    REQUIRE(res.value().back().content == "latest_user");
}

TEST_CASE("ChatTemplateEngine handles Thinking omission, ToolResult is_error, Mistral/DeepSeek, and modern families", "[unit][templates][v030]") {
    SECTION("Thinking blocks omitted cleanly without dropping adjacent Text, ToolUse, or ToolResult blocks") {
        ModelMetadata meta;
        meta.id = "qwen3-4b";
        meta.architecture = "qwen3";

        Message asst;
        asst.role = Role::Assistant;
        asst.content = "Lead-in";
        asst.blocks = {
            ContentBlock{ContentBlockType::Thinking, "Secret chain of thought", {}, {}, {}, false},
            ContentBlock{ContentBlockType::Text, "Checking weather now.", {}, {}, {}, false},
            ContentBlock{ContentBlockType::ToolUse, "", "call_42", "get_weather", R"({"city":"Praha"})", false}
        };

        Message tool_err;
        tool_err.role = Role::Tool;
        tool_err.blocks = {
            ContentBlock{ContentBlockType::ToolResult, "Service unavailable", "call_42", "", "", true},
            ContentBlock{ContentBlockType::Text, "Please retry.", {}, {}, {}, false}
        };

        Message tool_ok;
        tool_ok.role = Role::Tool;
        tool_ok.blocks = {
            ContentBlock{ContentBlockType::ToolResult, "Error: cached fallback", "call_43", "", "", true},
            ContentBlock{ContentBlockType::ToolResult, "{\"temp\":21}", "call_44", "", "", false}
        };

        auto r = ChatTemplateEngine::render(meta, {asst, tool_err, tool_ok}, {}, {}, "", true);
        REQUIRE(r.ok());
        const std::string& p = r.value().prompt;
        REQUIRE(p.find("Secret chain of thought") == std::string::npos);
        REQUIRE(p.find("Lead-in\nChecking weather now.") != std::string::npos);
        REQUIRE(p.find("\"name\": \"get_weather\"") != std::string::npos);
        REQUIRE(p.find("<tool_response error=\"true\" tool_call_id=\"call_42\">\nError: Service unavailable\n</tool_response>") != std::string::npos);
        REQUIRE(p.find("Please retry.") != std::string::npos);
        // Existing "Error:" prefix is not doubled
        REQUIRE(p.find("Error: Error: cached fallback") == std::string::npos);
        REQUIRE(p.find("<tool_response error=\"true\" tool_call_id=\"call_43\">\nError: cached fallback\n</tool_response>") != std::string::npos);
        REQUIRE(p.find("<tool_response tool_call_id=\"call_44\">\n{\"temp\":21}\n</tool_response>") != std::string::npos);
    }

    SECTION("Mistral honors add_generation_prompt=false vs true") {
        ModelMetadata meta;
        meta.id = "ministral-8b";
        meta.architecture = "ministral";
        const std::vector<Message> msgs = {
            {Role::System, "Be concise.", {}, {}, {}, {}},
            {Role::User, "Hello!", {}, {}, {}, {}}
        };
        auto no_gen = ChatTemplateEngine::render(meta, msgs, {}, {}, "", false);
        REQUIRE(no_gen.ok());
        REQUIRE(no_gen.value().prompt == "[INST] Be concise.\n\nHello!");
        REQUIRE(no_gen.value().prompt.find("[/INST]") == std::string::npos);

        auto with_gen = ChatTemplateEngine::render(meta, msgs, {}, {}, "", true);
        REQUIRE(with_gen.ok());
        REQUIRE(with_gen.value().prompt == "[INST] Be concise.\n\nHello! [/INST]");
    }

    SECTION("DeepSeek formatter renders User/Assistant/EOS markers with add_generation_prompt=true and false") {
        ModelMetadata meta;
        meta.id = "deepseek-r1-distill";
        meta.architecture = "deepseek";
        const std::vector<Message> msgs = {
            {Role::System, "System rule.", {}, {}, {}, {}},
            {Role::User, "Hi", {}, {}, {}, {}},
            {Role::Assistant, "Hello", {}, {}, {}, {}},
            {Role::User, "Next", {}, {}, {}, {}}
        };
        static constexpr const char* kUserTag = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
        static constexpr const char* kAsstTag = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
        static constexpr const char* kEosTag = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";

        auto with_gen = ChatTemplateEngine::render(meta, msgs, {}, {}, "", true);
        REQUIRE(with_gen.ok());
        REQUIRE(with_gen.value().template_used == "deepseek");
        REQUIRE(with_gen.value().add_bos);
        REQUIRE(with_gen.value().prompt ==
                std::string("System rule.\n") + kUserTag + "Hi" + kAsstTag + "Hello" + kEosTag + kUserTag + "Next" + kAsstTag);

        auto no_gen = ChatTemplateEngine::render(meta, msgs, {}, {}, "", false);
        REQUIRE(no_gen.ok());
        REQUIRE(no_gen.value().prompt ==
                std::string("System rule.\n") + kUserTag + "Hi" + kAsstTag + "Hello" + kEosTag + kUserTag + "Next");
    }

    SECTION("Modern family detection and explicit overrides (qwen35, llama4, gemma4, ministral, deepseek, phi)") {
        auto check_family = [](const std::string& id, const std::string& arch, const std::string& expected_fam, const std::string& override_name) {
            ModelMetadata m;
            m.id = id;
            m.architecture = arch;
            REQUIRE(ChatTemplateEngine::detect_template_family(m) == expected_fam);
            const std::vector<Message> msgs = {{Role::User, "Ping", {}, {}, {}, {}}};
            auto r_auto = ChatTemplateEngine::render(m, msgs, {}, {}, "", true);
            REQUIRE(r_auto.ok());
            auto r_ov = ChatTemplateEngine::render(m, msgs, {}, {}, override_name, true);
            REQUIRE(r_ov.ok());
            REQUIRE(r_ov.value().policy == TemplateSelectionPolicy::ExplicitOverride);
        };
        check_family("qwen3.5-9b", "qwen35", "chatml", "qwen35");
        check_family("llama-4-scout", "llama4", "llama3", "llama4");
        check_family("gemma-4-26b", "gemma4", "gemma", "gemma4");
        check_family("ministral-3b", "ministral", "mistral", "ministral");
        check_family("deepseek-v3", "deepseek", "deepseek", "deepseek");
        check_family("phi-4-mini", "phi4", "chatml", "phi4");
    }
}

TEST_CASE("ToolCallParser JSON Schema validation and GBNF compilation", "[unit][tools][gbnf]") {
    SECTION("Strict schema validation rejects malformed, non-object, bad type, empty enum, bad required, unresolved/cyclic $ref") {
        const std::vector<std::string> invalid_schemas = {
            "{not json",
            "[]",
            "\"string\"",
            R"({"type":42})",
            R"({"type":"bogus"})",
            R"({"type":"string","enum":[]})",
            R"({"type":"object","required":"a"})",
            R"({"type":"object","required":[123]})",
            R"({"$ref":"#/$defs/Missing"})",
            R"({"$ref":"https://example.com/schema.json"})",
            R"({"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})",
            R"({"type":"object","properties":"nope"})",
            R"({"type":"array","items":123})"
        };
        for (const auto& s : invalid_schemas) {
            auto vr = ToolCallParser::validate_json_schema(s);
            INFO("Schema should fail validation: " << s);
            REQUIRE_FALSE(vr.ok());
            REQUIRE(vr.error().code == ErrorCode::InvalidArgument);

            auto gr = ToolCallParser::json_schema_to_gbnf(s);
            INFO("Schema should fail GBNF compilation: " << s);
            REQUIRE_FALSE(gr.ok());
            REQUIRE(gr.error().code == ErrorCode::InvalidArgument);
        }
        auto unsat_gr = ToolCallParser::json_schema_to_gbnf(
            R"({"type":"object","properties":{},"required":["missing"],"additionalProperties":false})");
        REQUIRE_FALSE(unsat_gr.ok());
        REQUIRE(unsat_gr.error().code == ErrorCode::InvalidArgument);
    }

    SECTION("Required + optional property comma sequencing and optional-only tail rules") {
        auto mixed = ToolCallParser::json_schema_to_gbnf(
            R"({"type":"object","properties":{"id":{"type":"integer"},"name":{"type":"string"},"tag":{"type":"string"},"flag":{"type":"boolean"}},"required":["id","name"],"additionalProperties":false})");
        REQUIRE(mixed.ok());
        // Required properties appear unconditionally with comma separator; optional properties use ("," ws ...)?
        REQUIRE(mixed.value().find("\\\"id\\\"") != std::string::npos);
        REQUIRE(mixed.value().find("\\\"name\\\"") != std::string::npos);
        REQUIRE(mixed.value().find("(\",\" ws \"\\\"flag\\\"\"") != std::string::npos);
        REQUIRE(mixed.value().find("(\",\" ws \"\\\"tag\\\"\"") != std::string::npos);

        auto opt_only = ToolCallParser::json_schema_to_gbnf(
            R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"},"c":{"type":"string"}},"additionalProperties":false})");
        REQUIRE(opt_only.ok());
        // Optional-only properties emit comma-safe tail helper rules (-t1, -t2)
        REQUIRE(opt_only.value().find("-t1 ::=") != std::string::npos);
        REQUIRE(opt_only.value().find("-t2 ::=") != std::string::npos);
    }

    SECTION("Empty properties + additionalProperties:false, const, anyOf/oneOf, $defs/$ref, strict_json_object_gbnf") {
        auto empty_strict = ToolCallParser::json_schema_to_gbnf(
            R"({"type":"object","properties":{},"additionalProperties":false})");
        REQUIRE(empty_strict.ok());
        REQUIRE(empty_strict.value().find("\"{\" ws \"}\" ws") != std::string::npos);

        auto rich = ToolCallParser::json_schema_to_gbnf(R"({
            "$defs": {
                "Status": {"type": "string", "enum": ["ok", "fail"]},
                "Code": {"oneOf": [{"const": 200}, {"const": 400}]}
            },
            "type": "object",
            "properties": {
                "kind": {"const": "report"},
                "status": {"$ref": "#/$defs/Status"},
                "code": {"$ref": "#/$defs/Code"},
                "payload": {"anyOf": [{"type": "string"}, {"type": "null"}]}
            },
            "required": ["kind", "status", "code"],
            "additionalProperties": false
        })");
        REQUIRE(rich.ok());
        REQUIRE(rich.value().find("root ::=") != std::string::npos);
        REQUIRE(rich.value().find("\\\"report\\\"") != std::string::npos);
        REQUIRE(rich.value().find("\\\"ok\\\"") != std::string::npos);
        REQUIRE(rich.value().find("200") != std::string::npos);
        REQUIRE(rich.value().find("json-null") != std::string::npos);

        auto strict_obj = ToolCallParser::strict_json_object_gbnf();
        REQUIRE(strict_obj.find("root ::= ws json-object") != std::string::npos);
        REQUIRE(strict_obj.find("json-object  ::=") != std::string::npos);
    }
}
