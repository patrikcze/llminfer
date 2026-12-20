#include "llminfer/tool_parser.hpp"

#include <atomic>
#include <cctype>
#include <iomanip>
#include <map>
#include <regex>
#include <set>
#include <sstream>

#include <nlohmann/json.hpp>

namespace llminfer {

namespace {

std::atomic<uint64_t> g_tool_call_counter{1};

std::string next_tool_call_id() {
    uint64_t id = g_tool_call_counter.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream oss;
    oss << "call_" << std::hex << std::setw(12) << std::setfill('0') << id;
    return oss.str();
}

std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\n' || s[start] == '\r' || s[start] == '\t')) ++start;
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\n' || s[end - 1] == '\r' || s[end - 1] == '\t')) --end;
    return s.substr(start, end - start);
}

ToolCall parse_single_tool_json(
    const std::string& payload,
    const std::vector<ToolDefinition>& declared_tools) {
    ToolCall tc;
    tc.id = next_tool_call_id();
    const std::string trimmed = trim(payload);
    if (trimmed.empty()) {
        tc.status = ToolCallStatus::Incomplete;
        tc.parse_error = "Empty tool call payload";
        return tc;
    }

    try {
        auto j = nlohmann::json::parse(trimmed);
        if (!j.is_object()) {
            tc.status = ToolCallStatus::UnsupportedSyntax;
            tc.parse_error = "Tool call JSON must be an object";
            return tc;
        }
        // Support {"name": ..., "arguments": ...} or {"function": {"name": ..., "arguments": ...}}
        nlohmann::json obj = j;
        if (j.contains("function") && j["function"].is_object()) {
            obj = j["function"];
        }
        if (!obj.contains("name") || !obj["name"].is_string()) {
            tc.status = ToolCallStatus::UnsupportedSyntax;
            tc.parse_error = "Tool call JSON missing string 'name' field";
            return tc;
        }
        tc.name = obj["name"].get<std::string>();

        if (obj.contains("arguments")) {
            if (obj["arguments"].is_string()) {
                // Arguments encoded as JSON string -> verify it parses as JSON
                const std::string arg_str = obj["arguments"].get<std::string>();
                try {
                    auto parsed_args = nlohmann::json::parse(arg_str);
                    tc.arguments_json = parsed_args.dump();
                } catch (const std::exception& e) {
                    tc.arguments_json = arg_str;
                    tc.status = ToolCallStatus::InvalidJson;
                    tc.parse_error = std::string("Invalid JSON in tool arguments string: ") + e.what();
                    return tc;
                }
            } else if (obj["arguments"].is_object()) {
                tc.arguments_json = obj["arguments"].dump();
            } else {
                tc.status = ToolCallStatus::InvalidJson;
                tc.parse_error = "Tool call 'arguments' must be a JSON object or JSON object string";
                return tc;
            }
        } else if (obj.contains("parameters") && obj["parameters"].is_object()) {
            tc.arguments_json = obj["parameters"].dump();
        } else {
            tc.arguments_json = "{}";
        }
    } catch (const std::exception& e) {
        // Distinguish truncated/incomplete JSON from malformed syntax
        int brace_depth = 0;
        bool in_str = false;
        bool esc = false;
        for (char c : trimmed) {
            if (esc) { esc = false; continue; }
            if (c == '\\' && in_str) { esc = true; continue; }
            if (c == '"') { in_str = !in_str; continue; }
            if (!in_str) {
                if (c == '{') ++brace_depth;
                else if (c == '}') --brace_depth;
            }
        }
        tc.arguments_json = trimmed;
        if (in_str || brace_depth > 0) {
            tc.status = ToolCallStatus::Incomplete;
            tc.parse_error = std::string("Incomplete/truncated tool call JSON: ") + e.what();
        } else {
            tc.status = ToolCallStatus::InvalidJson;
            tc.parse_error = std::string("Malformed tool call JSON: ") + e.what();
        }
        return tc;
    }

    ToolCallParser::validate_tool_call(tc, declared_tools);
    return tc;
}

std::string gbnf_escape_literal(const std::string& raw) {
    std::ostringstream oss;
    for (unsigned char c : raw) {
        if (c == '\\') {
            oss << "\\\\";
        } else if (c == '"') {
            oss << "\\\"";
        } else if (c == '\n') {
            oss << "\\n";
        } else if (c == '\r') {
            oss << "\\r";
        } else if (c == '\t') {
            oss << "\\t";
        } else if (c < 0x20 || c == 0x7F) {
            oss << "\\x" << std::hex << std::uppercase << std::setw(2) << std::setfill('0')
                << static_cast<unsigned int>(c) << std::dec;
        } else {
            oss << static_cast<char>(c);
        }
    }
    return oss.str();
}

std::string gbnf_json_string_literal(const std::string& s) {
    return "\"" + gbnf_escape_literal(nlohmann::json(s).dump()) + "\"";
}

std::string gbnf_json_value_literal(const nlohmann::json& val) {
    return "\"" + gbnf_escape_literal(val.dump()) + "\"";
}

std::string sanitize_rule_name(const std::string& s) {
    std::string out;
    out.reserve(std::min<size_t>(s.size(), 32));
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('-');
        }
        if (out.size() >= 32) break;
    }
    if (out.empty()) out = "r";
    return out;
}

std::string unescape_json_pointer_token(const std::string& tok) {
    std::string out;
    out.reserve(tok.size());
    for (size_t i = 0; i < tok.size(); ++i) {
        if (tok[i] == '~' && i + 1 < tok.size()) {
            if (tok[i + 1] == '1') {
                out.push_back('/');
                ++i;
                continue;
            }
            if (tok[i + 1] == '0') {
                out.push_back('~');
                ++i;
                continue;
            }
        }
        out.push_back(tok[i]);
    }
    return out;
}

Result<const nlohmann::json*> resolve_local_ref(
    const nlohmann::json& root_schema,
    const std::string& ref_str) {
    const bool is_defs = (ref_str.rfind("#/$defs/", 0) == 0);
    const bool is_definitions = (ref_str.rfind("#/definitions/", 0) == 0);
    if (!is_defs && !is_definitions) {
        return Error::make(ErrorCode::InvalidArgument,
                           "Unsupported or invalid JSON Schema $ref '" + ref_str + "'",
                           "Only local #/$defs/... and #/definitions/... references are supported",
                           "response_format");
    }

    const nlohmann::json* cur = &root_schema;
    size_t pos = 2; // skip "#/"
    while (pos <= ref_str.size()) {
        size_t slash = ref_str.find('/', pos);
        std::string raw_seg = (slash == std::string::npos)
                                  ? ref_str.substr(pos)
                                  : ref_str.substr(pos, slash - pos);
        std::string seg = unescape_json_pointer_token(raw_seg);
        if (!cur->is_object() || !cur->contains(seg)) {
            return Error::make(ErrorCode::InvalidArgument,
                               "Unresolved JSON Schema $ref '" + ref_str + "'",
                               {}, "response_format");
        }
        cur = &((*cur)[seg]);
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }

    if (!cur->is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema $ref target '" + ref_str + "' must be a JSON object",
                           {}, "response_format");
    }
    return cur;
}

bool is_valid_json_schema_type(const std::string& t) {
    return t == "string" || t == "integer" || t == "number" ||
           t == "boolean" || t == "null" || t == "array" || t == "object";
}

Result<void> validate_schema_node(
    const nlohmann::json& schema,
    const nlohmann::json& root_schema,
    std::vector<std::string>& active_refs,
    int depth) {
    if (depth > 64) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema exceeds maximum nesting depth (64)",
                           {}, "response_format");
    }
    if (!schema.is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema node must be a JSON object",
                           {}, "response_format");
    }
    if (schema.contains("$defs") && !schema["$defs"].is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema '$defs' must be an object",
                           {}, "response_format");
    }
    if (schema.contains("definitions") && !schema["definitions"].is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema 'definitions' must be an object",
                           {}, "response_format");
    }
    if (schema.contains("required")) {
        if (!schema["required"].is_array()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'required' must be an array of strings",
                               {}, "response_format");
        }
        for (const auto& r : schema["required"]) {
            if (!r.is_string()) {
                return Error::make(ErrorCode::InvalidArgument,
                                   "JSON Schema 'required' entries must be strings",
                                   {}, "response_format");
            }
        }
    }
    if (schema.contains("$ref")) {
        if (!schema["$ref"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema '$ref' must be a string",
                               {}, "response_format");
        }
        const std::string ref_str = schema["$ref"].get<std::string>();
        if (std::find(active_refs.begin(), active_refs.end(), ref_str) != active_refs.end()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "Cyclic JSON Schema $ref detected: " + ref_str,
                               {}, "response_format");
        }
        auto target = resolve_local_ref(root_schema, ref_str);
        if (!target.ok()) return target.error();
        active_refs.push_back(ref_str);
        auto vr = validate_schema_node(*target.value(), root_schema, active_refs, depth + 1);
        active_refs.pop_back();
        if (!vr.ok()) return vr.error();
        return Result<void>::success();
    }
    if (schema.contains("enum")) {
        if (!schema["enum"].is_array() || schema["enum"].empty()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'enum' must be a non-empty array",
                               {}, "response_format");
        }
    }
    for (const char* comb : {"anyOf", "oneOf"}) {
        if (schema.contains(comb)) {
            if (!schema[comb].is_array() || schema[comb].empty()) {
                return Error::make(ErrorCode::InvalidArgument,
                                   std::string("JSON Schema '") + comb + "' must be a non-empty array",
                                   {}, "response_format");
            }
            for (const auto& branch : schema[comb]) {
                auto br = validate_schema_node(branch, root_schema, active_refs, depth + 1);
                if (!br.ok()) return br.error();
            }
        }
    }
    if (schema.contains("type")) {
        if (!schema["type"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'type' must be a string",
                               {}, "response_format");
        }
        const std::string t = schema["type"].get<std::string>();
        if (!is_valid_json_schema_type(t)) {
            return Error::make(ErrorCode::InvalidArgument,
                               "Unsupported JSON Schema type '" + t + "'",
                               {}, "response_format");
        }
    }
    if (schema.contains("items")) {
        if (!schema["items"].is_object()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'items' must be an object",
                               {}, "response_format");
        }
        auto ir = validate_schema_node(schema["items"], root_schema, active_refs, depth + 1);
        if (!ir.ok()) return ir.error();
    }
    if (schema.contains("properties")) {
        if (!schema["properties"].is_object()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'properties' must be an object",
                               {}, "response_format");
        }
        for (auto it = schema["properties"].begin(); it != schema["properties"].end(); ++it) {
            auto pr = validate_schema_node(it.value(), root_schema, active_refs, depth + 1);
            if (!pr.ok()) return pr.error();
        }
    }
    if (schema.contains("additionalProperties")) {
        const auto& ap = schema["additionalProperties"];
        if (ap.is_object()) {
            auto apr = validate_schema_node(ap, root_schema, active_refs, depth + 1);
            if (!apr.ok()) return apr.error();
        } else if (!ap.is_boolean()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'additionalProperties' must be a boolean or object",
                               {}, "response_format");
        }
    }
    return Result<void>::success();
}

Result<std::string> build_gbnf_rule_for_schema(
    const nlohmann::json& schema,
    const nlohmann::json& root_schema,
    const std::string& rule_name,
    std::ostringstream& defs,
    int& counter,
    std::vector<std::string>& active_refs,
    std::map<std::string, std::string>& ref_cache,
    int depth) {
    if (depth > 64) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema exceeds maximum nesting depth (64)",
                           {}, "response_format");
    }
    if (!schema.is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema node must be a JSON object",
                           {}, "response_format");
    }
    if (schema.contains("$defs") && !schema["$defs"].is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema '$defs' must be an object",
                           {}, "response_format");
    }
    if (schema.contains("definitions") && !schema["definitions"].is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema 'definitions' must be an object",
                           {}, "response_format");
    }

    std::set<std::string> required_set;
    if (schema.contains("required")) {
        if (!schema["required"].is_array()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'required' must be an array of strings",
                               {}, "response_format");
        }
        for (const auto& r : schema["required"]) {
            if (!r.is_string()) {
                return Error::make(ErrorCode::InvalidArgument,
                                   "JSON Schema 'required' entries must be strings",
                                   {}, "response_format");
            }
            required_set.insert(r.get<std::string>());
        }
    }

    if (schema.contains("$ref")) {
        if (!schema["$ref"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema '$ref' must be a string",
                               {}, "response_format");
        }
        const std::string ref_str = schema["$ref"].get<std::string>();
        if (std::find(active_refs.begin(), active_refs.end(), ref_str) != active_refs.end()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "Cyclic JSON Schema $ref detected: " + ref_str,
                               {}, "response_format");
        }
        if (auto it = ref_cache.find(ref_str); it != ref_cache.end()) {
            return it->second;
        }
        auto target = resolve_local_ref(root_schema, ref_str);
        if (!target.ok()) return target.error();
        active_refs.push_back(ref_str);
        auto res = build_gbnf_rule_for_schema(
            *target.value(), root_schema, sanitize_rule_name(rule_name) + "-ref",
            defs, counter, active_refs, ref_cache, depth + 1);
        active_refs.pop_back();
        if (!res.ok()) return res.error();
        ref_cache[ref_str] = res.value();
        return res.value();
    }

    if (schema.contains("const")) {
        const std::string rname = sanitize_rule_name(rule_name) + "-const-" + std::to_string(counter++);
        defs << rname << " ::= " << gbnf_json_value_literal(schema["const"]) << " ws\n";
        return rname;
    }

    if (schema.contains("enum")) {
        if (!schema["enum"].is_array() || schema["enum"].empty()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'enum' must be a non-empty array",
                               {}, "response_format");
        }
        const std::string rname = sanitize_rule_name(rule_name) + "-enum-" + std::to_string(counter++);
        defs << rname << " ::= (";
        for (size_t i = 0; i < schema["enum"].size(); ++i) {
            if (i > 0) defs << " | ";
            defs << gbnf_json_value_literal(schema["enum"][i]);
        }
        defs << ") ws\n";
        return rname;
    }

    for (const char* comb : {"anyOf", "oneOf"}) {
        if (schema.contains(comb)) {
            if (!schema[comb].is_array() || schema[comb].empty()) {
                return Error::make(ErrorCode::InvalidArgument,
                                   std::string("JSON Schema '") + comb + "' must be a non-empty array",
                                   {}, "response_format");
            }
            std::vector<std::string> branch_rules;
            branch_rules.reserve(schema[comb].size());
            for (size_t i = 0; i < schema[comb].size(); ++i) {
                auto br = build_gbnf_rule_for_schema(
                    schema[comb][i], root_schema,
                    sanitize_rule_name(rule_name) + "-" + comb + "-" + std::to_string(i),
                    defs, counter, active_refs, ref_cache, depth + 1);
                if (!br.ok()) return br.error();
                branch_rules.push_back(std::move(br.value()));
            }
            const std::string rname = sanitize_rule_name(rule_name) + "-" + comb + "-" + std::to_string(counter++);
            defs << rname << " ::= ";
            for (size_t i = 0; i < branch_rules.size(); ++i) {
                if (i > 0) defs << " | ";
                defs << branch_rules[i];
            }
            defs << "\n";
            return rname;
        }
    }

    std::string type_str;
    if (schema.contains("type")) {
        if (!schema["type"].is_string()) {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'type' must be a string",
                               {}, "response_format");
        }
        type_str = schema["type"].get<std::string>();
        if (!is_valid_json_schema_type(type_str)) {
            return Error::make(ErrorCode::InvalidArgument,
                               "Unsupported JSON Schema type '" + type_str + "'",
                               {}, "response_format");
        }
    } else if (schema.contains("properties") || schema.contains("additionalProperties")) {
        type_str = "object";
    } else if (schema.contains("items")) {
        type_str = "array";
    } else {
        return std::string("json-value");
    }

    if (type_str == "string") return std::string("json-string");
    if (type_str == "integer") return std::string("json-integer");
    if (type_str == "number") return std::string("json-number");
    if (type_str == "boolean") return std::string("json-boolean");
    if (type_str == "null") return std::string("json-null");

    if (type_str == "array") {
        std::string item_rule = "json-value";
        if (schema.contains("items")) {
            if (!schema["items"].is_object()) {
                return Error::make(ErrorCode::InvalidArgument,
                                   "JSON Schema 'items' must be an object",
                                   {}, "response_format");
            }
            auto ir = build_gbnf_rule_for_schema(
                schema["items"], root_schema, sanitize_rule_name(rule_name) + "-item",
                defs, counter, active_refs, ref_cache, depth + 1);
            if (!ir.ok()) return ir.error();
            item_rule = std::move(ir.value());
        }
        const std::string rname = sanitize_rule_name(rule_name) + "-arr-" + std::to_string(counter++);
        defs << rname << " ::= \"[\" ws (" << item_rule << " (\",\" ws " << item_rule << ")*)? \"]\" ws\n";
        return rname;
    }

    // Object type
    const bool has_ap = schema.contains("additionalProperties");
    bool ap_allowed = false;
    bool ap_is_object_schema = false;
    std::string ap_rule = "json-value";
    if (has_ap) {
        const auto& ap = schema["additionalProperties"];
        if (ap.is_boolean()) {
            ap_allowed = ap.get<bool>();
        } else if (ap.is_object()) {
            ap_allowed = true;
            ap_is_object_schema = true;
            auto apr = build_gbnf_rule_for_schema(
                ap, root_schema, sanitize_rule_name(rule_name) + "-ap",
                defs, counter, active_refs, ref_cache, depth + 1);
            if (!apr.ok()) return apr.error();
            ap_rule = std::move(apr.value());
        } else {
            return Error::make(ErrorCode::InvalidArgument,
                               "JSON Schema 'additionalProperties' must be a boolean or object",
                               {}, "response_format");
        }
    }

    if (schema.contains("properties") && !schema["properties"].is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema 'properties' must be an object",
                           {}, "response_format");
    }

    const bool has_nonempty_props = schema.contains("properties") && !schema["properties"].empty();
    if (!has_nonempty_props) {
        if (has_ap && !ap_allowed) {
            if (!required_set.empty()) {
                return Error::make(ErrorCode::InvalidArgument,
                                   "Object schema specifies 'required' properties with empty 'properties' and 'additionalProperties: false'",
                                   {}, "response_format");
            }
            const std::string rname = sanitize_rule_name(rule_name) + "-emptyobj-" + std::to_string(counter++);
            defs << rname << " ::= \"{\" ws \"}\" ws\n";
            return rname;
        }
        if (ap_is_object_schema) {
            const std::string rname = sanitize_rule_name(rule_name) + "-map-" + std::to_string(counter++);
            defs << rname << " ::= \"{\" ws (json-string \":\" ws " << ap_rule
                 << " (\",\" ws json-string \":\" ws " << ap_rule << ")*)? \"}\" ws\n";
            return rname;
        }
        return std::string("json-object");
    }

    std::vector<std::pair<std::string, std::string>> req_props;
    std::vector<std::pair<std::string, std::string>> opt_props;
    std::set<std::string> seen_props;
    for (auto it = schema["properties"].begin(); it != schema["properties"].end(); ++it) {
        auto pr = build_gbnf_rule_for_schema(
            it.value(), root_schema, sanitize_rule_name(rule_name) + "-" + sanitize_rule_name(it.key()),
            defs, counter, active_refs, ref_cache, depth + 1);
        if (!pr.ok()) return pr.error();
        seen_props.insert(it.key());
        if (required_set.count(it.key()) > 0) {
            req_props.emplace_back(it.key(), std::move(pr.value()));
        } else {
            opt_props.emplace_back(it.key(), std::move(pr.value()));
        }
    }

    for (const auto& rk : required_set) {
        if (seen_props.count(rk) == 0) {
            if (has_ap && !ap_allowed) {
                return Error::make(ErrorCode::InvalidArgument,
                                   "Required property '" + rk + "' is absent from 'properties' while 'additionalProperties' is false",
                                   {}, "response_format");
            }
            req_props.emplace_back(rk, ap_rule);
        }
    }

    auto kv_expr = [](const std::string& key, const std::string& val_rule) {
        return gbnf_json_string_literal(key) + " ws \":\" ws " + val_rule;
    };

    const std::string rname = sanitize_rule_name(rule_name) + "-obj-" + std::to_string(counter++);
    const std::string extra_kv = "json-string \":\" ws " + ap_rule;

    if (!req_props.empty()) {
        defs << rname << " ::= \"{\" ws ";
        for (size_t i = 0; i < req_props.size(); ++i) {
            if (i > 0) defs << " \",\" ws ";
            defs << kv_expr(req_props[i].first, req_props[i].second);
        }
        for (size_t j = 0; j < opt_props.size(); ++j) {
            defs << " (\",\" ws " << kv_expr(opt_props[j].first, opt_props[j].second) << ")?";
        }
        if (ap_allowed) {
            defs << " (\",\" ws " << extra_kv << ")*";
        }
        defs << " \"}\" ws\n";
        return rname;
    }

    // All properties are optional: comma-safe ordered optional subsets with O(n) helper tail rules.
    const size_t n = opt_props.size();
    std::string opt_body;
    if (n == 1) {
        opt_body = kv_expr(opt_props[0].first, opt_props[0].second);
    } else {
        std::vector<std::string> tail_names(n);
        tail_names[n - 1] = rname + "-t" + std::to_string(n - 1);
        defs << tail_names[n - 1] << " ::= (\",\" ws "
             << kv_expr(opt_props[n - 1].first, opt_props[n - 1].second) << ")?\n";
        for (size_t k = n - 2; k >= 1; --k) {
            tail_names[k] = rname + "-t" + std::to_string(k);
            defs << tail_names[k] << " ::= (\",\" ws "
                 << kv_expr(opt_props[k].first, opt_props[k].second) << ")? "
                 << tail_names[k + 1] << "\n";
        }
        std::ostringstream body_oss;
        body_oss << "(";
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) body_oss << " | ";
            if (i + 1 < n) {
                body_oss << "(" << kv_expr(opt_props[i].first, opt_props[i].second)
                         << " " << tail_names[i + 1] << ")";
            } else {
                body_oss << kv_expr(opt_props[i].first, opt_props[i].second);
            }
        }
        body_oss << ")";
        opt_body = body_oss.str();
    }

    if (ap_allowed) {
        defs << rname << " ::= \"{\" ws ((" << opt_body << " (\",\" ws " << extra_kv
             << ")*) | (" << extra_kv << " (\",\" ws " << extra_kv << ")*))? \"}\" ws\n";
    } else {
        defs << rname << " ::= \"{\" ws (" << opt_body << ")? \"}\" ws\n";
    }
    return rname;
}

const char* base_json_gbnf_rules() {
    return
        "json-value   ::= json-object | json-array | json-string | json-number | json-boolean | json-null\n"
        "json-object  ::= \"{\" ws (json-string \":\" ws json-value (\",\" ws json-string \":\" ws json-value)*)? \"}\" ws\n"
        "json-array   ::= \"[\" ws (json-value (\",\" ws json-value)*)? \"]\" ws\n"
        "json-string  ::= \"\\\"\" ([^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4}))* \"\\\"\" ws\n"
        "json-integer ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,14})) ws\n"
        "json-number  ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,14}) (\".\" [0-9]{1,8})? ([eE] [-+]? [0-9]{1,3})?) ws\n"
        "json-boolean ::= (\"true\" | \"false\") ws\n"
        "json-null    ::= \"null\" ws\n"
        "ws           ::= [ \\t\\n]?\n";
}

} // namespace

void ToolCallParser::validate_tool_call(
    ToolCall& call,
    const std::vector<ToolDefinition>& declared_tools) {
    if (call.status != ToolCallStatus::Valid) return;

    if (!declared_tools.empty()) {
        bool found = false;
        for (const auto& t : declared_tools) {
            if (t.name == call.name) {
                found = true;
                break;
            }
        }
        if (!found) {
            call.status = ToolCallStatus::UnknownTool;
            call.parse_error = "Model invoked undeclared tool '" + call.name + "'";
            return;
        }
    }

    // Validate arguments JSON parses cleanly as an object
    try {
        auto parsed = nlohmann::json::parse(call.arguments_json);
        if (!parsed.is_object()) {
            call.status = ToolCallStatus::InvalidJson;
            call.parse_error = "Tool arguments must be a JSON object";
        }
    } catch (const std::exception& e) {
        call.status = ToolCallStatus::InvalidJson;
        call.parse_error = std::string("Invalid JSON arguments: ") + e.what();
    }
}

ParsedAssistantOutput ToolCallParser::parse(
    const std::string& raw_output,
    const std::vector<ToolDefinition>& declared_tools,
    bool parse_reasoning) {

    ParsedAssistantOutput out;
    std::string working = raw_output;

    // 1. Extract explicit reasoning blocks (<think>...</think> or <thought>...</thought>)
    if (parse_reasoning) {
        auto extract_tag = [&](const std::string& open_tag, const std::string& close_tag) {
            size_t pos = 0;
            while ((pos = working.find(open_tag, pos)) != std::string::npos) {
                size_t content_start = pos + open_tag.size();
                size_t close_pos = working.find(close_tag, content_start);
                if (close_pos != std::string::npos) {
                    if (!out.reasoning_text.empty()) out.reasoning_text += "\n";
                    out.reasoning_text += trim(working.substr(content_start, close_pos - content_start));
                    working.erase(pos, (close_pos + close_tag.size()) - pos);
                } else {
                    // Unclosed thinking tag (e.g. hit max_tokens mid-thought)
                    if (!out.reasoning_text.empty()) out.reasoning_text += "\n";
                    out.reasoning_text += trim(working.substr(content_start));
                    working.erase(pos);
                    break;
                }
            }
        };
        extract_tag("<think>", "</think>");
        extract_tag("<thought>", "</thought>");
        extract_tag("<|channel>thought", "<channel|>");

        // Handle templates that pre-prime `<think>\n` in the prompt so the model output
        // begins directly inside reasoning and emits only the closing `</think>` delimiter.
        for (const char* close_only : {"</think>", "</thought>"}) {
            const std::string ctag(close_only);
            if (size_t cpos = working.find(ctag); cpos != std::string::npos) {
                if (!out.reasoning_text.empty()) out.reasoning_text += "\n";
                out.reasoning_text += trim(working.substr(0, cpos));
                working.erase(0, cpos + ctag.size());
            }
        }
    }

    // 2. Extract <tool_call>...</tool_call> blocks (including unclosed/fragmented ones)
    auto extract_tool_tag = [&](const std::string& open_tag, const std::string& close_tag) {
        size_t pos = 0;
        while ((pos = working.find(open_tag, pos)) != std::string::npos) {
            size_t content_start = pos + open_tag.size();
            size_t close_pos = working.find(close_tag, content_start);
            if (close_pos != std::string::npos) {
                std::string payload = working.substr(content_start, close_pos - content_start);
                auto tc = parse_single_tool_json(payload, declared_tools);
                out.tool_calls.push_back(std::move(tc));
                working.erase(pos, (close_pos + close_tag.size()) - pos);
            } else {
                // Truncated/incomplete tool call tag
                std::string payload = working.substr(content_start);
                auto tc = parse_single_tool_json(payload, declared_tools);
                if (tc.status == ToolCallStatus::Valid) {
                    tc.status = ToolCallStatus::Incomplete;
                    tc.parse_error = "Missing closing " + close_tag + " tag";
                }
                out.tool_calls.push_back(std::move(tc));
                working.erase(pos);
                break;
            }
        }
    };

    extract_tool_tag("<tool_call>", "</tool_call>");
    extract_tool_tag("<function_call>", "</function_call>");

    // 2b. Extract Mistral [TOOL_CALLS] [...] blocks
    {
        const std::string marker = "[TOOL_CALLS]";
        size_t pos = working.find(marker);
        if (pos != std::string::npos) {
            std::string after = trim(working.substr(pos + marker.size()));
            if (!after.empty()) {
                try {
                    auto j = nlohmann::json::parse(after);
                    if (j.is_array()) {
                        for (const auto& item : j) {
                            out.tool_calls.push_back(parse_single_tool_json(item.dump(), declared_tools));
                        }
                        working.erase(pos);
                    } else if (j.is_object()) {
                        out.tool_calls.push_back(parse_single_tool_json(j.dump(), declared_tools));
                        working.erase(pos);
                    }
                } catch (...) {
                    out.tool_calls.push_back(parse_single_tool_json(after, declared_tools));
                    working.erase(pos);
                }
            }
        }
    }

    // 2c. Extract Gemma <|call:func_name{...}<|call|> or <|call:func_name{...}|> blocks
    {
        const std::string open_prefix = "<|call:";
        size_t pos = 0;
        while ((pos = working.find(open_prefix, pos)) != std::string::npos) {
            size_t start = pos + open_prefix.size();
            size_t close_pos = working.find("<|call|>", start);
            size_t close_len = 8;
            if (close_pos == std::string::npos) {
                // Match closing `}|>` so `<|"|>` string delimiters inside the JSON are never confused with block close
                size_t alt = working.find("}|>", start);
                if (alt != std::string::npos) {
                    close_pos = alt + 1; // keep '}' inside body
                    close_len = 2;       // consume '|>'
                }
            }
            std::string body = (close_pos != std::string::npos)
                                   ? working.substr(start, close_pos - start)
                                   : working.substr(start);
            size_t brace = body.find('{');
            if (brace != std::string::npos) {
                std::string fn_name = trim(body.substr(0, brace));
                std::string raw_args = trim(body.substr(brace));
                // Gemma wraps string values with <|"|> delimiters
                for (size_t q = raw_args.find("<|\"|>"); q != std::string::npos; q = raw_args.find("<|\"|>")) {
                    raw_args.replace(q, 5, "\"");
                }
                std::string synth = "{\"name\":" + nlohmann::json(fn_name).dump() + ",\"arguments\":" + raw_args + "}";
                auto tc = parse_single_tool_json(synth, declared_tools);
                if (close_pos == std::string::npos && tc.status == ToolCallStatus::Valid) {
                    tc.status = ToolCallStatus::Incomplete;
                    tc.parse_error = "Missing closing Gemma call delimiter";
                }
                out.tool_calls.push_back(std::move(tc));
            } else {
                ToolCall tc;
                tc.id = next_tool_call_id();
                tc.status = ToolCallStatus::Incomplete;
                tc.parse_error = "Incomplete Gemma call block";
                out.tool_calls.push_back(std::move(tc));
            }
            if (close_pos != std::string::npos) {
                working.erase(pos, (close_pos + close_len) - pos);
            } else {
                working.erase(pos);
                break;
            }
        }
    }

    // 3. If tools were declared and no XML/model tool blocks were found, check if the entire output
    //    is a raw JSON tool call object or array of tool calls (common in Llama 3 / Mistral)
    if (out.tool_calls.empty() && !declared_tools.empty()) {
        std::string trimmed = trim(working);
        // Strip optional ```json ... ``` fence
        if (trimmed.rfind("```json", 0) == 0 && trimmed.size() > 10 &&
            trimmed.substr(trimmed.size() - 3) == "```") {
            trimmed = trim(trimmed.substr(7, trimmed.size() - 10));
        }
        if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
            try {
                auto j = nlohmann::json::parse(trimmed);
                if (j.is_object() && j.contains("name") && j["name"].is_string() &&
                    (j.contains("arguments") || j.contains("parameters"))) {
                    out.tool_calls.push_back(parse_single_tool_json(trimmed, declared_tools));
                    working.clear();
                } else if (j.is_array() && !j.empty() && j[0].is_object() && j[0].contains("name")) {
                    for (const auto& item : j) {
                        out.tool_calls.push_back(parse_single_tool_json(item.dump(), declared_tools));
                    }
                    working.clear();
                }
            } catch (...) {
                // Ordinary assistant text that happens to start with '{' or '['
            }
        }
    }

    for (const auto& tc : out.tool_calls) {
        if (tc.status == ToolCallStatus::Valid) {
            out.has_valid_tool_calls = true;
        } else {
            out.has_invalid_or_incomplete_tool_calls = true;
        }
    }

    out.visible_text = trim(working);
    return out;
}

std::string ToolCallParser::generic_json_gbnf() {
    return std::string("root ::= ws json-value\n") + base_json_gbnf_rules();
}

std::string ToolCallParser::strict_json_object_gbnf() {
    return std::string("root ::= ws json-object\n") + base_json_gbnf_rules();
}

Result<void> ToolCallParser::validate_json_schema(const std::string& schema_json) {
    nlohmann::json schema;
    try {
        schema = nlohmann::json::parse(schema_json);
    } catch (const std::exception& e) {
        return Error::make(ErrorCode::InvalidArgument,
                           "Invalid JSON Schema for structured output",
                           e.what(), "response_format");
    }
    if (!schema.is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema must be a JSON object", {}, "response_format");
    }
    std::vector<std::string> active_refs;
    return validate_schema_node(schema, schema, active_refs, 0);
}

Result<std::string> ToolCallParser::json_schema_to_gbnf(const std::string& schema_json) {
    nlohmann::json schema;
    try {
        schema = nlohmann::json::parse(schema_json);
    } catch (const std::exception& e) {
        return Error::make(ErrorCode::InvalidArgument,
                           "Invalid JSON Schema for structured output",
                           e.what(), "response_format");
    }
    if (!schema.is_object()) {
        return Error::make(ErrorCode::InvalidArgument,
                           "JSON Schema must be a JSON object", {}, "response_format");
    }

    std::vector<std::string> active_refs;
    auto vr = validate_schema_node(schema, schema, active_refs, 0);
    if (!vr.ok()) return vr.error();

    std::ostringstream defs;
    int counter = 0;
    std::map<std::string, std::string> ref_cache;
    auto top_rule = build_gbnf_rule_for_schema(
        schema, schema, "schema", defs, counter, active_refs, ref_cache, 0);
    if (!top_rule.ok()) return top_rule.error();

    std::ostringstream gbnf;
    gbnf << "root ::= ws " << top_rule.value() << "\n"
         << defs.str()
         << base_json_gbnf_rules();
    return gbnf.str();
}

} // namespace llminfer
