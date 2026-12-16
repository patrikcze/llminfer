#pragma once

#include <string>
#include <string_view>

#include <spdlog/spdlog.h>

namespace llminfer {

// Initializes global structured logging to stderr (stdout is reserved for generated output).
void init_logging(const std::string& level_str, bool json_format = false);

// Registers a secret value (e.g. API key) so the redactor masks it if ever logged.
void register_redacted_secret(const std::string& secret);
void clear_redacted_secrets();

// Redacts Authorization headers, Bearer tokens, x-api-key values, and registered secrets.
std::string redact_sensitive(std::string_view input);

// Logs at given level after applying secret redaction.
void log_info(std::string_view msg);
void log_warn(std::string_view msg);
void log_error(std::string_view msg);
void log_debug(std::string_view msg);

} // namespace llminfer
