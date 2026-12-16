#pragma once

#include <memory>
#include "llminfer/backend.hpp"

namespace llminfer {

std::unique_ptr<InferenceBackend> create_gguf_backend();

} // namespace llminfer
