#pragma once

#include <memory>
#include <string>
#include "llminfer/backend.hpp"

namespace llminfer {

std::unique_ptr<InferenceBackend> create_mlx_backend(const std::string& explicit_worker_path = {});

} // namespace llminfer
