#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "llminfer/backend.hpp"
#include "llminfer/types.hpp"

namespace llminfer {

struct HardwareInfo {
    std::string os_name;
    std::string os_version;
    std::string cpu_arch;
    std::string cpu_brand;
    uint32_t physical_cores = 0;
    uint32_t logical_cores = 0;
    std::vector<std::string> cpu_features;
    uint64_t total_ram_bytes = 0;
    uint64_t available_ram_bytes = 0;
    bool unified_memory = false;
    std::vector<DeviceInfo> gpu_devices;
};

// Probes OS, CPU, memory, and available GPU devices without double-counting unified memory.
HardwareInfo detect_hardware(const std::vector<DeviceInfo>& backend_devices = {});

// Measures current process Resident Set Size (RSS) in bytes (0 if unavailable).
uint64_t current_process_rss_bytes() noexcept;

// Conservative memory estimator covering weights, KV cache, compute buffers, and runtime overhead.
MemoryEstimate estimate_model_memory(
    const ModelMetadata& meta,
    const ModelLoadOptions& opts,
    uint32_t parallel_sessions = 1);

// Human-readable byte formatting helper (e.g., "4.25 GiB").
std::string format_bytes(uint64_t bytes);

} // namespace llminfer
