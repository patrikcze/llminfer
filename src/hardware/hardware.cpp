#include "llminfer/hardware.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <thread>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <fstream>
#include <sys/sysinfo.h>
#include <sys/utsname.h>
#include <unistd.h>
#elif defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

namespace llminfer {

namespace {

#if defined(__APPLE__)
std::string sysctl_str(const char* name) {
    size_t size = 0;
    if (sysctlbyname(name, nullptr, &size, nullptr, 0) != 0 || size == 0) return {};
    std::string val(size, '\0');
    if (sysctlbyname(name, val.data(), &size, nullptr, 0) != 0) return {};
    while (!val.empty() && val.back() == '\0') val.pop_back();
    return val;
}

uint64_t sysctl_u64(const char* name) {
    uint64_t val = 0;
    size_t size = sizeof(val);
    if (sysctlbyname(name, &val, &size, nullptr, 0) != 0) return 0;
    return val;
}

uint32_t sysctl_u32(const char* name) {
    uint32_t val = 0;
    size_t size = sizeof(val);
    if (sysctlbyname(name, &val, &size, nullptr, 0) != 0) return 0;
    return val;
}
#endif

double bytes_per_kv_element(const std::string& type) {
    if (type == "f32") return 4.0;
    if (type == "f16" || type == "bf16") return 2.0;
    if (type == "q8_0") return 1.0625;
    if (type == "q5_0" || type == "q5_1") return 0.6875;
    if (type == "q4_0" || type == "q4_1") return 0.5625;
    return 2.0;
}

} // namespace

HardwareInfo detect_hardware(const std::vector<DeviceInfo>& backend_devices) {
    HardwareInfo info;

#if defined(__aarch64__) || defined(_M_ARM64)
    info.cpu_arch = "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    info.cpu_arch = "x86_64";
#else
    info.cpu_arch = "unknown";
#endif

    info.logical_cores = std::thread::hardware_concurrency();
    info.physical_cores = info.logical_cores;

#if defined(__APPLE__)
    info.os_name = "macOS";
    info.os_version = sysctl_str("kern.osproductversion");
    if (info.os_version.empty()) info.os_version = sysctl_str("kern.osrelease");
    info.cpu_brand = sysctl_str("machdep.cpu.brand_string");
    if (auto pc = sysctl_u32("hw.physicalcpu"); pc > 0) info.physical_cores = pc;
    if (auto lc = sysctl_u32("hw.logicalcpu"); lc > 0) info.logical_cores = lc;
    info.total_ram_bytes = sysctl_u64("hw.memsize");

    // Available memory via Mach VM stats (free + inactive + purgeable)
    vm_size_t page_size = 0;
    mach_port_t mach_port = mach_host_self();
    if (host_page_size(mach_port, &page_size) == KERN_SUCCESS) {
        vm_statistics64_data_t vm_stat{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_port, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
            uint64_t avail_pages = static_cast<uint64_t>(vm_stat.free_count) +
                                   static_cast<uint64_t>(vm_stat.inactive_count) +
                                   static_cast<uint64_t>(vm_stat.purgeable_count);
            info.available_ram_bytes = avail_pages * static_cast<uint64_t>(page_size);
        }
    }

    if (info.cpu_arch == "arm64") {
        info.unified_memory = true;
        info.cpu_features.push_back("NEON");
        if (sysctl_u32("hw.optional.arm.FEAT_DotProd")) info.cpu_features.push_back("DotProd");
        if (sysctl_u32("hw.optional.arm.FEAT_FP16")) info.cpu_features.push_back("FP16");
        if (sysctl_u32("hw.optional.arm.FEAT_BF16")) info.cpu_features.push_back("BF16");
        if (sysctl_u32("hw.optional.arm.FEAT_I8MM")) info.cpu_features.push_back("I8MM");
        if (sysctl_u32("hw.optional.arm.FEAT_SME")) info.cpu_features.push_back("SME");
    }
#elif defined(__linux__)
    info.os_name = "Linux";
    struct utsname uts{};
    if (uname(&uts) == 0) info.os_version = uts.release;
    struct sysinfo si{};
    if (sysinfo(&si) == 0) {
        info.total_ram_bytes = static_cast<uint64_t>(si.totalram) * si.mem_unit;
        info.available_ram_bytes = static_cast<uint64_t>(si.freeram + si.bufferram) * si.mem_unit;
    }
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (info.cpu_brand.empty() && line.rfind("model name", 0) == 0) {
            if (auto pos = line.find(':'); pos != std::string::npos) {
                info.cpu_brand = line.substr(pos + 2);
            }
        }
    }
#elif defined(_WIN32)
    info.os_name = "Windows";
    info.os_version = "10/11";
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        info.total_ram_bytes = ms.ullTotalPhys;
        info.available_ram_bytes = ms.ullAvailPhys;
    }
#endif

    // Merge GPU devices discovered by backends; normalize unified memory so callers never double-count.
    for (auto dev : backend_devices) {
        if (dev.type != "cpu") {
            if (info.unified_memory && dev.backend == "Metal") {
                dev.unified_memory = true;
                if (dev.memory_total_bytes == 0) {
                    dev.memory_total_bytes = info.total_ram_bytes;
                }
            }
            info.gpu_devices.push_back(std::move(dev));
        }
    }

    return info;
}

uint64_t current_process_rss_bytes() noexcept {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<uint64_t>(info.resident_size);
    }
    return 0;
#elif defined(__linux__)
    std::ifstream f("/proc/self/statm");
    uint64_t size_pages = 0, rss_pages = 0;
    if (f >> size_pages >> rss_pages) {
        long page_sz = sysconf(_SC_PAGESIZE);
        if (page_sz > 0) return rss_pages * static_cast<uint64_t>(page_sz);
    }
    return 0;
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<uint64_t>(pmc.WorkingSetSize);
    }
    return 0;
#else
    return 0;
#endif
}

MemoryEstimate estimate_model_memory(
    const ModelMetadata& meta,
    const ModelLoadOptions& opts,
    uint32_t parallel_sessions) {
    MemoryEstimate est;
    est.is_estimate = true;
    est.weights_bytes = meta.file_size_bytes;

    const uint32_t ctx = (opts.context_size > 0)
                             ? opts.context_size
                             : (meta.context_length > 0 ? std::min<uint32_t>(meta.context_length, 8192) : 4096);
    const uint32_t layers = meta.layer_count > 0 ? meta.layer_count : 32;
    const uint32_t n_head = meta.head_count > 0 ? meta.head_count : 32;
    const uint32_t n_head_kv = meta.head_count_kv > 0 ? meta.head_count_kv : n_head;
    const uint32_t n_embd = meta.embedding_length > 0 ? meta.embedding_length : 4096;
    const uint32_t head_dim = std::max<uint32_t>(1, n_embd / n_head);

    const double bpe_k = bytes_per_kv_element(opts.kv_cache_type_k);
    const double bpe_v = bytes_per_kv_element(opts.kv_cache_type_v);

    // Checked arithmetic via double -> uint64_t clamp to prevent overflow on extreme ctx values.
    const double kv_per_session =
        static_cast<double>(layers) *
        static_cast<double>(ctx) *
        static_cast<double>(n_head_kv) *
        static_cast<double>(head_dim) *
        (bpe_k + bpe_v);

    const uint32_t sessions = std::max<uint32_t>(1, parallel_sessions);
    // UINT64_MAX rounds up to 2^64 as a double. Check the exclusive upper
    // bound before conversion, even if an earlier multiplication overflowed.
    auto saturate_bytes = [](double bytes) -> uint64_t {
        if (!(bytes > 0)) return 0;
        return bytes >= 0x1p64 ? UINT64_MAX : static_cast<uint64_t>(bytes);
    };
    est.kv_cache_bytes = saturate_bytes(kv_per_session * sessions);

    // Conservative compute scratch buffer estimate (batch activations + logits)
    const double batch_scratch = static_cast<double>(opts.batch_size) * static_cast<double>(n_embd) * 16.0;
    const double logits_scratch = static_cast<double>(meta.vocab_size > 0 ? meta.vocab_size : 65536) * 8.0;
    est.compute_buffer_bytes = saturate_bytes(std::max(64.0 * 1024 * 1024, batch_scratch + logits_scratch));

    // Runtime overhead: ~10% safety margin or at least 256 MiB
    est.runtime_overhead_bytes = std::max<uint64_t>(256ULL * 1024 * 1024, est.weights_bytes / 10);

    // Checked sum
    uint64_t sum = est.weights_bytes;
    auto safe_add = [](uint64_t a, uint64_t b) -> uint64_t {
        return (UINT64_MAX - a < b) ? UINT64_MAX : (a + b);
    };
    sum = safe_add(sum, est.kv_cache_bytes);
    sum = safe_add(sum, est.compute_buffer_bytes);
    sum = safe_add(sum, est.runtime_overhead_bytes);
    est.total_bytes = sum;
    return est;
}

std::string format_bytes(uint64_t bytes) {
    static constexpr const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double val = static_cast<double>(bytes);
    size_t unit = 0;
    while (val >= 1024.0 && unit < 4) {
        val /= 1024.0;
        ++unit;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(unit == 0 ? 0 : 2) << val << ' ' << kUnits[unit];
    return oss.str();
}

} // namespace llminfer
