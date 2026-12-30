/* SPDX-License-Identifier: MIT */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "lggpu_rt_host.h"

#include <dlfcn.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/sysinfo.h>
#include <unistd.h>

#if defined(__GLIBC__) || defined(__ANDROID__)
#include <malloc.h>
#define LGGPU_RT_HAVE_MALLOC_USABLE_SIZE 1
#else
#define LGGPU_RT_HAVE_MALLOC_USABLE_SIZE 0
#endif

namespace {

bool is_power_of_two(size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

std::mutex g_log_mu;
lggpu_rt_log_fn g_log_fn = nullptr;
void* g_log_user = nullptr;
std::atomic<unsigned long long> g_atomic_write_seq{0};

} // namespace

extern "C" {

void* lggpu_rt_host_alloc(size_t bytes, size_t alignment) {
    if (bytes == 0) return nullptr;
    if (alignment == 0) alignment = LGGPU_RT_HOST_DEFAULT_ALIGNMENT;
    if (!is_power_of_two(alignment) || alignment < sizeof(void*)) return nullptr;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, bytes) != 0) return nullptr;
    return ptr;
}

void lggpu_rt_host_free(void* ptr) {
    std::free(ptr);
}

size_t lggpu_rt_host_usable_size(const void* ptr) {
    if (ptr == nullptr) return 0;
#if LGGPU_RT_HAVE_MALLOC_USABLE_SIZE
    return malloc_usable_size(const_cast<void*>(ptr));
#else
    return 0;
#endif
}

size_t lggpu_rt_host_mem_available(void) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t out = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            char* end = nullptr;
            const unsigned long long kb = std::strtoull(line + 13, &end, 10);
            if (end != line + 13) {
                if (kb > static_cast<unsigned long long>(SIZE_MAX) / 1024u) {
                    out = SIZE_MAX;
                } else {
                    out = static_cast<size_t>(kb) * 1024u;
                }
            }
            break;
        }
    }
    std::fclose(f);
    return out;
}

bool lggpu_rt_host_ram_info(size_t* out_free_bytes, size_t* out_total_bytes) {
    if (!out_free_bytes && !out_total_bytes) return false;
    struct sysinfo si{};
    if (sysinfo(&si) != 0) return false;
    const size_t unit = si.mem_unit ? static_cast<size_t>(si.mem_unit) : 1u;
    if (out_free_bytes) *out_free_bytes = static_cast<size_t>(si.freeram) * unit;
    if (out_total_bytes) *out_total_bytes = static_cast<size_t>(si.totalram) * unit;
    return true;
}

long long lggpu_rt_host_file_size(const char* path) {
    if (!path || !*path) return -1;
    FILE* f = std::fopen(path, "rb");
    if (!f) return -1;
    const long size = (std::fseek(f, 0, SEEK_END) == 0) ? std::ftell(f) : -1L;
    std::fclose(f);
    return static_cast<long long>(size);
}

bool lggpu_rt_host_read_file_into(
    const char* path,
    void* dst,
    size_t dst_cap,
    size_t max_bytes,
    size_t* out_bytes) {
    if (!path || !*path || !dst || dst_cap == 0) return false;
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        return false;
    }
    const long sz = std::ftell(f);
    if (sz <= 0 || std::fseek(f, 0, SEEK_SET) != 0) {
        std::fclose(f);
        return false;
    }
    const size_t n = static_cast<size_t>(sz);
    if ((max_bytes > 0 && n > max_bytes) || n > dst_cap) {
        std::fclose(f);
        return false;
    }
    const size_t got = std::fread(dst, 1, n, f);
    std::fclose(f);
    if (got != n) return false;
    if (out_bytes) *out_bytes = n;
    return true;
}

bool lggpu_rt_host_write_file_atomic(
    const char* path,
    const void* data,
    size_t bytes) {
    if (!path || !*path || (!data && bytes != 0u)) return false;
    /* The pid alone is not unique inside one process: two threads writing the
     * same path would share the temp file and truncate each other. */
    const unsigned long long seq =
        g_atomic_write_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp =
        std::string(path) + "." + std::to_string(static_cast<long>(::getpid())) + "." +
        std::to_string(seq) + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const size_t written = (bytes > 0u) ? std::fwrite(data, 1, bytes, f) : 0u;
    const int closed = std::fclose(f);
    if (written != bytes || closed != 0 || std::rename(tmp.c_str(), path) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

bool lggpu_rt_parse_on_unless_zero(const char* val, bool default_val) {
    if (!val || !*val) return default_val;
    return val[0] != '0';
}

bool lggpu_rt_parse_first_is(const char* val, char ch) {
    return val != nullptr && val[0] == ch;
}

bool lggpu_rt_parse_present_not_zero(const char* val) {
    return val != nullptr && val[0] != '0';
}

int lggpu_rt_parse_tri(const char* val) {
    if (!val) return -1;
    if (val[0] == '0') return 0;
    if (val[0] == '1') return 1;
    return -1;
}

bool lggpu_rt_parse_i64(
    const char* val,
    int base,
    int64_t min_val,
    int64_t max_val,
    int64_t* out) {
    if (!val || !*val || !out || min_val > max_val) return false;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(val, &end, base);
    if (errno == ERANGE || !end || end == val || *end != '\0') return false;
    const int64_t v = static_cast<int64_t>(parsed);
    if (v < min_val || v > max_val) return false;
    *out = v;
    return true;
}

int64_t lggpu_rt_parse_i64_or(
    const char* val,
    int base,
    int64_t min_val,
    int64_t max_val,
    int64_t default_val) {
    int64_t v = 0;
    return lggpu_rt_parse_i64(val, base, min_val, max_val, &v) ? v : default_val;
}

bool lggpu_rt_parse_u64(
    const char* val,
    int base,
    uint64_t min_val,
    uint64_t max_val,
    uint64_t* out) {
    if (!val || !*val || !out || min_val > max_val) return false;
    // strtoull accepts leading '-' and wraps to UINT64_MAX; reject negative syntax.
    const char* p = val;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '-') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(val, &end, base);
    if (errno == ERANGE || !end || end == val || *end != '\0') return false;
    const uint64_t v = static_cast<uint64_t>(parsed);
    if (v < min_val || v > max_val) return false;
    *out = v;
    return true;
}

uint64_t lggpu_rt_parse_u64_or(
    const char* val,
    int base,
    uint64_t min_val,
    uint64_t max_val,
    uint64_t default_val) {
    uint64_t v = 0;
    return lggpu_rt_parse_u64(val, base, min_val, max_val, &v) ? v : default_val;
}

size_t lggpu_rt_parse_mb_bytes(
    const char* val,
    int base,
    int64_t min_mb,
    int64_t max_mb,
    size_t default_bytes) {
    int64_t mb = 0;
    if (!lggpu_rt_parse_i64(val, base, min_mb, max_mb, &mb) || mb < 0) {
        return default_bytes;
    }
    const size_t max_shiftable_mb = SIZE_MAX >> 20;
    const uint64_t umb = static_cast<uint64_t>(mb);
    if (umb > max_shiftable_mb) return SIZE_MAX;
    return static_cast<size_t>(umb) << 20;
}

bool lggpu_rt_parse_double(
    const char* val,
    double min_val,
    double max_val,
    double* out) {
    if (!val || !*val || !out || min_val > max_val) return false;
    errno = 0;
    char* end = nullptr;
    const double parsed = std::strtod(val, &end);
    if (errno == ERANGE || !end || end == val || *end != '\0' || !std::isfinite(parsed)) {
        return false;
    }
    if (parsed < min_val || parsed > max_val) return false;
    *out = parsed;
    return true;
}

const char* lggpu_rt_env_str(const char* name) {
    return (name && *name) ? std::getenv(name) : nullptr;
}

bool lggpu_rt_env_present(const char* name) {
    return lggpu_rt_env_str(name) != nullptr;
}

bool lggpu_rt_env_on_unless_zero(const char* name, bool default_val) {
    return lggpu_rt_parse_on_unless_zero(lggpu_rt_env_str(name), default_val);
}

bool lggpu_rt_env_first_is(const char* name, char ch) {
    return lggpu_rt_parse_first_is(lggpu_rt_env_str(name), ch);
}

bool lggpu_rt_env_present_not_zero(const char* name) {
    return lggpu_rt_parse_present_not_zero(lggpu_rt_env_str(name));
}

int lggpu_rt_env_tri(const char* name) {
    return lggpu_rt_parse_tri(lggpu_rt_env_str(name));
}

int64_t lggpu_rt_env_i64(
    const char* name,
    int base,
    int64_t min_val,
    int64_t max_val,
    int64_t default_val) {
    return lggpu_rt_parse_i64_or(lggpu_rt_env_str(name), base, min_val, max_val, default_val);
}

uint64_t lggpu_rt_env_u64(
    const char* name,
    int base,
    uint64_t min_val,
    uint64_t max_val,
    uint64_t default_val) {
    return lggpu_rt_parse_u64_or(lggpu_rt_env_str(name), base, min_val, max_val, default_val);
}

size_t lggpu_rt_env_mb_bytes(
    const char* name,
    int base,
    int64_t min_mb,
    int64_t max_mb,
    size_t default_bytes) {
    return lggpu_rt_parse_mb_bytes(
        lggpu_rt_env_str(name), base, min_mb, max_mb, default_bytes);
}

double lggpu_rt_env_double(
    const char* name,
    double min_val,
    double max_val,
    double default_val) {
    double out = default_val;
    return lggpu_rt_parse_double(lggpu_rt_env_str(name), min_val, max_val, &out)
        ? out
        : default_val;
}

bool lggpu_rt_host_module_dir(const void* symbol, char* out, size_t out_cap) {
    if (!symbol || !out || out_cap == 0) return false;
    Dl_info info{};
    if (dladdr(symbol, &info) == 0 || !info.dli_fname) return false;
    const char* slash = std::strrchr(info.dli_fname, '/');
    if (!slash) return false;
    const size_t len = static_cast<size_t>(slash - info.dli_fname);
    if (len == 0 || len >= out_cap) return false;
    std::memcpy(out, info.dli_fname, len);
    out[len] = '\0';
    return true;
}

void lggpu_rt_set_log_fn(lggpu_rt_log_fn fn, void* user_data) {
    std::lock_guard<std::mutex> lk(g_log_mu);
    g_log_fn = fn;
    g_log_user = fn ? user_data : nullptr;
}

void lggpu_rt_log(int level, const char* fmt, ...) {
    if (!fmt) return;
    lggpu_rt_log_fn fn = nullptr;
    void* ud = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_log_mu);
        fn = g_log_fn;
        ud = g_log_user;
    }
    va_list ap;
    va_start(ap, fmt);
    if (!fn) {
        std::vfprintf(stderr, fmt, ap);
    } else {
        char buf[2048];
        std::vsnprintf(buf, sizeof(buf), fmt, ap);
        fn(level, buf, ud);
    }
    va_end(ap);
}

} // extern "C"
