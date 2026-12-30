/* SPDX-License-Identifier: MIT */
#include "lggpu_rt.h"
#include "lggpu_rt_host.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <poll.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001b3ull;
constexpr size_t kMinLgbBytes = 64u;
std::mutex g_jit_mu;

void fnv_update(uint64_t* h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t v = *h;
    for (size_t i = 0; i < len; ++i) {
        v ^= p[i];
        v *= kFnvPrime;
    }
    *h = v;
}

void set_err(char* buf, size_t cap, const char* msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg ? msg : "");
}

bool valid_lgb_header(const void* data, size_t size) {
    if (!data || size < kMinLgbBytes) return false;
    uint32_t magic = 0;
    std::memcpy(&magic, data, sizeof(magic));
    return magic == LGGPU_RT_LGB_MAGIC;
}

std::string resolve_compiler_path() {
    const char* env = std::getenv("LGGPU_JIT_COMPILER");
    if (env) {
        return *env ? std::string(env) : std::string{};
    }
    const char* home = std::getenv("HOME");
    if (home && *home) {
        const std::string candidate = std::string(home) + "/lggpu-llvm-runtime/bin/compile-opencl";
        if (::access(candidate.c_str(), X_OK) == 0) {
            return candidate;
        }
    }
    return {};
}

bool is_python_script(const std::string& path) {
    return path.size() >= 3 && path.compare(path.size() - 3, 3, ".py") == 0;
}

bool mkdir_p(const std::string& dir) {
    if (dir.empty()) return false;
    std::string cur;
    if (dir[0] == '/') cur = "/";
    size_t pos = 0;
    while (pos < dir.size()) {
        size_t next = dir.find('/', pos);
        if (next == std::string::npos) next = dir.size();
        if (next > pos) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(dir, pos, next - pos);
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        pos = next + 1;
    }
    return true;
}

bool write_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::write(fd, data + off, len - off);
        if (n > 0) {
            off += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool write_all_nosigpipe(int fd, const char* data, size_t len) {
    struct sigaction ign {};
    struct sigaction old {};
    ign.sa_handler = SIG_IGN;
    sigemptyset(&ign.sa_mask);
    const bool have_old = ::sigaction(SIGPIPE, &ign, &old) == 0;
    const bool ok = write_all(fd, data, len);
    if (have_old) ::sigaction(SIGPIPE, &old, nullptr);
    return ok;
}

/* Drain stdout and stderr together.  Reading one pipe to EOF before the other
 * deadlocks when the compiler fills the other pipe's buffer. */
bool read_both(int out_fd, int err_fd, std::vector<uint8_t>* out,
               std::vector<uint8_t>* err) {
    struct pollfd fds[2] = {
        {out_fd, POLLIN, 0},
        {err_fd, POLLIN, 0},
    };
    for (;;) {
        int live = 0;
        for (int i = 0; i < 2; ++i) {
            if (fds[i].fd >= 0) ++live;
        }
        if (live == 0) return true;
        const int prc = ::poll(fds, 2, -1);
        if (prc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (fds[i].fd < 0 || fds[i].revents == 0) continue;
            if (!(fds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            uint8_t buf[4096];
            const ssize_t n = ::read(fds[i].fd, buf, sizeof(buf));
            if (n > 0) {
                std::vector<uint8_t>& dst = (i == 0) ? *out : *err;
                dst.insert(dst.end(), buf, buf + n);
            } else if (n == 0) {
                fds[i].fd = -1;
            } else if (errno != EINTR) {
                fds[i].fd = -1;
            }
        }
    }
}

bool read_existing_cached(const std::string& path, size_t* out_size) {
    const long long sz = lggpu_rt_host_file_size(path.c_str());
    if (sz < static_cast<long long>(kMinLgbBytes)) return false;
    uint32_t magic = 0;
    size_t got = 0;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    got = std::fread(&magic, 1, sizeof(magic), f);
    std::fclose(f);
    if (got != sizeof(magic) || magic != LGGPU_RT_LGB_MAGIC) return false;
    if (out_size) *out_size = static_cast<size_t>(sz);
    return true;
}

} // namespace

extern "C" {

bool lggpu_rt_jit_available(void) {
    const std::string compiler = resolve_compiler_path();
    if (compiler.empty()) return false;
    if (is_python_script(compiler)) {
        return ::access(compiler.c_str(), R_OK) == 0;
    }
    return ::access(compiler.c_str(), X_OK) == 0;
}

uint64_t lggpu_rt_jit_cache_key(
    const char* source,
    const char* kernel_name,
    const char* options,
    uint32_t abi_version) {
    uint64_t h = kFnvOffset;
    const uint8_t sep = 0xffu;
    if (source) fnv_update(&h, source, std::strlen(source));
    fnv_update(&h, &sep, 1);
    if (kernel_name) fnv_update(&h, kernel_name, std::strlen(kernel_name));
    fnv_update(&h, &sep, 1);
    if (options) fnv_update(&h, options, std::strlen(options));
    fnv_update(&h, &sep, 1);
    fnv_update(&h, &abi_version, sizeof(abi_version));
    return h;
}

bool lggpu_rt_jit_compile_opencl(
    const char* source,
    const char* kernel_name,
    const char* options,
    uint32_t abi_version,
    const char* cache_dir,
    char* out_lgb_path,
    size_t out_lgb_path_cap,
    size_t* out_lgb_size,
    char* err_buf,
    size_t err_cap) {
    set_err(err_buf, err_cap, "");
    if (!source || !*source || !kernel_name || !*kernel_name) {
        set_err(err_buf, err_cap, "lggpu-jit: empty source or kernel_name");
        return false;
    }
    if (abi_version < 3u || abi_version > 6u) {
        set_err(err_buf, err_cap, "lggpu-jit: unsupported abi_version (want 3..6)");
        return false;
    }

    std::string dir;
    if (cache_dir && *cache_dir) {
        dir = cache_dir;
    } else {
        const char* home = std::getenv("HOME");
        if (!home || !*home) {
            set_err(err_buf, err_cap, "lggpu-jit: no cache_dir and HOME unset");
            return false;
        }
        dir = std::string(home) + "/.cache/lggpu-rt/jit";
    }
    if (!mkdir_p(dir)) {
        set_err(err_buf, err_cap, "lggpu-jit: failed to create cache_dir");
        return false;
    }

    std::lock_guard<std::mutex> lk(g_jit_mu);
    const uint64_t key = lggpu_rt_jit_cache_key(source, kernel_name, options, abi_version);
    char fname[64];
    std::snprintf(fname, sizeof(fname), "%016llx.lgb", static_cast<unsigned long long>(key));
    const std::string out_path = dir + "/" + fname;

    size_t cached_sz = 0;
    if (read_existing_cached(out_path, &cached_sz)) {
        if (out_lgb_path && out_lgb_path_cap > 0) {
            const int n = std::snprintf(out_lgb_path, out_lgb_path_cap, "%s", out_path.c_str());
            if (n < 0 || static_cast<size_t>(n) >= out_lgb_path_cap) {
                set_err(err_buf, err_cap, "lggpu-jit: out_lgb_path buffer too small");
                return false;
            }
        }
        if (out_lgb_size) *out_lgb_size = cached_sz;
        return true;
    }

    const std::string compiler = resolve_compiler_path();
    if (compiler.empty() || !lggpu_rt_jit_available()) {
        set_err(err_buf, err_cap, "lggpu-jit: LGGPU_JIT_COMPILER not configured or not executable");
        return false;
    }

    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        if (in_pipe[0] >= 0) ::close(in_pipe[0]);
        if (in_pipe[1] >= 0) ::close(in_pipe[1]);
        if (out_pipe[0] >= 0) ::close(out_pipe[0]);
        if (out_pipe[1] >= 0) ::close(out_pipe[1]);
        if (err_pipe[0] >= 0) ::close(err_pipe[0]);
        if (err_pipe[1] >= 0) ::close(err_pipe[1]);
        set_err(err_buf, err_cap, "lggpu-jit: pipe() failed");
        return false;
    }

    const std::string abi_str = std::to_string(abi_version);
    /* Build argv before fork: the child must not allocate or touch C++
     * containers after fork in a possibly multi-threaded process. */
    std::vector<const char*> argv;
    argv.reserve(10);
    if (is_python_script(compiler)) argv.push_back("python3");
    argv.push_back(compiler.c_str());
    argv.push_back("--kernel");
    argv.push_back(kernel_name);
    argv.push_back("--abi");
    argv.push_back(abi_str.c_str());
    if (options && *options) {
        argv.push_back("--options");
        argv.push_back(options);
    }
    argv.push_back(nullptr);
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        set_err(err_buf, err_cap, "lggpu-jit: fork() failed");
        return false;
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);

        ::execvp(argv[0], const_cast<char* const*>(argv.data()));
        _exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    const bool wrote = write_all_nosigpipe(in_pipe[1], source, std::strlen(source));
    ::close(in_pipe[1]);

    std::vector<uint8_t> lgb_bytes;
    std::vector<uint8_t> diag_bytes;
    (void)read_both(out_pipe[0], err_pipe[0], &lgb_bytes, &diag_bytes);
    ::close(out_pipe[0]);
    ::close(err_pipe[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    if (!wrote || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (!diag_bytes.empty()) {
            std::string msg(reinterpret_cast<const char*>(diag_bytes.data()), diag_bytes.size());
            set_err(err_buf, err_cap, msg.c_str());
        } else {
            set_err(err_buf, err_cap, "lggpu-jit: compiler failed");
        }
        return false;
    }

    if (!valid_lgb_header(lgb_bytes.data(), lgb_bytes.size())) {
        set_err(err_buf, err_cap, "lggpu-jit: compiler output is not a valid .lgb image");
        return false;
    }

    if (!lggpu_rt_host_write_file_atomic(out_path.c_str(), lgb_bytes.data(), lgb_bytes.size())) {
        set_err(err_buf, err_cap, "lggpu-jit: failed to write cached .lgb");
        return false;
    }

    if (out_lgb_path && out_lgb_path_cap > 0) {
        const int n = std::snprintf(out_lgb_path, out_lgb_path_cap, "%s", out_path.c_str());
        if (n < 0 || static_cast<size_t>(n) >= out_lgb_path_cap) {
            set_err(err_buf, err_cap, "lggpu-jit: out_lgb_path buffer too small");
            return false;
        }
    }
    if (out_lgb_size) *out_lgb_size = lgb_bytes.size();
    return true;
}

} // extern "C"
