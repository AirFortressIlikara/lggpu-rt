/* SPDX-License-Identifier: MIT */
/* Host test for the host fallback allocation service. */

#include "lggpu_rt_host.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, what)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", what, __LINE__);   \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

} // namespace

int main(void) {
    void* p = lggpu_rt_host_alloc(1024, 0);
    CHECK(p != nullptr, "default alignment alloc");
    CHECK((reinterpret_cast<uintptr_t>(p) % LGGPU_RT_HOST_DEFAULT_ALIGNMENT) == 0,
          "default alignment");
    CHECK(lggpu_rt_host_usable_size(p) >= 1024, "usable size");
    lggpu_rt_host_free(p);

    p = lggpu_rt_host_alloc(4097, 4096);
    CHECK(p != nullptr, "4096 alignment alloc");
    CHECK((reinterpret_cast<uintptr_t>(p) % 4096) == 0, "4096 alignment");
    CHECK(lggpu_rt_host_usable_size(p) >= 4097, "usable size 4097");
    lggpu_rt_host_free(p);

    CHECK(lggpu_rt_host_alloc(0, 64) == nullptr, "zero bytes");
    CHECK(lggpu_rt_host_alloc(64, 3) == nullptr, "non-power-of-two alignment");
    CHECK(lggpu_rt_host_alloc(64, 1) == nullptr, "alignment below pointer");
    lggpu_rt_host_free(nullptr);
    CHECK(lggpu_rt_host_usable_size(nullptr) == 0, "null usable size");

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&failures] {
            for (int i = 0; i < 200; ++i) {
                void* q = lggpu_rt_host_alloc(128 + static_cast<size_t>(i), 64);
                if (q == nullptr ||
                    (reinterpret_cast<uintptr_t>(q) % 64) != 0 ||
                    lggpu_rt_host_usable_size(q) < 128 + static_cast<size_t>(i)) {
                    failures.fetch_add(1);
                    continue;
                }
                lggpu_rt_host_free(q);
            }
        });
    }
    for (auto& thread : threads) thread.join();
    CHECK(failures.load() == 0, "concurrent alloc/free");

    const size_t avail = lggpu_rt_host_mem_available();
    CHECK(avail > 0, "mem_available > 0 on Linux");

    size_t free_ram = 0;
    size_t total_ram = 0;
    CHECK(lggpu_rt_host_ram_info(&free_ram, &total_ram), "ram_info succeeds");
    CHECK(total_ram >= free_ram && total_ram > 0, "ram_info sanity");
    CHECK(!lggpu_rt_host_ram_info(nullptr, nullptr), "ram_info null outputs rejected");

    char tmp_path[128];
    std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/lggpu_host_test_%d.bin", static_cast<int>(getpid()));
    const char payload[] = "LGGPU_HOST_FILE_TEST_0123456789";
    FILE* wf = std::fopen(tmp_path, "wb");
    CHECK(wf != nullptr, "create temp test file");
    if (wf) {
        CHECK(std::fwrite(payload, 1, sizeof(payload), wf) == sizeof(payload), "write temp test file");
        std::fclose(wf);
        CHECK(lggpu_rt_host_file_size(tmp_path) == static_cast<long long>(sizeof(payload)), "file_size matches");
        char buf[64]{};
        size_t got = 0;
        CHECK(lggpu_rt_host_read_file_into(tmp_path, buf, sizeof(buf), sizeof(payload), &got), "read_file_into");
        CHECK(got == sizeof(payload) && std::memcmp(buf, payload, sizeof(payload)) == 0, "read_file_into contents");
        CHECK(
            !lggpu_rt_host_read_file_into(tmp_path, buf, sizeof(buf), sizeof(payload) - 1, &got),
            "max_bytes enforced");
        CHECK(!lggpu_rt_host_read_file_into(tmp_path, buf, sizeof(payload) - 1, 0, &got), "dst_cap enforced");
        std::remove(tmp_path);
    }
    CHECK(lggpu_rt_host_file_size("/nonexistent_lggpu_host_test_file") == -1, "missing file_size == -1");
    {
        const char* apath = "/tmp/lggpu_host_atomic_test.bin";
        char rbuf[64]{};
        size_t rgot = 0;
        CHECK(lggpu_rt_host_write_file_atomic(apath, payload, sizeof(payload)), "write_file_atomic ok");
        CHECK(lggpu_rt_host_read_file_into(apath, rbuf, sizeof(rbuf), sizeof(payload), &rgot) &&
                  rgot == sizeof(payload) && std::memcmp(rbuf, payload, sizeof(payload)) == 0,
              "write_file_atomic roundtrip");
        std::remove(apath);
        CHECK(!lggpu_rt_host_write_file_atomic("/nonexistent_dir_xyz/atomic.bin", payload, sizeof(payload)),
              "write_file_atomic rejects missing parent dir");
    }

    CHECK(lggpu_rt_parse_on_unless_zero(nullptr, false) == false, "parse_on nullptr false");
    CHECK(lggpu_rt_parse_on_unless_zero(nullptr, true) == true, "parse_on nullptr true");
    CHECK(lggpu_rt_parse_on_unless_zero("", true) == true, "parse_on empty preserves default");
    CHECK(lggpu_rt_parse_on_unless_zero("0", true) == false, "parse_on 0 false");
    CHECK(lggpu_rt_parse_on_unless_zero("1", false) == true, "parse_on 1 true");
    CHECK(lggpu_rt_parse_on_unless_zero("yes", false) == true, "parse_on yes true");
    CHECK(lggpu_rt_parse_first_is("12", '1'), "first_is match");
    CHECK(!lggpu_rt_parse_first_is(nullptr, '1'), "first_is nullptr");
    CHECK(lggpu_rt_parse_present_not_zero(""), "present_not_zero empty");
    CHECK(!lggpu_rt_parse_present_not_zero("0"), "present_not_zero 0");
    CHECK(lggpu_rt_parse_tri(nullptr) == -1 && lggpu_rt_parse_tri("0") == 0 &&
              lggpu_rt_parse_tri("1") == 1 && lggpu_rt_parse_tri("x") == -1,
          "parse_tri");

    int64_t iv = 0;
    CHECK(lggpu_rt_parse_i64("0x20", 0, -100, 100, &iv) && iv == 32, "parse_i64 hex");
    CHECK(!lggpu_rt_parse_i64("32abc", 10, 0, 100, &iv), "parse_i64 rejects trailing junk");
    CHECK(!lggpu_rt_parse_i64("200", 10, 0, 100, &iv), "parse_i64 rejects >max");
    CHECK(lggpu_rt_parse_i64_or("bad", 10, 1, 10, 7) == 7, "parse_i64_or fallback");

    uint64_t uv = 0;
    CHECK(lggpu_rt_parse_u64("0x727000000", 0, 0, UINT64_MAX, &uv) && uv == 0x727000000ULL, "parse_u64 hex");
    CHECK(!lggpu_rt_parse_u64("-1", 10, 0, UINT64_MAX, &uv), "parse_u64 rejects negative");
    CHECK(lggpu_rt_parse_mb_bytes("128", 10, 16, 256, 256ULL << 20) == (128ULL << 20), "parse_mb_bytes ok");
    CHECK(lggpu_rt_parse_mb_bytes("8", 10, 16, 256, 256ULL << 20) == (256ULL << 20), "parse_mb_bytes <min fallback");

    double dv = 0.0;
    CHECK(lggpu_rt_parse_double("64.5", 8.0, 1e6, &dv) && dv == 64.5, "parse_double ok");
    CHECK(!lggpu_rt_parse_double("nan", 0.0, 1e6, &dv), "parse_double rejects nan");

    setenv("LGGPU_HOST_TEST_SWITCH", "0x40", 1);
    CHECK(lggpu_rt_env_present("LGGPU_HOST_TEST_SWITCH"), "env_present");
    CHECK(lggpu_rt_env_i64("LGGPU_HOST_TEST_SWITCH", 0, 0, 100, -1) == 64, "env_i64");
    unsetenv("LGGPU_HOST_TEST_SWITCH");
    CHECK(!lggpu_rt_env_present("LGGPU_HOST_TEST_SWITCH"), "unsetenv");

    struct LogCap {
        int level = -1;
        char msg[256]{};
        int calls = 0;
    } lc;
    auto log_cb = [](int lvl, const char* m, void* ud) {
        auto* c = static_cast<LogCap*>(ud);
        c->level = lvl;
        std::snprintf(c->msg, sizeof(c->msg), "%s", m ? m : "");
        ++c->calls;
    };
    lggpu_rt_set_log_fn(log_cb, &lc);
    lggpu_rt_log(LGGPU_RT_LOG_WARN, "hello %d\n", 42);
    lggpu_rt_set_log_fn(nullptr, nullptr);
    CHECK(lc.calls == 1 && lc.level == LGGPU_RT_LOG_WARN &&
              std::strcmp(lc.msg, "hello 42\n") == 0,
          "log callback captures formatted message");

    char mod_dir[512]{};
    CHECK(lggpu_rt_host_module_dir(
              reinterpret_cast<const void*>(&lggpu_rt_host_module_dir),
              mod_dir,
              sizeof(mod_dir)) &&
              mod_dir[0] != '\0',
          "module_dir resolves self directory");
    CHECK(lggpu_rt_host_module_dir(
              reinterpret_cast<const void*>(&setenv),
              mod_dir,
              sizeof(mod_dir)) &&
              mod_dir[0] == '/',
          "module_dir resolves libc DSO directory");
    CHECK(!lggpu_rt_host_module_dir(nullptr, mod_dir, sizeof(mod_dir)), "module_dir null symbol rejected");
    CHECK(!lggpu_rt_host_module_dir(reinterpret_cast<const void*>(&lggpu_rt_host_module_dir), mod_dir, 1),
          "module_dir 1-byte buffer rejected");
    CHECK(!lggpu_rt_host_module_dir(reinterpret_cast<const void*>(&setenv), mod_dir, 2),
          "module_dir tiny buffer rejected");

    if (g_failures != 0) {
        std::fprintf(stderr, "host_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("host_test: PASS\n");
    return 0;
}
