/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

int g_fail_rc = 0;
bool g_dummy = false;

int fake_alloc_gtt(uint64_t va, uint64_t size, lggpu_bo* out) {
    if (g_fail_rc != 0) return g_fail_rc;
    out->va = va;
    out->size = size;
    out->handle = 0;
    out->kind = LGGPU_MEM_GTT;
    out->suballoc = false;
    if (g_dummy) {
        out->cpu = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000));
        return 0;
    }
    void* mem = std::malloc(static_cast<size_t>(size));
    if (!mem) return -ENOMEM;
    out->cpu = mem;
    return 0;
}

int fake_alloc_vram(uint64_t, uint64_t, lggpu_bo*) {
    return -ENOSYS;
}

int fake_free_bo(const lggpu_bo* bo) {
    if (!bo) return 0;
    if (!g_dummy) std::free(bo->cpu);
    return 0;
}

lggpu_transport_ops g_ops = {};

void init_fake_ops() {
    g_ops.alloc_gtt = fake_alloc_gtt;
    g_ops.alloc_vram = fake_alloc_vram;
    g_ops.free_bo = fake_free_bo;
    lggpu_pool_init(&g_ops, -1);
}

int fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
}

int test_zero_init_reuse() {
    g_dummy = false;
    g_fail_rc = 0;
    lggpu_bo* big = lggpu_pool_alloc_gtt(32768, false);
    if (!big) return fail("zero_init: alloc big");
    const size_t big_size = static_cast<size_t>(big->size);
    if (big_size < 32768) return fail("zero_init: big size");
    std::memset(big->cpu, 0xA5, big_size);
    lggpu_pool_free_gtt(big);

    lggpu_bo* small = lggpu_pool_alloc_gtt(16384, true);
    if (!small) return fail("zero_init: alloc small");
    if (small->size != big_size) return fail("zero_init: did not reuse the big BO");
    const unsigned char* p = static_cast<const unsigned char*>(small->cpu);
    for (size_t i = 0; i < big_size; ++i) {
        if (p[i] != 0) {
            std::fprintf(stderr, "FAIL: zero_init: nonzero at %zu of %zu\n", i, big_size);
            return 1;
        }
    }
    lggpu_pool_free_gtt(small);
    return 0;
}

int test_fail_win_eq_sz() {
    g_dummy = false;
    g_fail_rc = 0;
    lggpu_bo* a = lggpu_pool_alloc_gtt(16384, false);
    lggpu_bo* b = lggpu_pool_alloc_gtt(16384, false);
    if (!a || !b) return fail("win==sz: alloc");
    const uint64_t a_va = a->va;
    lggpu_pool_free_gtt(a);
    lggpu_pool_release_free_list();
    g_fail_rc = -EIO;
    lggpu_bo* failed = lggpu_pool_alloc_gtt(16384, false);
    g_fail_rc = 0;
    if (failed) {
        lggpu_pool_free_gtt(failed);
        return fail("win==sz: injected failure did not fail");
    }
    lggpu_bo* c = lggpu_pool_alloc_gtt(16384, false);
    if (!c) return fail("win==sz: alloc after failure");
    if (c->va != a_va) {
        std::fprintf(stderr, "FAIL: win==sz interval lost: got 0x%llx, expected 0x%llx\n",
                     (unsigned long long)c->va, (unsigned long long)a_va);
        return 1;
    }
    return 0;
}

int test_fail_win_gt_sz() {
    g_dummy = false;
    g_fail_rc = 0;
    lggpu_bo* d = lggpu_pool_alloc_gtt(32768, false);
    lggpu_bo* e = lggpu_pool_alloc_gtt(16384, false);
    if (!d || !e) return fail("win>sz: alloc");
    const uint64_t d_va = d->va;
    lggpu_pool_free_gtt(d);
    lggpu_pool_release_free_list();
    g_fail_rc = -EIO;
    lggpu_bo* failed = lggpu_pool_alloc_gtt(16384, false);
    g_fail_rc = 0;
    if (failed) {
        lggpu_pool_free_gtt(failed);
        return fail("win>sz: injected failure did not fail");
    }
    lggpu_bo* f = lggpu_pool_alloc_gtt(32768, false);
    if (!f) return fail("win>sz: alloc after failure");
    if (f->va != d_va) {
        std::fprintf(stderr, "FAIL: win>sz interval lost: got 0x%llx, expected 0x%llx\n",
                     (unsigned long long)f->va, (unsigned long long)d_va);
        return 1;
    }
    return 0;
}

int test_free_list_cap() {
    g_dummy = true;
    g_fail_rc = 0;
    const size_t large = (64ull << 20) + 1ull;
    const size_t n = 8194;  /* the final odd allocation keeps the last free interval below next_va */
    std::vector<lggpu_bo*> bos(n, nullptr);
    for (size_t i = 0; i < n; ++i) {
        bos[i] = lggpu_pool_alloc_gtt(large, false);
        if (!bos[i]) return fail("free-list cap: initial alloc");
    }
    std::vector<uint64_t> freed;
    freed.reserve((n + 1) / 2);
    for (size_t i = 0; i < n; i += 2) {
        freed.push_back(bos[i]->va);
        lggpu_pool_free_gtt(bos[i]);
    }
    std::vector<uint64_t> sorted = freed;
    std::sort(sorted.begin(), sorted.end());
    size_t reused = 0;
    for (size_t i = 0; i < freed.size(); ++i) {
        lggpu_bo* bo = lggpu_pool_alloc_gtt(large, false);
        if (!bo) return fail("free-list cap: reused alloc");
        if (std::binary_search(sorted.begin(), sorted.end(), bo->va)) ++reused;
    }
    if (reused != freed.size()) {
        std::fprintf(stderr, "FAIL: free-list cap: reused %zu/%zu freed intervals\n",
                     reused, freed.size());
        return 1;
    }
    return 0;
}

struct TestCase {
    const char* name;
    int (*fn)(void);
};

int run_in_child(const TestCase& tc) {
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid < 0) {
        std::perror("fork");
        return 1;
    }
    if (pid == 0) {
        const int rc = tc.fn();
        std::fflush(nullptr);
        _exit(rc);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        std::perror("waitpid");
        return 1;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        std::printf("PASS: %s\n", tc.name);
        return 0;
    }
    std::fprintf(stderr, "FAIL: %s (status=0x%x)\n", tc.name, status);
    return 1;
}

} // namespace

int main() {
    init_fake_ops();
    const TestCase tests[] = {
        {"zero_init_reuse", test_zero_init_reuse},
        {"fail_win_eq_sz", test_fail_win_eq_sz},
        {"fail_win_gt_sz", test_fail_win_gt_sz},
        {"free_list_cap", test_free_list_cap},
    };
    int rc = 0;
    for (const auto& tc : tests) rc |= run_in_child(tc);
    std::printf("va_pool_test: %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
