/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"
#include "lggpu_rt_pool.h"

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

int fake_alloc_vram(uint64_t va, uint64_t size, lggpu_bo* out) {
    if (g_fail_rc != 0) return g_fail_rc;
    out->va = va;
    out->size = size;
    out->handle = 1;
    out->kind = LGGPU_MEM_VRAM;
    out->suballoc = false;
    out->cpu = reinterpret_cast<void*>(static_cast<uintptr_t>(0x200000));
    return 0;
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

int test_vram_suballoc() {
    g_dummy = true;
    g_fail_rc = 0;
    lggpu_bo* s1 = lggpu_vram_alloc(100);
    lggpu_bo* s2 = lggpu_vram_alloc(8192);
    if (!s1 || !s2) return fail("vram: suballoc failed");
    if (!s1->suballoc || s1->size != 4096 || s2->size != 8192 ||
        s2->va != s1->va + 4096) {
        return fail("vram: suballoc alignment or bump mismatch");
    }
    uint64_t chunk_b = 0, used_b = 0;
    size_t n_chunks = 0;
    lggpu_vram_stats(&chunk_b, &used_b, &n_chunks);
    if (n_chunks != 1 || used_b != 12288) {
        return fail("vram: stats mismatch");
    }
    lggpu_vram_free_slice(s1);
    lggpu_bo* s3 = lggpu_vram_alloc(2048);
    if (!s3 || s3 != s1) return fail("vram: slice reuse mismatch");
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

int test_ensure_bo_contracts() {
    g_dummy = true;
    g_fail_rc = 0;
    struct Ctx {
        uint64_t fail_va = 0;
        uint64_t relocate_from = 0;
        uint64_t relocate_to = 0;
        int frees = 0;
        int gtt_calls = 0;
        int vram_calls = 0;
        int fail_vram = 0;
    } ctx;
    auto alloc_gtt = [](void* ud, uint64_t va, uint64_t sz, lggpu_rt_pool_bo* out) -> int {
        auto* c = static_cast<Ctx*>(ud);
        ++c->gtt_calls;
        if (va == c->fail_va) return -EINVAL;
        out->va = (va == c->relocate_from) ? c->relocate_to : va;
        out->cpu = reinterpret_cast<void*>(static_cast<uintptr_t>(0x300000));
        out->size = sz;
        out->kind = LGGPU_RT_POOL_MEM_GTT;
        return 0;
    };
    auto alloc_vram = [](void* ud, uint64_t va, uint64_t sz, lggpu_rt_pool_bo* out) -> int {
        auto* c = static_cast<Ctx*>(ud);
        ++c->vram_calls;
        if (c->fail_vram) return -ENOMEM;
        out->va = va;
        out->cpu = reinterpret_cast<void*>(static_cast<uintptr_t>(0x400000));
        out->size = sz;
        out->kind = LGGPU_RT_POOL_MEM_VRAM;
        return 0;
    };
    auto free_cb = [](void* ud, const lggpu_rt_pool_bo*) -> int {
        ++static_cast<Ctx*>(ud)->frees;
        return 0;
    };
    const lggpu_rt_pool_ops gtt_ops{&ctx, alloc_gtt, free_cb};
    const lggpu_rt_pool_ops vram_ops{&ctx, alloc_vram, free_cb};

    // Strict VA refuses silent relocation and frees the relocated BO.
    lggpu_rt_pool_bo bo{};
    ctx.relocate_from = 0x727000000ULL;
    ctx.relocate_to = 0x777000000ULL;
    if (lggpu_rt_pool_ensure_bo(&gtt_ops, &bo, 4096, 0x727000000ULL, 1ULL << 28, 16ULL << 30, 0x1000000000ULL, true)) {
        return fail("ensure_bo: strict_va should reject relocated VA");
    }
    if (ctx.frees != 1 || bo.cpu != nullptr) return fail("ensure_bo: strict_va did not free relocated BO");

    // Non-strict steps when fail_va collides, reuses when size >= want, grows on larger want.
    ctx.relocate_from = 0;
    ctx.fail_va = 0x710000000ULL;
    if (!lggpu_rt_pool_ensure_bo(
            &gtt_ops, &bo, 4096, 0x710000000ULL, 1ULL << 28, 16ULL << 30, 0x1000000000ULL, false)) {
        return fail("ensure_bo: step fallback failed");
    }
    if (bo.va != 0x720000000ULL) return fail("ensure_bo: step offset mismatch");
    const int calls_before = ctx.gtt_calls;
    if (!lggpu_rt_pool_ensure_bo(
            &gtt_ops, &bo, 2048, 0x710000000ULL, 1ULL << 28, 16ULL << 30, 0x1000000000ULL, false) ||
        ctx.gtt_calls != calls_before) {
        return fail("ensure_bo: did not reuse sufficient BO");
    }
    if (!lggpu_rt_pool_ensure_bo(
            &gtt_ops, &bo, 8192, 0x710000000ULL, 1ULL << 28, 16ULL << 30, 0x1000000000ULL, false) ||
        bo.size != 8192) {
        return fail("ensure_bo: grow failed");
    }
    lggpu_rt_pool_bo vbo{};
    ctx.fail_vram = 1;
    if (!lggpu_rt_pool_ensure_bo_preferred(&gtt_ops, &vram_ops, &vbo, 4096, 0x780000000ULL, 0x880000000ULL,
                                           1ULL << 30, 0x720000000ULL, 1ULL << 28, 16ULL << 30, 0x1000000000ULL) ||
        vbo.kind != LGGPU_RT_POOL_MEM_GTT || ctx.vram_calls == 0) {
        return fail("ensure_bo_preferred: VRAM->GTT fallback failed");
    }
    return 0;
}

int test_gap_pool() {
    struct Ctx {
        uint64_t deny_va = 0x730000000ULL;
        bool deny_vram = false;
        int freed = 0;
    } ctx;
    auto alloc_gtt = [](void* ud, uint64_t va, uint64_t sz, lggpu_rt_pool_bo* out) -> int {
        auto* c = static_cast<Ctx*>(ud);
        if (va == c->deny_va) return -EINVAL;
        out->va = va;
        out->cpu = reinterpret_cast<void*>(static_cast<uintptr_t>(0x500000));
        out->size = sz;
        out->kind = LGGPU_RT_POOL_MEM_GTT;
        return 0;
    };
    auto alloc_vram = [](void* ud, uint64_t va, uint64_t sz, lggpu_rt_pool_bo* out) -> int {
        auto* c = static_cast<Ctx*>(ud);
        if (c->deny_vram || va == c->deny_va) return -ENOMEM;
        out->va = va;
        out->cpu = reinterpret_cast<void*>(static_cast<uintptr_t>(0x600000));
        out->size = sz;
        out->kind = LGGPU_RT_POOL_MEM_VRAM;
        return 0;
    };
    auto free_cb = [](void* ud, const lggpu_rt_pool_bo*) -> int {
        ++static_cast<Ctx*>(ud)->freed;
        return 0;
    };
    const lggpu_rt_pool_ops gtt_ops{&ctx, alloc_gtt, free_cb};
    const lggpu_rt_pool_ops vram_ops{&ctx, alloc_vram, free_cb};
    const lggpu_rt_va_gap gaps[] = {
        {0x730000000ULL, 0x740000000ULL}, // 256 MiB
        {0x741000000ULL, 0x75E000000ULL}, // 464 MiB
        {0x772000000ULL, 0xFE0000000ULL}, // top gap
    };
    const lggpu_rt_gap_pool_config cfg{gaps, 3, 256ULL << 20, 256, 512, 64, true};
    lggpu_rt_gap_pool* pool = lggpu_rt_gap_pool_create(&cfg, &gtt_ops, &vram_ops);
    if (!pool) return fail("gap_pool: create");

    // Gap 0 has only 1 whole 256 MiB chunk and 0x730000000 is denied, so first chunk skips to gap 1 (0x741000000).
    lggpu_rt_gap_slice s1{};
    if (!lggpu_rt_gap_pool_alloc(pool, 1000, 0, -1, &s1) || s1.va != 0x741000000ULL || !s1.is_vram || !s1.chunk_new) {
        return fail("gap_pool: first alloc should skip denied gap0 into gap1 vram");
    }
    // Second alloc in same chunk should align offset to 256 B (1024).
    lggpu_rt_gap_slice s2{};
    if (!lggpu_rt_gap_pool_alloc(pool, 512, 0, -1, &s2) || s2.va != 0x741000400ULL || s2.chunk_new) {
        return fail("gap_pool: suballoc alignment/reuse mismatch");
    }
    // GTT-first request that exceeds remaining space opens a new 32 MiB GTT chunk in gap 1 at 0x751000000.
    // Wait: gap1 remaining from next_va = 0x741000000 + 256 MiB = 0x751000000;
    // with 32 MiB chunk, whole_end is 0x75D000000 (448 MiB = 14 * 32 MiB).
    lggpu_rt_gap_slice s3{};
    if (!lggpu_rt_gap_pool_alloc(pool, 260ULL << 20, 32ULL << 20, 0, &s3) || s3.is_vram || !s3.chunk_new) {
        return fail("gap_pool: i4 GTT-first chunk override mismatch");
    }
    lggpu_rt_gap_stats st{};
    lggpu_rt_gap_pool_stats(pool, &st);
    if (st.chunks != 2) return fail("gap_pool: stats chunk count");
    lggpu_rt_gap_pool_destroy(pool);
    if (ctx.freed != 2) return fail("gap_pool: destroy did not free chunks");
    return 0;
}

int main() {
    init_fake_ops();
    const TestCase tests[] = {
        {"zero_init_reuse", test_zero_init_reuse},
        {"fail_win_eq_sz", test_fail_win_eq_sz},
        {"fail_win_gt_sz", test_fail_win_gt_sz},
        {"free_list_cap", test_free_list_cap},
        {"vram_suballoc", test_vram_suballoc},
        {"ensure_bo_contracts", test_ensure_bo_contracts},
        {"gap_pool", test_gap_pool},
    };
    int rc = 0;
    for (const auto& tc : tests) rc |= run_in_child(tc);
    std::printf("va_pool_test: %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
