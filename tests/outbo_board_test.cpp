/* SPDX-License-Identifier: MIT */
/* Board smoke test for the output-BO pool using the runtime GTT transport.
 * The window sits in the unused tail of the ORT output-BO window, below the
 * launcher windows and the runtime GTT start (0x900000000); no ORT session is
 * run by this test. */

#include "lggpu_rt.h"
#include "lggpu_rt_outbo.h"

#include <cstdint>
#include <cstdio>

int main(void) {
    if (lggpu_rt_init() != 0) {
        std::fprintf(stderr, "lggpu_rt_init failed\n");
        return 1;
    }
    const lggpu_rt_outbo_ops* ops = lggpu_rt_outbo_default_ops();
    if (ops == nullptr) {
        std::fprintf(stderr, "default ops missing\n");
        return 1;
    }

    const lggpu_rt_outbo_config cfg = {
        0x6E0000000ull, 0x6E4000000ull, 0, 4ull << 20};
    lggpu_rt_outbo_pool* pool = lggpu_rt_outbo_pool_create(&cfg, ops);
    if (pool == nullptr) {
        std::fprintf(stderr, "pool_create failed\n");
        return 1;
    }

    void* cpu1 = nullptr;
    uint64_t va1 = 0;
    if (!lggpu_rt_outbo_alloc(pool, 1 << 20, &cpu1, &va1) ||
        cpu1 == nullptr || va1 != 0x6E0000000ull) {
        std::fprintf(stderr, "alloc 1 MiB failed (va=0x%llx)\n",
                     static_cast<unsigned long long>(va1));
        return 1;
    }
    uint64_t looked_up = 0;
    if (!lggpu_rt_outbo_lookup(pool, cpu1, &looked_up) || looked_up != va1) {
        std::fprintf(stderr, "lookup live BO failed\n");
        return 1;
    }
    int unrelated = 0;
    if (lggpu_rt_outbo_lookup(pool, &unrelated, &looked_up)) {
        std::fprintf(stderr, "lookup unknown pointer succeeded\n");
        return 1;
    }

    void* cpu2 = nullptr;
    uint64_t va2 = 0;
    if (!lggpu_rt_outbo_alloc(pool, 2 << 20, &cpu2, &va2) ||
        cpu2 == nullptr || cpu2 == cpu1 || va2 != va1 + (2ull << 20)) {
        std::fprintf(stderr, "alloc 2 MiB failed (va=0x%llx)\n",
                     static_cast<unsigned long long>(va2));
        return 1;
    }
    if (lggpu_rt_outbo_alloc(pool, 5 << 20, &cpu2, &va2)) {
        std::fprintf(stderr, "max_bytes did not reject 5 MiB\n");
        return 1;
    }

    lggpu_rt_outbo_free(pool, cpu1);
    void* cpu3 = nullptr;
    uint64_t va3 = 0;
    if (!lggpu_rt_outbo_alloc(pool, 1 << 20, &cpu3, &va3) ||
        cpu3 != cpu1 || va3 != va1) {
        std::fprintf(stderr, "reuse did not return the same BO\n");
        return 1;
    }
    lggpu_rt_outbo_free(pool, cpu2);
    lggpu_rt_outbo_free(pool, cpu3);
    lggpu_rt_sync();
    lggpu_rt_outbo_pool_destroy(pool);

    const lggpu_rt_outbo_config small_cfg = {
        0x6E8000000ull, 0x6E8400000ull, 0, 2ull << 20};
    lggpu_rt_outbo_pool* small = lggpu_rt_outbo_pool_create(&small_cfg, ops);
    if (small == nullptr) {
        std::fprintf(stderr, "small pool_create failed\n");
        return 1;
    }
    void* a = nullptr;
    void* b = nullptr;
    void* c = nullptr;
    uint64_t va = 0;
    if (!lggpu_rt_outbo_alloc(small, 2 << 20, &a, &va) ||
        !lggpu_rt_outbo_alloc(small, 2 << 20, &b, &va)) {
        std::fprintf(stderr, "small pool fill failed\n");
        return 1;
    }
    if (lggpu_rt_outbo_alloc(small, 2 << 20, &c, &va)) {
        std::fprintf(stderr, "small window did not exhaust\n");
        return 1;
    }
    lggpu_rt_outbo_free(small, a);
    if (!lggpu_rt_outbo_alloc(small, 2 << 20, &c, &va) || c != a) {
        std::fprintf(stderr, "small pool reuse failed\n");
        return 1;
    }
    lggpu_rt_outbo_free(small, b);
    lggpu_rt_outbo_free(small, c);
    lggpu_rt_sync();
    lggpu_rt_outbo_pool_destroy(small);

    std::printf("outbo_board_test: PASS\n");
    return 0;
}
