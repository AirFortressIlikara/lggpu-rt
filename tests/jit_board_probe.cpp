/* SPDX-License-Identifier: MIT */
#include "lggpu_rt.h"
#include "lggpu_rt_image.h"

#include <cmath>
#include <cstdio>
#include <cstring>

int main() {
    if (!lggpu_rt_jit_available()) {
        std::fprintf(stderr, "jit_board_probe: JIT compiler not available\n");
        return 2;
    }
    if (lggpu_rt_init() != 0) {
        std::fprintf(stderr, "jit_board_probe: lggpu_rt_init failed: %s\n", lggpu_rt_last_error());
        return 1;
    }
    const char* src =
        "__kernel void vadd(__global const float* a, __global const float* b, "
        "__global float* c) { int i = get_global_id(0); c[i] = a[i] + b[i]; }\n";
    // Pre-compile/load all JIT kernels before the first dispatch so a subsequent
    // cold fork + code-BO allocation cannot race with an active compute queue.
    const char* saxpy_src =
        "__kernel void saxpy(__global float* y, __global const float* x, "
        "float alpha) { int i = get_global_id(0); y[i] = alpha * x[i] + y[i]; }\n";
    char err[1024] = {};
    const lggpu_kernel_image* img =
        lggpu_rt_jit_load_opencl(src, "vadd", nullptr, 5u, nullptr, err, sizeof(err));
    if (!img) {
        std::fprintf(stderr, "jit_board_probe: compile/load vadd failed: %s\n", err);
        return 1;
    }
    const lggpu_kernel_image* saxpy_img =
        lggpu_rt_jit_load_opencl(saxpy_src, "saxpy", nullptr, 5u, nullptr, err, sizeof(err));
    if (!saxpy_img) {
        std::fprintf(stderr, "jit_board_probe: compile/load saxpy failed: %s\n", err);
        return 1;
    }
    constexpr uint32_t kN = 256;
    const size_t bytes = kN * sizeof(float);
    lggpu_bo* a = lggpu_rt_alloc_gtt(bytes, false);
    lggpu_bo* b = lggpu_rt_alloc_gtt(bytes, false);
    lggpu_bo* c = lggpu_rt_alloc_gtt(bytes, true);
    if (!a || !b || !c) {
        std::fprintf(stderr, "jit_board_probe: alloc failed\n");
        return 1;
    }
    auto* pa = static_cast<float*>(a->cpu);
    auto* pb = static_cast<float*>(b->cpu);
    auto* pc = static_cast<float*>(c->cpu);
    for (uint32_t i = 0; i < kN; ++i) {
        pa[i] = static_cast<float>(i) * 0.5f;
        pb[i] = static_cast<float>(kN - i) * 0.25f;
        pc[i] = -1.0f;
    }

    const uint64_t args[3] = {a->va, b->va, c->va};
    if (lggpu_rt_launch_ptrs_1d(img, args, 3u, kN, 32u, 0u) != 0) {
        std::fprintf(stderr, "jit_board_probe: launch failed\n");
        return 1;
    }
    int bad = 0;
    for (uint32_t i = 0; i < kN; ++i) {
        const float ref = pa[i] + pb[i];
        if (std::fabs(pc[i] - ref) > 1e-6f) ++bad;
    }
    std::printf(
        "jit_board_probe vadd: %s (n=%u bad=%d ka=%u args=%u sgpr=%u vgpr=%u)\n",
        bad == 0 ? "PASS" : "FAIL",
        kN,
        bad,
        lggpu_rt_kernel_kernarg_bytes(img),
        lggpu_rt_kernel_arg_count(img),
        lggpu_rt_kernel_sgpr(img),
        lggpu_rt_kernel_vgpr(img));

    // Typed pointer + scalar JIT test: saxpy(y, x, alpha) — scalar at 8-byte-aligned offset 0x10.
    // Note: lg200-llvm host llc is fixed for 4 B unaligned scalars; board llc pending cross-rebuild.
    const float alpha = 2.5f;
    uint32_t alpha_bits = 0;
    std::memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
    const uint64_t s_ptrs[2] = {c->va, a->va};
    const uint32_t s_scalars[1] = {alpha_bits};
    for (uint32_t i = 0; i < kN; ++i) pc[i] = static_cast<float>(i) * 0.125f;
    if (lggpu_rt_launch_typed_1d(saxpy_img, s_ptrs, 2u, s_scalars, 1u, kN, 32u, 0u) != 0) {
        std::fprintf(stderr, "jit_board_probe saxpy: launch failed\n");
        lggpu_rt_free(a);
        lggpu_rt_free(b);
        lggpu_rt_free(c);
        return 1;
    }
    int bad_s = 0;
    for (uint32_t i = 0; i < kN; ++i) {
        const float ref = alpha * pa[i] + static_cast<float>(i) * 0.125f;
        if (std::fabs(pc[i] - ref) > 1e-5f) ++bad_s;
    }
    std::printf(
        "jit_board_probe saxpy: %s (n=%u bad=%d ka=%u args=%u)\n",
        bad_s == 0 ? "PASS" : "FAIL",
        kN,
        bad_s,
        lggpu_rt_kernel_kernarg_bytes(saxpy_img),
        lggpu_rt_kernel_arg_count(saxpy_img));

    lggpu_rt_free(a);
    lggpu_rt_free(b);
    lggpu_rt_free(c);
    return (bad == 0 && bad_s == 0) ? 0 : 1;
}
