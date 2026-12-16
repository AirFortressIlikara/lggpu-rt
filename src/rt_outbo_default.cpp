/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_outbo.h"

#include "rt_internal.h"

#include <new>

namespace {

bool default_alloc(
    void*,
    uint64_t va,
    size_t bytes,
    void** cpu_out,
    uint64_t* va_out,
    void** handle_out) {
    auto* bo = new (std::nothrow) lggpu_bo();
    if (bo == nullptr) return false;
    if (lggpu_rt_alloc_gtt_at(va, bytes, bo) != 0) {
        delete bo;
        return false;
    }
    *cpu_out = bo->cpu;
    *va_out = bo->va;
    *handle_out = bo;
    return true;
}

void default_free(void*, void* handle) {
    auto* bo = static_cast<lggpu_bo*>(handle);
    if (bo == nullptr) return;
    (void)lggpu_rt_free_gtt_direct(bo);
    delete bo;
}

const lggpu_rt_outbo_ops kDefaultOps = {
    nullptr,
    &default_alloc,
    &default_free,
};

} // namespace

extern "C" const lggpu_rt_outbo_ops* lggpu_rt_outbo_default_ops(void) {
    return &kDefaultOps;
}
