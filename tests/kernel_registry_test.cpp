/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

extern "C" {
int lggpu_rt_init(void) {
    return 0;
}

lggpu_bo* lggpu_rt_alloc_gtt(size_t bytes, bool) {
    lggpu_bo* bo = static_cast<lggpu_bo*>(std::calloc(1, sizeof(lggpu_bo)));
    if (!bo) return nullptr;
    void* mem = std::malloc(bytes ? bytes : 1);
    if (!mem) {
        std::free(bo);
        return nullptr;
    }
    static uint64_t next_va = 0x100000000ull;
    bo->va = next_va;
    next_va += 0x4000;
    bo->cpu = mem;
    bo->size = bytes;
    bo->handle = 0;
    bo->kind = LGGPU_MEM_GTT;
    bo->suballoc = false;
    return bo;
}

uint64_t lggpu_rt_slot_karg_va(unsigned) {
    return 0;
}

const unsigned char* lggpu_rt_find_embedded_kernel(const char*, size_t* out_size) {
    if (out_size) *out_size = 0;
    return nullptr;
}
}

namespace {

struct TempTree {
    char root[64];
    char d1[256];
    char d2[256];
    char p1[512];
    char p2[512];

    TempTree() {
        root[0] = '\0';
        d1[0] = d2[0] = p1[0] = p2[0] = '\0';
    }

    ~TempTree() {
        if (p1[0]) unlink(p1);
        if (p2[0]) unlink(p2);
        if (d1[0]) rmdir(d1);
        if (d2[0]) rmdir(d2);
        if (root[0]) rmdir(root);
    }

    bool setup() {
        std::snprintf(root, sizeof(root), "/tmp/lggpu_kreg_XXXXXX");
        if (!mkdtemp(root)) {
            std::perror("mkdtemp");
            return false;
        }
        std::snprintf(d1, sizeof(d1), "%s/d1", root);
        std::snprintf(d2, sizeof(d2), "%s/d2", root);
        std::snprintf(p1, sizeof(p1), "%s/same.lgb", d1);
        std::snprintf(p2, sizeof(p2), "%s/same.lgb", d2);
        if (mkdir(d1, 0700) != 0 || mkdir(d2, 0700) != 0) {
            std::perror("mkdir");
            return false;
        }
        return true;
    }
};

bool write_lgb(const char* path, uint32_t version) {
    uint32_t w[14] = {};
    w[0] = LGGPU_RT_LGB_MAGIC;
    w[1] = version;
    w[2] = sizeof(w);
    w[6] = 256u; /* kernarg_bytes: required by the ABI check */
    FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::perror("fopen");
        return false;
    }
    const size_t got = std::fwrite(w, sizeof(w[0]), 14, f);
    std::fclose(f);
    return got == 14;
}

int test_cache_invalidation() {
    TempTree tree;
    if (!tree.setup()) return 1;
    if (!write_lgb(tree.p1, 3) || !write_lgb(tree.p2, 4)) return 1;

    lggpu_rt_set_kernel_dir(tree.d1);
    const lggpu_kernel_image* img1 = lggpu_rt_load_kernel("same.lgb");
    if (!img1) {
        std::fprintf(stderr, "FAIL: first load returned null\n");
        return 1;
    }
    if (lggpu_rt_kernel_version(img1) != 3) {
        std::fprintf(stderr, "FAIL: first load version=%u, expected 3\n",
                     lggpu_rt_kernel_version(img1));
        return 1;
    }

    lggpu_rt_set_kernel_dir(tree.d2);
    const lggpu_kernel_image* img2 = lggpu_rt_load_kernel("same.lgb");
    if (!img2) {
        std::fprintf(stderr, "FAIL: second load returned null\n");
        return 1;
    }
    if (img2 == img1) {
        std::fprintf(stderr, "FAIL: set_kernel_dir returned the cached image\n");
        return 1;
    }
    if (lggpu_rt_kernel_version(img2) != 4) {
        std::fprintf(stderr, "FAIL: second load version=%u, expected 4\n",
                     lggpu_rt_kernel_version(img2));
        return 1;
    }
    if (lggpu_rt_kernel_version(img1) != 3) {
        std::fprintf(stderr, "FAIL: previously returned image changed after cache clear\n");
        return 1;
    }

    const lggpu_kernel_image* img3 = lggpu_rt_load_kernel("same.lgb");
    if (img3 != img2) {
        std::fprintf(stderr, "FAIL: second load was not cached\n");
        return 1;
    }

    lggpu_rt_set_kernel_dir(tree.d1);
    if (!write_lgb(tree.p1, 2)) return 1; /* outside ABI 3..6 */
    if (lggpu_rt_load_kernel("same.lgb") != nullptr) {
        std::fprintf(stderr, "FAIL: out-of-range ABI version accepted\n");
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    const int rc = test_cache_invalidation();
    std::printf("kernel_registry_test: %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
