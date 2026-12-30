/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"
#include "lggpu_rt_host.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct lggpu_kernel_image {
    bool loaded = false;
    std::string name;
    uint32_t version = 0;
    uint32_t arg_count = 0;
    uint32_t kernarg_bytes = 0;
    uint32_t vgpr = 0;
    uint32_t sgpr = 0;
    uint32_t insn_bytes = 0;
    uint32_t code_start_word = 0;
    std::vector<uint32_t> header;
    std::vector<uint8_t> raw_bytes;
    lggpu_bo* slot_bo[LGGPU_RT_RING_SLOTS]{};
};

namespace {

std::mutex g_kreg_mu;
std::string g_kernel_dir_override;
std::unordered_map<std::string, lggpu_kernel_image*> g_images;

void* vec_alloc_cb(void* ctx, size_t bytes) {
    auto* out = static_cast<std::vector<uint8_t>*>(ctx);
    out->resize(bytes);
    return out->data();
}

bool resolve_kernel_bytes(const char* name_or_path, std::vector<uint8_t>* out) {
    if (!name_or_path || !*name_or_path) return false;
    std::string dir = g_kernel_dir_override;
    if (dir.empty()) {
        if (const char* env_dir = lggpu_rt_env_str("LGGPU_KERNEL_DIR"); env_dir && *env_dir) {
            dir = env_dir;
        }
    }
    const bool prefer_file =
        std::strchr(name_or_path, '/') != nullptr || !dir.empty();
    size_t got = 0;
    const lggpu_rt_image_source src = lggpu_rt_resolve_image(
        name_or_path, dir.empty() ? nullptr : dir.c_str(), nullptr, 0,
        &lggpu_rt_find_embedded_kernel, prefer_file, LGGPU_RT_LGB_MAX_BYTES,
        &vec_alloc_cb, out, &got);
    if (src == LGGPU_RT_IMAGE_SRC_NONE) {
        out->clear();
        return false;
    }
    return true;
}

} // namespace

void lggpu_rt_set_kernel_dir(const char* dir) {
    std::lock_guard<std::mutex> lk(g_kreg_mu);
    /* Images are process-lifetime objects (the API returns raw pointers and has
     * no unload); drop the lookup cache so future loads resolve against the new
     * directory without invalidating already-returned image pointers. */
    g_kernel_dir_override = dir ? dir : "";
    g_images.clear();
}

const lggpu_kernel_image* lggpu_rt_load_kernel(const char* name_or_path) {
    if (!name_or_path || !*name_or_path) return nullptr;
    if (lggpu_rt_init() != 0) return nullptr;

    std::lock_guard<std::mutex> lk(g_kreg_mu);
    auto it = g_images.find(name_or_path);
    if (it != g_images.end()) return it->second;

    std::vector<uint8_t> bytes;
    if (!resolve_kernel_bytes(name_or_path, &bytes)) {
        lggpu_rt_log(LGGPU_RT_LOG_WARN, "lggpu-rt: cannot locate kernel image %s\n", name_or_path);
        return nullptr;
    }
    if (bytes.size() < LGGPU_RT_LGB_HEADER_WORDS * 4u ||
        bytes.size() > LGGPU_RT_LGB_MAX_BYTES) {
        lggpu_rt_log(LGGPU_RT_LOG_WARN, "lggpu-rt: bad image size %zu for %s\n", bytes.size(), name_or_path);
        return nullptr;
    }
    lggpu_rt_image_header hdr{};
    if (!lggpu_rt_image_parse_abi(bytes.data(), bytes.size(), 3u, 6u, false, &hdr)) {
        lggpu_rt_log(LGGPU_RT_LOG_WARN, "lggpu-rt: bad .lgb header in %s\n", name_or_path);
        return nullptr;
    }

    lggpu_bo* bo0 = lggpu_rt_alloc_gtt(bytes.size(), false);
    if (!bo0) return nullptr;
    std::memcpy(bo0->cpu, bytes.data(), bytes.size());

    const uint32_t* w = reinterpret_cast<const uint32_t*>(bytes.data());
    auto* img = new lggpu_kernel_image{};
    img->loaded = true;
    img->name = name_or_path;
    img->version = hdr.version;
    img->arg_count = hdr.arg_count;
    img->kernarg_bytes = hdr.kernarg_bytes;
    img->vgpr = hdr.vgpr;
    img->sgpr = hdr.sgpr;
    img->insn_bytes = hdr.insn_bytes;
    img->code_start_word = hdr.code_start_word;
    img->header.assign(w, w + hdr.code_start_word);
    img->raw_bytes = std::move(bytes);
    img->slot_bo[0] = bo0;

    g_images.emplace(name_or_path, img);
    return img;
}

uint32_t lggpu_rt_kernel_version(const lggpu_kernel_image* img) {
    return img ? img->version : 0u;
}
uint32_t lggpu_rt_kernel_arg_count(const lggpu_kernel_image* img) {
    return img ? img->arg_count : 0u;
}
uint32_t lggpu_rt_kernel_kernarg_bytes(const lggpu_kernel_image* img) {
    return img ? img->kernarg_bytes : 0u;
}
uint32_t lggpu_rt_kernel_sgpr(const lggpu_kernel_image* img) {
    return img ? img->sgpr : 0u;
}
uint32_t lggpu_rt_kernel_vgpr(const lggpu_kernel_image* img) {
    return img ? img->vgpr : 0u;
}

bool lggpu_rt_kernel_arg(const lggpu_kernel_image* img, uint32_t idx, lggpu_kernel_arg_desc* out) {
    if (!img || !out || idx >= img->arg_count) return false;
    const uint32_t* hdr = img->header.data();
    out->kind = hdr[14u + 4u * idx + 0u];
    out->size = hdr[14u + 4u * idx + 1u];
    out->off  = hdr[14u + 4u * idx + 2u];
    return true;
}

static lggpu_bo* ensure_slot_bo(const lggpu_kernel_image* img_in, unsigned slot) {
    if (!img_in || !img_in->loaded) return nullptr;
    const unsigned s = slot % LGGPU_RT_RING_SLOTS;
    if (img_in->version >= 6 || s == 0u || img_in->raw_bytes.empty()) {
        return img_in->slot_bo[0];
    }
    std::lock_guard<std::mutex> lk(g_kreg_mu);
    auto* img = const_cast<lggpu_kernel_image*>(img_in);
    if (img->slot_bo[s] != nullptr) return img->slot_bo[s];
    lggpu_bo* bo = lggpu_rt_alloc_gtt(img->raw_bytes.size(), false);
    if (!bo) return nullptr;
    lggpu_rt_image_header hdr{};
    hdr.version = img->version;
    hdr.arg_count = img->arg_count;
    hdr.insn_bytes = img->insn_bytes;
    hdr.code_start_word = img->code_start_word;
    lggpu_rt_image_prepare_slot_copy(
        img->raw_bytes.data(), img->raw_bytes.size(), &hdr, s,
        lggpu_rt_slot_karg_va(s), bo->cpu);
    img->slot_bo[s] = bo;
    return bo;
}

uint64_t lggpu_rt_kernel_prog_va(const lggpu_kernel_image* img, unsigned slot) {
    lggpu_bo* bo = ensure_slot_bo(img, slot);
    if (!bo) return 0;
    return bo->va + static_cast<uint64_t>(img->code_start_word) * 4ull;
}

void* lggpu_rt_kernel_code_cpu(const lggpu_kernel_image* img, unsigned slot) {
    lggpu_bo* bo = ensure_slot_bo(img, slot);
    return bo ? bo->cpu : nullptr;
}

uint32_t lggpu_rt_kernel_code_bytes(const lggpu_kernel_image* img) {
    return img ? img->insn_bytes : 0;
}

bool lggpu_rt_kernel_build_kernarg(
    const lggpu_kernel_image* img,
    const uint64_t* args,
    uint32_t n_args,
    uint8_t* out,
    size_t out_bytes,
    uint64_t items,
    uint32_t groups,
    uint32_t wg) {
    if (!img) return false;
    lggpu_rt_image_header hdr{};
    hdr.version = img->version;
    hdr.arg_count = img->arg_count;
    hdr.kernarg_bytes = img->kernarg_bytes;
    hdr.sgpr = img->sgpr;
    hdr.vgpr = img->vgpr;
    hdr.insn_bytes = img->insn_bytes;
    hdr.code_start_word = img->code_start_word;
    return lggpu_rt_image_build_kernarg(
        img->header.data(), &hdr, args, n_args, out, out_bytes, true, items, groups, wg);
}

const lggpu_kernel_image* lggpu_rt_jit_load_opencl(
    const char* source,
    const char* kernel_name,
    const char* options,
    uint32_t abi_version,
    const char* cache_dir,
    char* err_buf,
    size_t err_cap) {
    char path_buf[1024] = {};
    size_t sz = 0;
    if (!lggpu_rt_jit_compile_opencl(
            source, kernel_name, options, abi_version, cache_dir,
            path_buf, sizeof(path_buf), &sz, err_buf, err_cap)) {
        return nullptr;
    }
    const lggpu_kernel_image* img = lggpu_rt_load_kernel(path_buf);
    if (!img && err_buf && err_cap > 0) {
        std::snprintf(err_buf, err_cap, "lggpu-jit: lggpu_rt_load_kernel() failed on compiled .lgb");
    }
    return img;
}
