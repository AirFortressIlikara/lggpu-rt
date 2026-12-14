/* SPDX-License-Identifier: MIT */
#include "rt_internal.h"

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

std::string basename_of(const char* s) {
    if (!s) return "";
    const char* slash = std::strrchr(s, '/');
    return slash ? std::string(slash + 1) : std::string(s);
}

bool read_disk_file(const char* path, std::vector<uint8_t>* out) {
    if (!path || !*path) return false;
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > (16L << 20)) {
        std::fclose(f);
        return false;
    }
    out->resize(static_cast<size_t>(sz));
    size_t got = std::fread(out->data(), 1, out->size(), f);
    std::fclose(f);
    if (got != out->size()) {
        out->clear();
        return false;
    }
    return true;
}

bool read_embedded(const char* name_or_path, std::vector<uint8_t>* out) {
    const std::string base = basename_of(name_or_path);
    size_t sz = 0;
    const unsigned char* data = lggpu_rt_find_embedded_kernel(base.c_str(), &sz);
    if (!data || sz == 0) return false;
    out->assign(data, data + sz);
    return true;
}

bool resolve_kernel_bytes(const char* name_or_path, std::vector<uint8_t>* out) {
    if (!name_or_path || !*name_or_path) return false;
    if (std::strchr(name_or_path, '/') != nullptr) {
        if (read_disk_file(name_or_path, out)) return true;
        return read_embedded(name_or_path, out);
    }
    std::string dir = g_kernel_dir_override;
    if (dir.empty()) {
        const char* env_dir = std::getenv("LGGPU_KERNEL_DIR");
        if (env_dir && *env_dir) dir = env_dir;
    }
    if (!dir.empty()) {
        std::string full = dir + "/" + name_or_path;
        if (read_disk_file(full.c_str(), out)) return true;
    }
    if (read_embedded(name_or_path, out)) return true;
    return read_disk_file(name_or_path, out);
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
        std::fprintf(stderr, "lggpu-rt: cannot locate kernel image %s\n", name_or_path);
        return nullptr;
    }
    if (bytes.size() < 56 || bytes.size() > (1u << 20)) {
        std::fprintf(stderr, "lggpu-rt: bad image size %zu for %s\n", bytes.size(), name_or_path);
        return nullptr;
    }
    const uint32_t* w = reinterpret_cast<const uint32_t*>(bytes.data());
    if (w[0] != LGGPU_RT_LGB_MAGIC || w[2] != bytes.size()) {
        std::fprintf(stderr, "lggpu-rt: bad .lgb header in %s\n", name_or_path);
        return nullptr;
    }
    const uint32_t hdr_words = 14u + 4u * w[4] + 2u * w[5];
    if (static_cast<size_t>(hdr_words) * 4u > bytes.size()) {
        std::fprintf(stderr, "lggpu-rt: truncated header in %s\n", name_or_path);
        return nullptr;
    }

    lggpu_bo* bo0 = lggpu_rt_alloc_gtt(bytes.size(), false);
    if (!bo0) return nullptr;
    std::memcpy(bo0->cpu, bytes.data(), bytes.size());

    auto* img = new lggpu_kernel_image{};
    img->loaded = true;
    img->name = name_or_path;
    img->version = w[1];
    img->arg_count = w[4];
    img->kernarg_bytes = w[6];
    img->vgpr = w[7];
    img->sgpr = w[8];
    img->insn_bytes = w[11];
    img->code_start_word = hdr_words;
    img->header.assign(w, w + hdr_words);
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
    std::memcpy(bo->cpu, img->raw_bytes.data(), img->raw_bytes.size());
    const uint64_t slot_karg_va = lggpu_rt_slot_karg_va(s);
    if ((slot_karg_va >> 32) == 7ull) {
        uint32_t* code = static_cast<uint32_t*>(bo->cpu) + img->code_start_word;
        const uint32_t n_words = img->insn_bytes / 4u;
        const uint32_t scan =
            (img->arg_count <= 8u) ? (n_words < 128u ? n_words : 128u) : n_words;
        for (uint32_t i = 0; i + 1u < scan; ++i) {
            const uint32_t v = code[i];
            const bool in_karg_range = (img->arg_count <= 8u)
                ? (v >= 0x10800u && v < 0x11000u)
                : (v >= 0x10800u && v < 0x10900u);
            if (in_karg_range && (code[i + 1u] & 0xffff00ffu) == 0x50680000u &&
                (img->arg_count <= 8u || i < 260u ||
                 (i + 2u < n_words && code[i + 2u] == 0x40001400u))) {
                code[i] = static_cast<uint32_t>(
                    (slot_karg_va + 0x800ull + (v - 0x10800u)) & 0xffffffffull);
            }
        }
    }
    __sync_synchronize();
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
