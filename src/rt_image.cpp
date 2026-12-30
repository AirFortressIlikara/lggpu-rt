/* SPDX-License-Identifier: MIT */
#include "lggpu_rt_image.h"
#include "lggpu_rt_host.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

std::once_flag g_waves_once;
uint32_t g_default_waves = 16u;

void init_default_waves(void) {
    g_default_waves = static_cast<uint32_t>(
        lggpu_rt_env_i64("LGGPU_KCD_WAVES", 0, 1, 64, 16));
}

const unsigned char* find_embedded(
    const lggpu_rt_embedded_entry* table,
    size_t table_count,
    lggpu_rt_embedded_lookup_fn lookup_fn,
    const char* name_or_path,
    size_t* out_size) {
    if (out_size) *out_size = 0;
    if (!name_or_path || !*name_or_path) return nullptr;
    if (table && table_count > 0) {
        const lggpu_rt_embedded_entry* e =
            lggpu_rt_find_embedded_entry(table, table_count, name_or_path);
        if (e && e->data && e->size > 0) {
            if (out_size) *out_size = e->size;
            return e->data;
        }
    }
    if (lookup_fn) {
        size_t sz = 0;
        const unsigned char* data = lookup_fn(lggpu_rt_basename(name_or_path), &sz);
        if (data && sz > 0) {
            if (out_size) *out_size = sz;
            return data;
        }
    }
    return nullptr;
}

bool try_read_file(
    const char* path,
    size_t max_bytes,
    lggpu_rt_bytes_alloc_fn alloc_fn,
    void* alloc_ctx,
    size_t* out_bytes) {
    if (!path || !*path) return false;
    const long long sz = lggpu_rt_host_file_size(path);
    if (sz <= 0) return false;
    const size_t n = static_cast<size_t>(sz);
    if (max_bytes > 0 && n > max_bytes) return false;
    /* Read before allocating the caller-owned buffer: if the read fails there
     * is no matching free callback to give the buffer back. */
    std::vector<uint8_t> tmp(n);
    size_t got = 0;
    if (!lggpu_rt_host_read_file_into(path, tmp.data(), n, max_bytes, &got) || got != n) {
        return false;
    }
    void* dst = alloc_fn ? alloc_fn(alloc_ctx, n) : nullptr;
    if (!dst) return false;
    std::memcpy(dst, tmp.data(), n);
    if (out_bytes) *out_bytes = n;
    return true;
}

bool try_read_embedded(
    const lggpu_rt_embedded_entry* table,
    size_t table_count,
    lggpu_rt_embedded_lookup_fn lookup_fn,
    const char* name_or_path,
    size_t max_bytes,
    lggpu_rt_bytes_alloc_fn alloc_fn,
    void* alloc_ctx,
    size_t* out_bytes) {
    size_t sz = 0;
    const unsigned char* data = find_embedded(table, table_count, lookup_fn, name_or_path, &sz);
    if (!data || sz == 0 || (max_bytes > 0 && sz > max_bytes)) return false;
    void* dst = alloc_fn ? alloc_fn(alloc_ctx, sz) : nullptr;
    if (!dst) return false;
    std::memcpy(dst, data, sz);
    if (out_bytes) *out_bytes = sz;
    return true;
}

} // namespace

extern "C" {

bool lggpu_rt_image_parse(
    const void* data,
    size_t bytes,
    lggpu_rt_image_header* out) {
    if (!data || !out || bytes < LGGPU_RT_LGB_HEADER_WORDS * 4u ||
        bytes > LGGPU_RT_LGB_MAX_BYTES || (bytes & 3u) != 0) {
        return false;
    }
    const uint32_t* w = static_cast<const uint32_t*>(data);
    if (w[0] != LGGPU_RT_LGB_MAGIC_VAL || w[2] != bytes) {
        return false;
    }
    if (w[4] > LGGPU_RT_LGB_MAX_ARGUMENTS || w[5] > LGGPU_RT_LGB_MAX_PATCHES) {
        return false;
    }
    const uint32_t hdr_words = LGGPU_RT_LGB_HEADER_WORDS + 4u * w[4] + 2u * w[5];
    const uint64_t hdr_bytes = static_cast<uint64_t>(hdr_words) * 4ull;
    if (hdr_bytes > bytes) {
        return false;
    }
    if (hdr_bytes + static_cast<uint64_t>(w[11]) > bytes) {
        return false;
    }
    out->version = w[1];
    out->total_bytes = w[2];
    out->code_bytes = w[3];
    out->arg_count = w[4];
    out->patch_count = w[5];
    out->kernarg_bytes = w[6];
    out->vgpr = w[7];
    out->sgpr = w[8];
    out->insn_bytes = w[11];
    out->code_start_word = hdr_words;
    return true;
}

bool lggpu_rt_image_parse_abi(
    const void* data,
    size_t bytes,
    uint32_t min_ver,
    uint32_t max_ver,
    bool require_no_patches,
    lggpu_rt_image_header* out) {
    lggpu_rt_image_header hdr{};
    if (!lggpu_rt_image_parse(data, bytes, &hdr)) {
        return false;
    }
    if (hdr.version < min_ver || hdr.version > max_ver) {
        return false;
    }
    if (require_no_patches && hdr.patch_count != 0) {
        return false;
    }
    if (hdr.kernarg_bytes == 0 || hdr.kernarg_bytes > LGGPU_RT_LGB_MAX_INPUT_BYTES) {
        return false;
    }
    if (static_cast<uint64_t>(hdr.code_start_word) * 4ull +
            static_cast<uint64_t>(hdr.code_bytes) > bytes) {
        return false;
    }
    *out = hdr;
    return true;
}

bool lggpu_rt_image_arg(
    const void* data,
    const lggpu_rt_image_header* hdr,
    uint32_t index,
    lggpu_rt_arg_desc* out) {
    if (!data || !hdr || !out || index >= hdr->arg_count) {
        return false;
    }
    const uint32_t* w = static_cast<const uint32_t*>(data);
    const uint32_t base = LGGPU_RT_LGB_HEADER_WORDS + 4u * index;
    out->kind = w[base + 0u];
    out->size = w[base + 1u];
    out->off = w[base + 2u];
    return true;
}

uint64_t lggpu_rt_image_fnv1a64(const void* data, size_t bytes) {
    if (!data && bytes != 0) return 0;
    const unsigned char* p = static_cast<const unsigned char*>(data);
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

uint64_t lggpu_rt_image_fnv1a64_sampled(
    const void* data,
    size_t bytes,
    size_t window_bytes) {
    if (!data || bytes == 0 || window_bytes == 0 || bytes <= window_bytes) {
        return lggpu_rt_image_fnv1a64(data, bytes);
    }
    const unsigned char* p = static_cast<const unsigned char*>(data);
    const size_t offs[4] = {0u, bytes / 4u, bytes / 2u, bytes - window_bytes};
    uint64_t h = 0xcbf29ce484222325ull;
    for (int win = 0; win < 4; ++win) {
        const size_t off = offs[win];
        const size_t rem = bytes - off;
        const size_t len = rem < window_bytes ? rem : window_bytes;
        for (size_t i = 0; i < len; ++i) {
            h ^= p[off + i];
            h *= 0x100000001b3ull;
        }
    }
    return h;
}

void lggpu_rt_image_patch_slot_karg(
    uint32_t* code_words,
    uint32_t insn_words,
    uint32_t arg_count,
    uint64_t slot_karg_va) {
    if (!code_words || insn_words < 2u || (slot_karg_va >> 32) != 7ull) {
        return;
    }
    const uint32_t scan =
        (arg_count <= 8u) ? (insn_words < 128u ? insn_words : 128u) : insn_words;
    for (uint32_t i = 0; i + 1u < scan; ++i) {
        const uint32_t v = code_words[i];
        const bool in_karg_range = (arg_count <= 8u)
            ? (v >= 0x10800u && v < 0x11000u)
            : (v >= 0x10800u && v < 0x10900u);
        if (in_karg_range && (code_words[i + 1u] & 0xffff00ffu) == 0x50680000u &&
            (arg_count <= 8u || i < 260u ||
             (i + 2u < insn_words && code_words[i + 2u] == 0x40001400u))) {
            code_words[i] = static_cast<uint32_t>(
                (slot_karg_va + 0x800ull + (v - 0x10800u)) & 0xffffffffull);
        }
    }
}

uint32_t lggpu_rt_geom_default_waves(void) {
    std::call_once(g_waves_once, init_default_waves);
    return g_default_waves;
}

lggpu_rt_image_source lggpu_rt_resolve_image(
    const char* name_or_path,
    const char* dir_override,
    const lggpu_rt_embedded_entry* table,
    size_t table_count,
    lggpu_rt_embedded_lookup_fn lookup_fn,
    bool prefer_file,
    size_t max_bytes,
    lggpu_rt_bytes_alloc_fn alloc_fn,
    void* alloc_ctx,
    size_t* out_bytes) {
    if (out_bytes) *out_bytes = 0;
    if (!name_or_path || !*name_or_path || !alloc_fn) return LGGPU_RT_IMAGE_SRC_NONE;

    const bool has_slash = std::strchr(name_or_path, '/') != nullptr;
    const bool has_dir = !has_slash && dir_override != nullptr && *dir_override != '\0';
    std::string dir_path;
    if (has_dir) {
        dir_path = std::string(dir_override) + "/" + name_or_path;
    }

    if (prefer_file) {
        const char* primary = has_dir ? dir_path.c_str() : name_or_path;
        if (try_read_file(primary, max_bytes, alloc_fn, alloc_ctx, out_bytes)) {
            return LGGPU_RT_IMAGE_SRC_FILE;
        }
        if (try_read_embedded(
                table, table_count, lookup_fn, name_or_path, max_bytes, alloc_fn, alloc_ctx, out_bytes)) {
            return LGGPU_RT_IMAGE_SRC_EMBEDDED;
        }
        if (has_dir && try_read_file(name_or_path, max_bytes, alloc_fn, alloc_ctx, out_bytes)) {
            return LGGPU_RT_IMAGE_SRC_FILE;
        }
        return LGGPU_RT_IMAGE_SRC_NONE;
    }

    if (try_read_embedded(
            table, table_count, lookup_fn, name_or_path, max_bytes, alloc_fn, alloc_ctx, out_bytes)) {
        return LGGPU_RT_IMAGE_SRC_EMBEDDED;
    }
    const char* fallback = has_dir ? dir_path.c_str() : name_or_path;
    if (try_read_file(fallback, max_bytes, alloc_fn, alloc_ctx, out_bytes)) {
        return LGGPU_RT_IMAGE_SRC_FILE;
    }
    if (has_dir && try_read_file(name_or_path, max_bytes, alloc_fn, alloc_ctx, out_bytes)) {
        return LGGPU_RT_IMAGE_SRC_FILE;
    }
    return LGGPU_RT_IMAGE_SRC_NONE;
}

lggpu_rt_image_source lggpu_rt_check_image_source(
    const char* name_or_path,
    const char* dir_override,
    const lggpu_rt_embedded_entry* table,
    size_t table_count,
    lggpu_rt_embedded_lookup_fn lookup_fn,
    bool prefer_file) {
    if (!name_or_path || !*name_or_path) return LGGPU_RT_IMAGE_SRC_NONE;
    const bool has_slash = std::strchr(name_or_path, '/') != nullptr;
    const bool has_dir = !has_slash && dir_override != nullptr && *dir_override != '\0';
    std::string dir_path;
    if (has_dir) {
        dir_path = std::string(dir_override) + "/" + name_or_path;
    }
    size_t emb_sz = 0;
    const bool has_emb = find_embedded(table, table_count, lookup_fn, name_or_path, &emb_sz) != nullptr;
    if (prefer_file) {
        const char* primary = has_dir ? dir_path.c_str() : name_or_path;
        if (lggpu_rt_host_file_size(primary) > 0) return LGGPU_RT_IMAGE_SRC_FILE;
        if (has_emb) return LGGPU_RT_IMAGE_SRC_EMBEDDED;
        if (has_dir && lggpu_rt_host_file_size(name_or_path) > 0) return LGGPU_RT_IMAGE_SRC_FILE;
        return LGGPU_RT_IMAGE_SRC_NONE;
    }
    if (has_emb) return LGGPU_RT_IMAGE_SRC_EMBEDDED;
    const char* fallback = has_dir ? dir_path.c_str() : name_or_path;
    if (lggpu_rt_host_file_size(fallback) > 0) return LGGPU_RT_IMAGE_SRC_FILE;
    if (has_dir && lggpu_rt_host_file_size(name_or_path) > 0) return LGGPU_RT_IMAGE_SRC_FILE;
    return LGGPU_RT_IMAGE_SRC_NONE;
}

void lggpu_rt_image_prepare_slot_copy(
    const void* raw_bytes,
    size_t raw_size,
    const lggpu_rt_image_header* hdr,
    unsigned slot,
    uint64_t slot_karg_va,
    void* dst_cpu) {
    if (!raw_bytes || raw_size == 0 || !dst_cpu) return;
    std::memcpy(dst_cpu, raw_bytes, raw_size);
    if (hdr && hdr->version < 6u && slot != 0u) {
        uint32_t* code = static_cast<uint32_t*>(dst_cpu) + hdr->code_start_word;
        lggpu_rt_image_patch_slot_karg(
            code, hdr->insn_bytes / 4u, hdr->arg_count, slot_karg_va);
        __sync_synchronize();
    }
}

} // extern "C"
