/* SPDX-License-Identifier: MIT */
#ifndef LGGPU_RT_IMAGE_H
#define LGGPU_RT_IMAGE_H

/*
 * .lgb native kernel image parsing, FNV-1a fingerprinting, ABI<6 karg slot
 * patching, and GEMM/grid geometry helpers shared across lggpu-rt, torch, and ORT.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LGGPU_RT_IMAGE_API __attribute__((visibility("default")))
#else
#define LGGPU_RT_IMAGE_API
#endif

#define LGGPU_RT_LGB_MAGIC_VAL 0x4c47434cu
#define LGGPU_RT_LGB_HEADER_WORDS 14u
#define LGGPU_RT_LGB_MAX_PUBLIC_BYTES 1536u
#define LGGPU_RT_LGB_MAX_INPUT_BYTES 1664u
#define LGGPU_RT_LGB_MAX_ARGUMENTS 255u
#define LGGPU_RT_LGB_MAX_PATCHES 15u
#define LGGPU_RT_LGB_MAX_BYTES (16u << 20)

typedef struct lggpu_rt_image_header {
    uint32_t version;
    uint32_t total_bytes;
    uint32_t code_bytes;      /* w[3]: padded executable section bytes */
    uint32_t arg_count;       /* w[4] */
    uint32_t patch_count;     /* w[5] */
    uint32_t kernarg_bytes;   /* w[6] */
    uint32_t vgpr;            /* w[7] */
    uint32_t sgpr;            /* w[8] */
    uint32_t insn_bytes;      /* w[11]: unpadded kernel function bytes */
    uint32_t code_start_word; /* 14 + 4*arg_count + 2*patch_count */
} lggpu_rt_image_header;

typedef struct lggpu_rt_arg_desc {
    uint32_t kind;
    uint32_t size;
    uint32_t off;
} lggpu_rt_arg_desc;

typedef struct lggpu_rt_geom {
    uint32_t blocks;
    uint32_t rows_real;
    uint32_t cols;
    uint32_t gmagic;
    uint32_t gshift;
    uint32_t groups;
    uint32_t items;
    uint32_t grid;
    uint32_t wg;
    uint32_t waves;
} lggpu_rt_geom;

/* Basic .lgb container parse (validates magic, total_bytes, header/code bounds). */
LGGPU_RT_IMAGE_API bool lggpu_rt_image_parse(
    const void* data,
    size_t bytes,
    lggpu_rt_image_header* out);

/* Strict ABI parse: checks ABI version in [min_ver, max_ver], arg/patch limits,
 * kernarg_bytes in [1, LGGPU_RT_LGB_MAX_INPUT_BYTES], and optionally requires
 * patch_count == 0. */
LGGPU_RT_IMAGE_API bool lggpu_rt_image_parse_abi(
    const void* data,
    size_t bytes,
    uint32_t min_ver,
    uint32_t max_ver,
    bool require_no_patches,
    lggpu_rt_image_header* out);

LGGPU_RT_IMAGE_API bool lggpu_rt_image_arg(
    const void* data,
    const lggpu_rt_image_header* hdr,
    uint32_t index,
    lggpu_rt_arg_desc* out);

/* FNV-1a 64 over the full image byte span. */
LGGPU_RT_IMAGE_API uint64_t lggpu_rt_image_fnv1a64(
    const void* data,
    size_t bytes);

/* FNV-1a 64 sampled over 4 windows (0, 1/4, 1/2, tail) when bytes > window_bytes,
 * or over the full byte span otherwise. */
LGGPU_RT_IMAGE_API uint64_t lggpu_rt_image_fnv1a64_sampled(
    const void* data,
    size_t bytes,
    size_t window_bytes);

/* Rewrite ABI < 6 hardcoded slot-0 kernarg VAs (0x10800..0x11000) in the code
 * words for the given ring slot's kernarg VA. */
LGGPU_RT_IMAGE_API void lggpu_rt_image_patch_slot_karg(
    uint32_t* code_words,
    uint32_t insn_words,
    uint32_t arg_count,
    uint64_t slot_karg_va);

/* Cached read of LGGPU_KCD_WAVES (defaults to 16 if unset/out of [1, 64]). */
LGGPU_RT_IMAGE_API uint32_t lggpu_rt_geom_default_waves(void);

/* Write the 100-byte OpenCL/Rusticl geometry record at base + rec_off.  The
 * leading 48 bytes are zeroed so callers may pass an uninitialised buffer. */
static inline void lggpu_rt_write_geom_record(
    uint8_t* base,
    uint32_t rec_off,
    uint64_t items,
    uint32_t groups,
    uint32_t wg) {
    uint64_t v64;
    uint32_t v32;
    __builtin_memset(base + rec_off, 0, 48);
    v64 = items; __builtin_memcpy(base + rec_off + 48, &v64, 8);
    v64 = 1;     __builtin_memcpy(base + rec_off + 56, &v64, 8);
    v64 = 1;     __builtin_memcpy(base + rec_off + 64, &v64, 8);
    v32 = groups; __builtin_memcpy(base + rec_off + 72, &v32, 4);
    v32 = 1;     __builtin_memcpy(base + rec_off + 76, &v32, 4);
    v32 = 1;     __builtin_memcpy(base + rec_off + 80, &v32, 4);
    v32 = 1u | ((groups & 0xffffu) << 8); __builtin_memcpy(base + rec_off + 84, &v32, 4);
    v32 = wg;    __builtin_memcpy(base + rec_off + 88, &v32, 4);
    v32 = 1;     __builtin_memcpy(base + rec_off + 92, &v32, 4);
    v32 = 1;     __builtin_memcpy(base + rec_off + 96, &v32, 4);
}

/* Fill positional arguments `args[0..hdr->arg_count-1]` from `header_words`
 * into `out[0..out_bytes-1]`.  Pointers (kind == 1) must be 8 bytes; scalars
 * take the low `size` bytes of `args[i]` (little-endian, 1..8 bytes). */
static inline bool lggpu_rt_image_fill_args(
    const void* header_words,
    const lggpu_rt_image_header* hdr,
    const uint64_t* args,
    uint32_t n_args,
    uint8_t* out,
    size_t out_bytes,
    uint32_t* out_args_end) {
    if (!header_words || !hdr || !out) return false;
    if (hdr->arg_count > n_args) return false;
    if (hdr->arg_count > 0 && !args) return false;
    const uint32_t* w = (const uint32_t*)header_words;
    uint32_t args_end = 0;
    for (uint32_t i = 0; i < hdr->arg_count; ++i) {
        const uint32_t kind = w[LGGPU_RT_LGB_HEADER_WORDS + 4u * i + 0u];
        const uint32_t size = w[LGGPU_RT_LGB_HEADER_WORDS + 4u * i + 1u];
        const uint32_t off  = w[LGGPU_RT_LGB_HEADER_WORDS + 4u * i + 2u];
        if (kind == 1u && size != 8u) return false;
        if (size == 0u || size > 8u) return false;
        if ((uint64_t)off + (uint64_t)size > (uint64_t)out_bytes) return false;
        __builtin_memcpy(out + off, &args[i], size);
        const uint32_t end = off + size;
        if (end > args_end) args_end = end;
    }
    if (out_args_end) *out_args_end = args_end;
    return true;
}

/* Fill positional arguments and optionally write the 100-byte ABI-5 geometry
 * record at `hdr->kernarg_bytes - 100`, verifying no overlap with args. */
static inline bool lggpu_rt_image_build_kernarg(
    const void* header_words,
    const lggpu_rt_image_header* hdr,
    const uint64_t* args,
    uint32_t n_args,
    uint8_t* out,
    size_t out_bytes,
    bool write_geom100,
    uint64_t items,
    uint32_t groups,
    uint32_t wg) {
    if (!hdr || !out || out_bytes < hdr->kernarg_bytes) return false;
    uint32_t args_end = 0;
    if (!lggpu_rt_image_fill_args(
            header_words, hdr, args, n_args, out, out_bytes, &args_end)) {
        return false;
    }
    if (write_geom100) {
        if (hdr->kernarg_bytes < 100u) return false;
        const uint32_t rec = hdr->kernarg_bytes - 100u;
        if (rec < args_end) return false;
        lggpu_rt_write_geom_record(out, rec, items, groups, wg);
    }
    return true;
}

static inline uint32_t lggpu_rt_image_args_end(
    const void* header_words,
    const lggpu_rt_image_header* hdr) {
    if (!header_words || !hdr) return 0u;
    const uint32_t* w = (const uint32_t*)header_words;
    uint32_t args_end = 0u;
    for (uint32_t i = 0; i < hdr->arg_count; ++i) {
        const uint32_t size = w[LGGPU_RT_LGB_HEADER_WORDS + 4u * i + 1u];
        const uint32_t off  = w[LGGPU_RT_LGB_HEADER_WORDS + 4u * i + 2u];
        if (off + size > args_end) args_end = off + size;
    }
    return args_end;
}

/* Fill separated pointer (`kind == 1`, 8 B) and 32-bit scalar (`kind != 1`,
 * 4 B) positional arguments into `out[0..out_bytes-1]`. */
static inline bool lggpu_rt_image_fill_typed_args(
    const void* header_words,
    const lggpu_rt_image_header* hdr,
    const uint64_t* ptrs,
    uint32_t n_ptrs,
    const uint32_t* scalars,
    uint32_t n_scalars,
    uint8_t* out,
    size_t out_bytes,
    uint32_t* out_args_end) {
    if (!header_words || !hdr || !out) return false;
    const uint32_t* w = (const uint32_t*)header_words;
    uint32_t pi = 0u;
    uint32_t si = 0u;
    uint32_t args_end = 0u;
    for (uint32_t i = 0; i < hdr->arg_count; ++i) {
        const uint32_t kind = w[LGGPU_RT_LGB_HEADER_WORDS + 4u * i + 0u];
        const uint32_t size = w[LGGPU_RT_LGB_HEADER_WORDS + 4u * i + 1u];
        const uint32_t off  = w[LGGPU_RT_LGB_HEADER_WORDS + 4u * i + 2u];
        if (size == 0u || size > 8u || (uint64_t)off + (uint64_t)size > (uint64_t)out_bytes) {
            return false;
        }
        if (kind == 1u) {
            if (!ptrs || pi >= n_ptrs || size != 8u) return false;
            __builtin_memcpy(out + off, &ptrs[pi++], 8u);
        } else {
            if (!scalars || si >= n_scalars || size != 4u) return false;
            __builtin_memcpy(out + off, &scalars[si++], 4u);
        }
        const uint32_t end = off + size;
        if (end > args_end) args_end = end;
    }
    if (out_args_end) *out_args_end = args_end;
    return true;
}

/* Patch ABI < 6 first-two-buffer global bases into code dwords 2/4 and 6/8. */
static inline bool lggpu_rt_image_patch_ab(
    uint32_t* code_words,
    size_t code_bytes,
    uint64_t a_va,
    uint64_t b_va) {
    if (!code_words || code_bytes < 9u * 4u) return false;
    code_words[2] = (uint32_t)(a_va & 0xffffffffu);
    code_words[4] = (uint32_t)(a_va >> 32);
    code_words[6] = (uint32_t)(b_va & 0xffffffffu);
    code_words[8] = (uint32_t)(b_va >> 32);
    return true;
}

/* Write ABI < 5 84-byte geometry block (WorkGroupOffsets=0,
 * GlobalWorkSize[0]=items, NumWorkgroups[0]=groups) at align8(args_end) and
 * apply up to 7 patch records into `code_words[0..insn_words-1]`. */
static inline bool lggpu_rt_image_apply_abi4_geometry(
    const void* header_words,
    const lggpu_rt_image_header* hdr,
    uint32_t args_end,
    uint8_t* out,
    size_t out_bytes,
    uint64_t items,
    uint32_t groups,
    uint32_t wg,
    uint32_t* code_words,
    uint32_t insn_words) {
    if (!header_words || !hdr || !out) return false;
    const uint32_t geometry = (args_end + 7u) & ~7u;
    if ((uint64_t)geometry + 84ull > (uint64_t)out_bytes) return false;
    uint64_t v64 = 0u;
    __builtin_memcpy(out + geometry + 24u, &v64, 8u);
    v64 = items;
    __builtin_memcpy(out + geometry + 48u, &v64, 8u);
    uint32_t v32 = groups;
    __builtin_memcpy(out + geometry + 72u, &v32, 4u);
    if (hdr->patch_count > 0u) {
        if (!code_words) return false;
        const uint32_t* w = (const uint32_t*)header_words;
        const uint32_t patch_base = LGGPU_RT_LGB_HEADER_WORDS + 4u * hdr->arg_count;
        for (uint32_t slot = 0; slot < hdr->patch_count && slot < 7u; ++slot) {
            const uint32_t blob_off = w[patch_base + 2u * slot];
            const uint32_t code_idx = w[patch_base + 2u * slot + 1u];
            uint32_t value = wg;
            if (blob_off != 0xffffffffu) {
                if ((uint64_t)blob_off + 4ull > (uint64_t)out_bytes) return false;
                __builtin_memcpy(&value, out + blob_off, 4u);
            }
            if (code_idx + 1u >= insn_words) return false;
            code_words[code_idx] = value;
        }
    }
    return true;
}

/* Compute tile/ticket geometry for rectangular output tiles (tile_r x tile_c)
 * with K%16==0, max_blocks <= 0xffff, and parallel wave count <= max_waves. */
static inline bool lggpu_rt_geom_for_rect(
    int64_t m,
    int64_t k,
    int64_t n,
    uint32_t tile_r,
    uint32_t tile_c,
    uint32_t max_waves,
    uint32_t max_blocks,
    lggpu_rt_geom* g,
    const char** why) {
    const char* reason = NULL;
    if (!g || tile_r == 0 || tile_c == 0) {
        reason = "invalid geometry argument";
    } else if (m <= 0 || n <= 0 || k <= 0) {
        reason = "empty shape";
    } else if ((m % (int64_t)tile_r) != 0 || (n % (int64_t)tile_c) != 0) {
        reason = (tile_r == tile_c && tile_r == 64u)
                     ? "m/n must be multiples of 64"
                     : "m/n must be multiples of the block shape";
    } else if ((k % 16) != 0) {
        reason = "k must be a multiple of 16";
    }
    if (reason != NULL) {
        if (why) *why = reason;
        return false;
    }

    const uint32_t rows_real = (uint32_t)(m / (int64_t)tile_r);
    const uint32_t cols = (uint32_t)(n / (int64_t)tile_c);
    uint32_t gshift = 16u;
    while ((1ull << gshift) < (unsigned long long)rows_real * 65536ull) {
        ++gshift;
    }
    const uint32_t gmagic = (uint32_t)(((1ull << gshift) + rows_real - 1ull) / rows_real);
    const uint64_t blocks = (uint64_t)rows_real * (uint64_t)cols;
    if (blocks == 0 || blocks > max_blocks) {
        if (why) *why = "block count out of range";
        return false;
    }
    if (blocks > 0xffffu) {
        if (why) *why = "block count does not fit the geometry record";
        return false;
    }
    uint32_t waves = (max_waves > 0) ? max_waves : 16u;
    while (waves > 1u && (blocks % waves) != 0) {
        waves /= 2u;
    }
    const uint64_t groups = blocks / waves;
    const uint64_t items = blocks * 32ull;
    if (items > UINT32_MAX || groups == 0) {
        if (why) *why = "global size out of range";
        return false;
    }
    g->blocks = (uint32_t)blocks;
    g->rows_real = rows_real;
    g->cols = cols;
    g->gmagic = gmagic;
    g->gshift = gshift;
    g->groups = (uint32_t)groups;
    g->items = (uint32_t)items;
    g->grid = 32u * waves;
    g->wg = 32u;
    g->waves = waves;
    return true;
}

static inline bool lggpu_rt_gemm32_geom(
    int64_t m,
    int64_t k,
    int64_t n,
    lggpu_rt_geom* g) {
    return lggpu_rt_geom_for_rect(m, k, n, 64u, 64u, 16u, 2048u, g, NULL);
}

typedef struct lggpu_rt_embedded_entry {
    const char* name;
    const unsigned char* data;
    size_t size;
} lggpu_rt_embedded_entry;

static inline const char* lggpu_rt_basename(const char* path) {
    if (!path) return "";
    const char* slash = strrchr(path, '/');
    return slash ? (slash + 1) : path;
}

static inline const lggpu_rt_embedded_entry* lggpu_rt_find_embedded_entry(
    const lggpu_rt_embedded_entry* table,
    size_t count,
    const char* name_or_path) {
    if (!table || count == 0 || !name_or_path || !*name_or_path) return NULL;
    const char* key = lggpu_rt_basename(name_or_path);
    size_t lo = 0;
    size_t hi = count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const int cmp = strcmp(table[mid].name, key);
        if (cmp == 0) return &table[mid];
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

typedef const unsigned char* (*lggpu_rt_embedded_lookup_fn)(
    const char* name,
    size_t* out_size);

typedef void* (*lggpu_rt_bytes_alloc_fn)(void* ctx, size_t bytes);

typedef enum lggpu_rt_image_source {
    LGGPU_RT_IMAGE_SRC_NONE = 0,
    LGGPU_RT_IMAGE_SRC_EMBEDDED = 1,
    LGGPU_RT_IMAGE_SRC_FILE = 2,
} lggpu_rt_image_source;

/* Resolve an image payload across an embedded table (or lookup callback) and
 * disk paths.  When `prefer_file` is false, embedded wins over disk; when true,
 * disk wins (trying `<dir_override>/<name>` if `dir_override` is set and
 * `name_or_path` has no '/') with embedded as fallback. */
LGGPU_RT_IMAGE_API lggpu_rt_image_source lggpu_rt_resolve_image(
    const char* name_or_path,
    const char* dir_override,
    const lggpu_rt_embedded_entry* table,
    size_t table_count,
    lggpu_rt_embedded_lookup_fn lookup_fn,
    bool prefer_file,
    size_t max_bytes,
    lggpu_rt_bytes_alloc_fn alloc_fn,
    void* alloc_ctx,
    size_t* out_bytes);

LGGPU_RT_IMAGE_API lggpu_rt_image_source lggpu_rt_check_image_source(
    const char* name_or_path,
    const char* dir_override,
    const lggpu_rt_embedded_entry* table,
    size_t table_count,
    lggpu_rt_embedded_lookup_fn lookup_fn,
    bool prefer_file);

/* Copy `raw_bytes[0..raw_size)` into `dst_cpu`, and for ABI < 6 non-zero slots
 * patch hardcoded slot-0 kernarg VAs in place for `slot_karg_va`. */
LGGPU_RT_IMAGE_API void lggpu_rt_image_prepare_slot_copy(
    const void* raw_bytes,
    size_t raw_size,
    const lggpu_rt_image_header* hdr,
    unsigned slot,
    uint64_t slot_karg_va,
    void* dst_cpu);

#ifdef __cplusplus
}
#endif

#endif /* LGGPU_RT_IMAGE_H */
