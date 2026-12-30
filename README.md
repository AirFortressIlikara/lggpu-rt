# lggpu-rt

Clean-room runtime for the LG200 (2K3000) compute stack. It provides:

- the shared KCD launch layer (`src/kcd/`) used by torch and ORT,
- GTT/VRAM allocation (`src/va_pool.cpp`),
- the kernel-image registry (`src/kernel_registry.cpp`),
- the runtime lifecycle/transport API (`include/lggpu_rt.h`),
- the `.lgb` kernel-image parser, ABI check, slot patch and geometry helpers (`include/lggpu_rt_image.h`),
- the shared GTT free-list / VA arena and 256 MiB VRAM sub-allocator (`include/lggpu_rt_pool.h`),
- the single-device stream/event primitives (`include/lggpu_rt_sync.h`),
- per-client memory accounting (`include/lggpu_rt_mem.h` C API and
  `include/lggpu_rt_mem.hpp` C++ inline form),
- host fallback allocation (`include/lggpu_rt_host.h`),
- cache invalidation broadcast protocol (`include/lggpu_rt_cache.h`),
- output-BO allocator (`include/lggpu_rt_outbo.h`),
- host LSX quantize, pack and dequantize primitives (`include/lggpu_rt_pack.h`),
- LSX BLAS and math/NN operators (`include/lggpu_blas.h`, `src/op_*.cpp`):
  GEMV (`i8`, `i4`, `q4k`, `q6k`), GEMM (`w8a8`, `w4a8`, `f32`, `f32_ex`, `f32_batch`),
  FP32 BLAS-L1 / NN primitives (`add`, `mul`, `axpy`, `dot`, `scale`, `bias_add`,
  `relu`, `sigmoid`, `tanh`, `silu`, `gelu`, `swiglu`, `softmax`, `rmsnorm`,
  `layernorm`, `rope`, `rope_interleaved`, `maxpool2d`, `avgpool2d`, `batchnorm2d`,
  `conv2d`, `conv2d_gpu`), attention (`sdpa`, `sdpa_f16kv`, `gqa_decode`,
  `gqa_decode_f16kv`, `kv_append`, `qk_norm`, `embedding`, `geglu`), training
  (`cross_entropy`, `mse_loss`, `bce_with_logits`, `dropout`, activations/norm backward,
  `adamw_step`, `sgd_step`, conv2d backward), and CV (`pad2d`, `im2col`, `col2im`,
  `resize_nearest`, `resize_bilinear`, `depthwise_conv2d`, `groupnorm`,
  `transpose_nchw_nhwc`, `transpose_nhwc_nchw`, `global_avgpool2d`),
- out-of-process OpenCL -> `.lgb` JIT with content-addressed disk cache
  (`src/rt_jit.cpp`, auto-detects `$HOME/lggpu-llvm-runtime/bin/compile-opencl` or
  `LGGPU_JIT_COMPILER`) and 1D launch helpers (`lggpu_rt_launch_{ptrs,typed}_1d`).

The project is MIT licensed (see `LICENSE`).

## Layout

| Path | Contents |
| --- | --- |
| `include/` | Public runtime and BLAS headers |
| `src/kcd/` | KCD launch/queue layer shared with torch/ORT |
| `src/` | Runtime core, VA pool, kernel registry, transports, BLAS ops |
| `kernels/` | Embedded `.lgb` kernels and sources |
| `tests/` | Device and device-less tests |
| `scripts/` | Kernel embedding/quantization scripts |
| `cmake/` | LoongArch64 toolchain file |

## Requirements

- CMake >= 3.18, C11 and C++17.
- A LoongArch64 toolchain. The supplied toolchain file uses
  `/usr/bin/loongarch64-aosc-linux-gnu-{gcc,g++}` and sysroot
  `/var/ab/cross-root/loongarch64`; override `LOONGARCH64_SYSROOT` if needed.
- A directory of precompiled `.lgb` kernel images. Set `LGGPU_KERNEL_DIR` at configure
  time; the default is `../pytorch-lg200/build-loongarch64/lggpu-kernels`. The `kernels/`
  directory also contains checked-in `.lgb` files used as extra sources.
- The device test additionally needs `/dev/dri/renderD128` (or `LGGPU_DRM_NODE`) and
  `/dev/kcd`.

## Build

```sh
cmake -S . -B build-loongarch64 \
  -DCMAKE_TOOLCHAIN_FILE=cmake/LoongArch64Toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DLGGPU_KERNEL_DIR=/path/to/lggpu-kernels
cmake --build build-loongarch64 -j4
```

The build enables `-Wall -Wextra`. CMake options:

- `LGGPU_RT_BUILD_SHARED` (default ON): also build shared libraries.
- `LGGPU_RT_BUILD_TESTS` (default ON): build test binaries.
- `LGGPU_RT_EMBED_ALL_KERNELS` (default OFF): embed all `.lgb` files from the kernel
  directory instead of the allowlisted set.
- `LGGPU_PACK_ENABLE_LSX` (default ON): set OFF for a non-LSX LoongArch64 host.
- `LGGPU_PACK_OPENMP` (default ON): set OFF to build `liblggpu_pack` without
  OpenMP (useful for ThreadSanitizer runs, where uninstrumented libgomp barriers
  otherwise report false races on the parallel pack loops).

## Install

```sh
cmake --install build-loongarch64 --prefix /usr/local
```

Installs `liblggpu_rt.a`, `liblggpu_rt.so` (when shared is enabled), `liblggpu_blas.a`,
`liblggpu_blas.so` and the public headers `lggpu_rt.h`, `lggpu_rt_image.h`,
`lggpu_rt_pool.h`, `lggpu_rt_sync.h`, `lggpu_rt_mem.h`, `lggpu_rt_mem.hpp`,
`lggpu_rt_host.h`, `lggpu_rt_cache.h`, `lggpu_rt_cache.hpp`, `lggpu_rt_outbo.h`,
`lggpu_rt_pack.h`, `lggpu_rt_gemm.hpp`, `lggpu_rt_gemv.hpp` and `lggpu_blas.h`. The KCD
layer is part of `liblggpu_rt.so`; its internal headers (`src/kcd/`) are not installed.

## Tests

Device-less tests (no GPU/KCD required):

```sh
./build-loongarch64/lggpu_pool_test
./build-loongarch64/lggpu_kernel_test
./build-loongarch64/lggpu_image_test
./build-loongarch64/lggpu_kcd_env_test
./build-loongarch64/lggpu_sync_test
./build-loongarch64/lggpu_mem_stats_test
./build-loongarch64/lggpu_host_test
./build-loongarch64/lggpu_cache_test
./build-loongarch64/lggpu_outbo_pool_test
./build-loongarch64/lggpu_blas_internal_test
./build-loongarch64/lggpu_pack_test
./build-loongarch64/lggpu_math_jit_test
./build-loongarch64/lggpu_attn_test
./build-loongarch64/lggpu_train_cv_test
```

Or run the labelled suite with `ctest --test-dir build-host -L host` (14 tests) and
`ctest --test-dir build-loongarch64 -L board` (4 device tests, on a healthy board).

They can also be built with a host compiler for local runs:

```sh
mkdir -p build-host
g++ -std=gnu++17 -O2 -Wall -Wextra -Iinclude -Isrc \
  src/va_pool.cpp tests/va_pool_test.cpp -pthread -o build-host/lggpu_pool_test
g++ -std=gnu++17 -O2 -Wall -Wextra -Iinclude -Isrc \
  src/kernel_registry.cpp tests/kernel_registry_test.cpp -pthread -o build-host/lggpu_kernel_test
gcc -std=gnu11 -O2 -Wall -Wextra -Iinclude -Isrc -Isrc/kcd \
  src/kcd/lggpu_kcd.c src/kcd/lggpu_kcd_launch.c tests/kcd_env_test.c \
  -pthread -lm -o build-host/lggpu_kcd_env_test
g++ -std=gnu++17 -O2 -Wall -Wextra -Iinclude \
  src/rt_sync.cpp tests/sync_test.cpp -pthread -o build-host/sync_test
g++ -std=gnu++17 -O2 -Wall -Wextra -Iinclude \
  src/rt_mem.cpp tests/mem_stats_test.cpp -pthread -o build-host/mem_stats_test
g++ -std=gnu++17 -O2 -Wall -Wextra -Iinclude \
  src/rt_host.cpp tests/host_test.cpp -pthread -o build-host/host_test
g++ -std=gnu++17 -O2 -Wall -Wextra -Iinclude \
  src/rt_cache.cpp tests/cache_test.cpp -pthread -o build-host/cache_test
g++ -std=gnu++17 -O2 -Wall -Wextra -Iinclude \
  src/rt_outbo.cpp tests/outbo_pool_test.cpp -pthread -o build-host/outbo_pool_test
```

Run them from `build-host/`; that directory is ignored by `.gitignore`.

`lggpu_pool_test` injects allocation failures and intentionally prints
`lggpu-rt: GTT alloc failed ...`; the final result is `va_pool_test: PASS`.
`lggpu_kcd_env_test` forks per environment case and checks the KCD env cache presence
semantics (`unset`, `=1`, `=0`) and 8-thread first-use sampling.

The device test:

```sh
./build-loongarch64/lggpu_rt_test
./build-loongarch64/lggpu_sync_board_test
./build-loongarch64/lggpu_outbo_board_test
./build-loongarch64/lggpu_jit_board_test
```

requires the KCD device and should be run only when the board is healthy and inside the
approved operational window. It covers concurrent runtime initialization, the env cache,
nested launch-lock acquire/release, and the operator suite.

## Thread safety

`include/lggpu_rt.h` documents the contract. In short:

- `lggpu_rt_init()` is idempotent and concurrency-safe; `is_live`/`get_info` wait for it.
- Environment variables used by runtime initialization and the KCD launch tunables are
  sampled once; set them before first use.
- Allocations, freeing, free-hook registration, the kernel-image registry and the per-call
  launch primitives are internally synchronized.
- `lggpu_rt_acquire()`/`release()` are recursive per thread. Individual launch primitives
  self-lock, but multi-call protocols (`set_slot`/`submit`/`wait`, or reusing a BO between
  launches) must hold the acquire/release lock across the whole sequence.
- High-level `lggpu_blas.h` functions take the launch lock after their per-operator mutex;
  do not call them while holding `lggpu_rt_acquire()`.
- `lggpu_rt_set_kernel_dir()` clears the image lookup cache; already-returned image pointers
  remain valid for the process lifetime. `zero_init` covers the whole returned BO, not just
  the requested length.
- `lggpu_rt_stream_sync()`/`lggpu_rt_stream_query()` and event operations call the installed
  sync callback; the runtime installs one that calls `lggpu_rt_sync()` in
  `lggpu_rt_init()`. A consumer that keeps private deferred work can replace it. Event
  handles themselves are not synchronized for concurrent use.
- Each `lggpu_rt_mem_stats` handle has its own lock. `on_alloc`/`on_free`, resets and
  snapshots are safe to call concurrently on the same handle; the caller must keep the
  handle alive for the duration of its use.
- C++ consumers with a per-allocation hot path use the inline `lggpu_rt::MemStats` in
  `lggpu_rt_mem.hpp`; it is the same state machine as the C API and avoids a cross-TU call
  per allocation. The C API remains the ABI for C consumers.
- The output-BO pool is internally synchronized around its CPU->VA map and VA bump.
  The consumer-supplied `lggpu_rt_outbo_ops` alloc/free callbacks are called without the
  pool lock; the caller owns the VA window and must keep it disjoint from other mappings.
- `lggpu_rt_host_alloc` provides the aligned host-memory fallback for consumer allocators;
  its `usable_size` is the symmetric accounting value for memory stats.  It is not device
  memory and must not be passed to the KCD launcher.

## Environment

Runtime initialization reads `LGGPU_TRANSPORT` (default `kcd`; `userq` is reserved) and
`LGGPU_DRM_NODE` (default `/dev/dri/renderD128`). Kernel names resolve in this order: an
explicit path; the directory set by `lggpu_rt_set_kernel_dir()` (which overrides
`LGGPU_KERNEL_DIR`); `LGGPU_KERNEL_DIR`; the embedded kernels; finally the name as a relative
path. `LGGPU_VRAM` (default 1), `LGGPU_VRAM_CHUNK_MB` (16..256, default 256) and
`LGGPU_FREE_MB` control the allocators. The KCD launch layer has a larger set of
`LGGPU_KCD_*`/`ORT_LGGPU_KCD_*` tunables; they are sampled once by the table in
`src/kcd/lggpu_kcd_launch.c`. `LGGPU_KCD_ASYNC` is enabled by presence (conventionally
`=1`; the value is not parsed), and `lggpu_kcd_async_mode()` reports the cached value.

## Shared KCD & Runtime Modules

`lggpu-rt` is the single source for the LG200 KCD launch and runtime support layers used by
both `pytorch-lg200` and `onnxruntime` (`work/ort131`):

- `src/kcd/` + `src/rt_*.cpp` (`rt_core`, `rt_sync`, `rt_mem`, `rt_outbo`, `rt_outbo_default`,
  `rt_host`, `rt_cache`, `rt_image`, `rt_pool`, `rt_jit`) and `va_pool.cpp`,
  `kernel_registry.cpp`, `transport_kcd.c`, `transport_userq.c` build into the shared
  library `liblggpu_rt.so`.
- Both `pytorch-lg200` (`c10` / `torch_cpu`) and `work/ort131` (`onnxruntime_providers_lggpu`)
  include headers directly from `lggpu-rt/include/` and `lggpu-rt/src/kcd/` (zero mirrored
  header copies in consumer trees) and link `liblggpu_rt.so` dynamically with `$ORIGIN`
  `DT_RPATH`.
- In the `loonggpu-slop` workspace, `work/tools/lggpu_rt_single_source_guard.sh` enforces zero
  mirrored headers/sources and zero stale guard-script references across Torch and ORT.
- `src/rt_outbo.cpp` depends only on `lggpu_rt_outbo.h`, not on runtime internals, so a
  consumer with its own KCD device can still supply custom alloc/free callbacks;
  `src/rt_outbo_default.cpp` binds it to the runtime GTT transport.
- The host pack/quantize/dequantize archive `liblggpu_pack.a` (`src/pack_lsx.cpp`, linked into
  `torch_cpu` as a static library, compiled with `-mcmodel=extreme` on LoongArch64) and the
  `lggpu_blas` GEMV/GEMM helpers guard `<lsxintrin.h>` under `#if defined(__loongarch_sx)` with
  scalar fallbacks so `lggpu_pack` and `lggpu_blas` build and pass `lggpu_pack_test` on both
  LSX and non-LSX (`-mno-lsx` / 9A1000 / `x86_64`) hosts.

## License

MIT. See `LICENSE`.
