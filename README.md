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
- LSX BLAS operators (`include/lggpu_blas.h`, `src/op_*.cpp`).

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

## Install

```sh
cmake --install build-loongarch64 --prefix /usr/local
```

Installs `liblggpu_rt.a`, `liblggpu_rt.so` (when shared is enabled), `liblggpu_blas.a`,
`liblggpu_blas.so` and the public headers `lggpu_rt.h`, `lggpu_rt_image.h`,
`lggpu_rt_pool.h`, `lggpu_rt_sync.h`, `lggpu_rt_mem.h`, `lggpu_rt_mem.hpp`,
`lggpu_rt_host.h`, `lggpu_rt_cache.h`, `lggpu_rt_outbo.h`, `lggpu_rt_pack.h`,
and `lggpu_blas.h`. The KCD layer is compiled from source by its consumers;
its headers are not installed by this rule.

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
```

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

## Shared KCD layer

`src/kcd/` is the single source for the KCD launch layer used by torch and ORT. Those
consumers compile the two implementation files directly and keep only the two public headers
(`lggpu_kcd.h`, `lggpu_kcd_launch.h`) in their trees. In the loonggpu-slop workspace,
`work/tools/lggpu_kcd_header_guard.sh` checks those copies against this tree and is wired
into the torch `c10` build; it is an integration tool and not part of this directory.

The stream/event module (`src/rt_sync.cpp`) is shared source as well. The torch `c10` build
compiles it and keeps a guarded copy of `include/lggpu_rt_sync.h` in `c10/lggpu`; the
consistency check is `work/tools/lggpu_rt_sync_header_guard.sh`.

The per-client memory accounting module (`src/rt_mem.cpp`) follows the same pattern: the
torch `c10` build compiles it and keeps guarded copies of `include/lggpu_rt_mem.h` and
`include/lggpu_rt_mem.hpp`; the
consistency check is `work/tools/lggpu_rt_mem_header_guard.sh`.

The output-BO pool module (`src/rt_outbo.cpp`) depends only on `lggpu_rt_outbo.h`, not on
runtime internals, so a consumer with its own KCD device can compile it directly and pass
custom alloc/free callbacks. `src/rt_outbo_default.cpp` is only for consumers that want the
runtime GTT transport.

The host fallback module (`src/rt_host.cpp`) is compiled by torch's c10 build as well; the
torch tree keeps a guarded copy of `lggpu_rt_host.h`.

The cache invalidation module (`src/rt_cache.cpp`) is compiled by torch's c10 build as well;
the torch tree keeps a guarded copy of `lggpu_rt_cache.h`.

The `.lgb` image parser and geometry module (`src/rt_image.cpp`) is compiled directly
by both torch (`c10`) and ORT (`onnxruntime_providers_lggpu`); torch keeps a guarded copy
of `lggpu_rt_image.h` checked by `work/tools/lggpu_rt_image_header_guard.sh`.

The shared GTT/VRAM pool module (`src/rt_pool.cpp`) is compiled by torch (`c10`); torch
keeps a guarded copy of `lggpu_rt_pool.h` checked by `work/tools/lggpu_rt_pool_header_guard.sh`.

The host LSX pack/quantize/dequantize module (`src/pack_lsx.cpp`) is compiled directly
by torch (`torch_cpu`, `-O3 -mlsx -fno-math-errno`); torch keeps a guarded copy of
`lggpu_rt_pack.h` checked by `work/tools/lggpu_rt_pack_header_guard.sh`.

## License

MIT. See `LICENSE`.
