cmake_minimum_required(VERSION 3.18)
project(lggpu_rt LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_compile_options(-Wall -Wextra)

option(LGGPU_RT_BUILD_SHARED "Build shared lggpu libraries alongside static" ON)
option(LGGPU_RT_BUILD_TESTS "Build lggpu-rt smoke test binary" ON)
option(LGGPU_RT_EMBED_ALL_KERNELS "Embed all .lgb kernels instead of allowlisted set" OFF)
option(LGGPU_PACK_ENABLE_LSX "Enable LoongArch LSX SIMD in liblggpu_pack (OFF for non-LSX hosts)" ON)
option(LGGPU_PACK_OPENMP "Enable OpenMP parallel loops in liblggpu_pack (OFF for ThreadSanitizer runs)" ON)

set(LGGPU_KERNEL_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../pytorch-lg200/build-loongarch64/lggpu-kernels"
    CACHE PATH "Directory containing precompiled .lgb LG200 kernel images")

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(OpenMP QUIET)
find_package(Threads REQUIRED)

set(GENERATED_KERNEL_C "${CMAKE_CURRENT_BINARY_DIR}/generated/lggpu_embedded_kernels.c")
file(GLOB LGGPU_LGB_FILES "${LGGPU_KERNEL_DIR}/*.lgb")
file(GLOB LGGPU_EXTRA_LGB_FILES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.lgb")
if(NOT LGGPU_LGB_FILES AND NOT LGGPU_EXTRA_LGB_FILES)
    message(FATAL_ERROR "No .lgb files found in LGGPU_KERNEL_DIR=${LGGPU_KERNEL_DIR}")
endif()

set(EMBED_EXTRA_ARGS "")
if(LGGPU_RT_EMBED_ALL_KERNELS)
    set(EMBED_EXTRA_ARGS "--all")
endif()

add_custom_command(
    OUTPUT "${GENERATED_KERNEL_C}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_kernels.py"
            --kernel-dir "${LGGPU_KERNEL_DIR}"
            --extra-dir "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
            --out "${GENERATED_KERNEL_C}"
            ${EMBED_EXTRA_ARGS}
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_kernels.py" ${LGGPU_LGB_FILES} ${LGGPU_EXTRA_LGB_FILES}
    COMMENT "Embedding LG200 .lgb kernel images from ${LGGPU_KERNEL_DIR} + kernels/"
    VERBATIM
)

set(LGGPU_RT_SOURCES
    src/kcd/lggpu_kcd.c
    src/kcd/lggpu_kcd_launch.c
    src/transport_kcd.c
    src/transport_userq.c
    src/va_pool.cpp
    src/kernel_registry.cpp
    src/rt_core.cpp
    src/rt_sync.cpp
    src/rt_mem.cpp
    src/rt_host.cpp
    src/rt_cache.cpp
    src/rt_image.cpp
    src/rt_pool.cpp
    src/rt_outbo.cpp
    src/rt_outbo_default.cpp
    src/rt_jit.cpp
    "${GENERATED_KERNEL_C}"
)

set(LGGPU_BLAS_SOURCES
    src/op_gemv_i8.cpp
    src/op_gemv_i4.cpp
    src/op_gemv_q4k.cpp
    src/op_gemv_q6k.cpp
    src/op_gemv_s6k.cpp
    src/op_gemv_s8k.cpp
    src/op_gemm_i8.cpp
    src/op_gemm_f32.cpp
    src/op_math_f32.cpp
    src/op_attn_f32.cpp
    src/op_train_cv_f32.cpp
)

add_library(lggpu_pack STATIC
    src/pack_lsx.cpp
    src/pack_nbits.cpp
    src/pack_fgemm32.cpp
)
target_include_directories(lggpu_pack
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "loongarch")
    if(LGGPU_PACK_ENABLE_LSX)
        target_compile_options(lggpu_pack PRIVATE -O3 -mlsx -fno-math-errno -mcmodel=extreme)
    else()
        target_compile_options(lggpu_pack PRIVATE -O3 -mno-lsx -fno-math-errno -mcmodel=extreme)
    endif()
else()
    target_compile_options(lggpu_pack PRIVATE -O3 -fno-math-errno)
endif()
if(OpenMP_CXX_FOUND AND LGGPU_PACK_OPENMP)
    target_link_libraries(lggpu_pack PUBLIC OpenMP::OpenMP_CXX)
endif()

add_library(lggpu_rt STATIC ${LGGPU_RT_SOURCES})
target_include_directories(lggpu_rt
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/kcd
)
target_link_libraries(lggpu_rt PUBLIC Threads::Threads m ${CMAKE_DL_LIBS})

add_library(lggpu_blas STATIC ${LGGPU_BLAS_SOURCES})
target_include_directories(lggpu_blas
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(lggpu_blas PUBLIC lggpu_rt PRIVATE lggpu_pack)
target_compile_options(lggpu_blas PRIVATE -O3 -fno-math-errno)
if(OpenMP_CXX_FOUND)
    target_link_libraries(lggpu_blas PRIVATE OpenMP::OpenMP_CXX)
endif()

if(LGGPU_RT_BUILD_SHARED)
    add_library(lggpu_rt_shared SHARED ${LGGPU_RT_SOURCES})
    set_target_properties(lggpu_rt_shared PROPERTIES OUTPUT_NAME lggpu_rt)
    target_include_directories(lggpu_rt_shared
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/kcd
    )
    target_link_libraries(lggpu_rt_shared PUBLIC Threads::Threads m ${CMAKE_DL_LIBS})

    add_library(lggpu_blas_shared SHARED ${LGGPU_BLAS_SOURCES})
    set_target_properties(lggpu_blas_shared PROPERTIES OUTPUT_NAME lggpu_blas)
    target_include_directories(lggpu_blas_shared
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(lggpu_blas_shared PUBLIC lggpu_rt_shared PRIVATE lggpu_pack)
    target_compile_options(lggpu_blas_shared PRIVATE -O3 -fno-math-errno)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(lggpu_blas_shared PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

if(LGGPU_RT_BUILD_TESTS)
    enable_testing()

    add_executable(lggpu_rt_test tests/lggpu_rt_test.c)
    target_link_libraries(lggpu_rt_test PRIVATE lggpu_blas lggpu_rt m)

    add_executable(lggpu_pool_test tests/va_pool_test.cpp src/va_pool.cpp src/rt_pool.cpp src/rt_host.cpp)
    target_include_directories(lggpu_pool_test PRIVATE include src)
    target_link_libraries(lggpu_pool_test PRIVATE Threads::Threads m ${CMAKE_DL_LIBS})

    add_executable(lggpu_kernel_test
        tests/kernel_registry_test.cpp
        src/kernel_registry.cpp
        src/rt_jit.cpp
        src/rt_host.cpp
        src/rt_image.cpp)
    target_include_directories(lggpu_kernel_test PRIVATE include src)
    target_link_libraries(lggpu_kernel_test PRIVATE Threads::Threads m ${CMAKE_DL_LIBS})

    add_executable(lggpu_image_test tests/image_test.cpp src/rt_image.cpp src/rt_host.cpp)
    target_include_directories(lggpu_image_test PRIVATE include)
    target_link_libraries(lggpu_image_test PRIVATE Threads::Threads m ${CMAKE_DL_LIBS})

    add_executable(lggpu_kcd_env_test
        tests/kcd_env_test.c
        src/kcd/lggpu_kcd.c
        src/kcd/lggpu_kcd_launch.c)
    target_include_directories(lggpu_kcd_env_test PRIVATE include src src/kcd)
    target_link_libraries(lggpu_kcd_env_test PRIVATE Threads::Threads m)

    add_executable(lggpu_sync_test tests/sync_test.cpp src/rt_sync.cpp)
    target_include_directories(lggpu_sync_test PRIVATE include)
    target_link_libraries(lggpu_sync_test PRIVATE Threads::Threads m)

    add_executable(lggpu_mem_stats_test tests/mem_stats_test.cpp src/rt_mem.cpp)
    target_include_directories(lggpu_mem_stats_test PRIVATE include)
    target_link_libraries(lggpu_mem_stats_test PRIVATE Threads::Threads m)

    add_executable(lggpu_host_test tests/host_test.cpp src/rt_host.cpp)
    target_include_directories(lggpu_host_test PRIVATE include)
    target_link_libraries(lggpu_host_test PRIVATE Threads::Threads m ${CMAKE_DL_LIBS})

    add_executable(lggpu_cache_test tests/cache_test.cpp src/rt_cache.cpp)
    target_include_directories(lggpu_cache_test PRIVATE include)
    target_link_libraries(lggpu_cache_test PRIVATE Threads::Threads m)

    add_executable(lggpu_outbo_pool_test tests/outbo_pool_test.cpp src/rt_outbo.cpp)
    target_include_directories(lggpu_outbo_pool_test PRIVATE include)
    target_link_libraries(lggpu_outbo_pool_test PRIVATE Threads::Threads m)

    add_executable(lggpu_blas_internal_test tests/blas_internal_test.cpp src/rt_host.cpp)
    target_include_directories(lggpu_blas_internal_test PRIVATE include src)
    target_link_libraries(lggpu_blas_internal_test PRIVATE lggpu_pack Threads::Threads m ${CMAKE_DL_LIBS})

    add_executable(lggpu_pack_test tests/pack_test.cpp)
    target_include_directories(lggpu_pack_test PRIVATE include)
    target_compile_options(lggpu_pack_test PRIVATE -O3 -fno-math-errno)
    target_link_libraries(lggpu_pack_test PRIVATE lggpu_pack Threads::Threads m)

    add_executable(lggpu_math_jit_test
        tests/math_jit_test.cpp
        src/op_math_f32.cpp
        src/rt_jit.cpp
        src/rt_host.cpp)
    target_include_directories(lggpu_math_jit_test PRIVATE include src)
    target_link_libraries(lggpu_math_jit_test PRIVATE Threads::Threads m ${CMAKE_DL_LIBS})
    if(OpenMP_CXX_FOUND)
        target_link_libraries(lggpu_math_jit_test PRIVATE OpenMP::OpenMP_CXX)
    endif()

    add_executable(lggpu_attn_test
        tests/attn_test.cpp
        src/op_attn_f32.cpp)
    target_include_directories(lggpu_attn_test PRIVATE include src)
    target_compile_definitions(lggpu_attn_test PRIVATE LGGPU_ATTN_STANDALONE=1)
    target_compile_options(lggpu_attn_test PRIVATE -O3 -fno-math-errno)
    target_link_libraries(lggpu_attn_test PRIVATE Threads::Threads m)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(lggpu_attn_test PRIVATE OpenMP::OpenMP_CXX)
    endif()

    add_executable(lggpu_train_cv_test
        tests/train_cv_test.cpp
        src/op_train_cv_f32.cpp
        src/op_math_f32.cpp)
    target_include_directories(lggpu_train_cv_test PRIVATE include src)
    target_compile_options(lggpu_train_cv_test PRIVATE -O3 -fno-math-errno)
    target_link_libraries(lggpu_train_cv_test PRIVATE Threads::Threads m)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(lggpu_train_cv_test PRIVATE OpenMP::OpenMP_CXX)
    endif()

    add_executable(lggpu_sync_board_test tests/sync_board_test.cpp)
    target_include_directories(lggpu_sync_board_test PRIVATE include)
    # rt_core's free hook calls lggpu_blas_invalidate_range and blas calls back
    # into the runtime, so resolve the pair as a group.
    target_link_libraries(lggpu_sync_board_test PRIVATE
        -Wl,--start-group lggpu_blas lggpu_rt -Wl,--end-group
        Threads::Threads m)

    add_executable(lggpu_outbo_board_test tests/outbo_board_test.cpp)
    target_include_directories(lggpu_outbo_board_test PRIVATE include)
    target_link_libraries(lggpu_outbo_board_test PRIVATE
        -Wl,--start-group lggpu_blas lggpu_rt -Wl,--end-group
        Threads::Threads m)

    add_executable(lggpu_jit_board_test tests/jit_board_probe.cpp)
    target_include_directories(lggpu_jit_board_test PRIVATE include)
    target_link_libraries(lggpu_jit_board_test PRIVATE
        -Wl,--start-group lggpu_blas lggpu_rt -Wl,--end-group
        Threads::Threads m)

    foreach(_host_test
        lggpu_pool_test
        lggpu_kernel_test
        lggpu_image_test
        lggpu_kcd_env_test
        lggpu_sync_test
        lggpu_mem_stats_test
        lggpu_host_test
        lggpu_cache_test
        lggpu_outbo_pool_test
        lggpu_blas_internal_test
        lggpu_pack_test
        lggpu_math_jit_test
        lggpu_attn_test
        lggpu_train_cv_test)
        add_test(NAME ${_host_test} COMMAND ${_host_test})
        set_tests_properties(${_host_test} PROPERTIES LABELS "host")
    endforeach()

    foreach(_board_test
        lggpu_rt_test
        lggpu_sync_board_test
        lggpu_outbo_board_test
        lggpu_jit_board_test)
        add_test(NAME ${_board_test} COMMAND ${_board_test})
        set_tests_properties(${_board_test} PROPERTIES LABELS "board")
    endforeach()
endif()

include(GNUInstallDirs)
install(TARGETS lggpu_rt lggpu_blas lggpu_pack
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(LGGPU_RT_BUILD_SHARED)
    install(TARGETS lggpu_rt_shared lggpu_blas_shared
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(FILES include/lggpu_rt.h include/lggpu_blas.h include/lggpu_rt_sync.h
    include/lggpu_rt_sync.hpp include/lggpu_rt_mem.h include/lggpu_rt_mem.hpp include/lggpu_rt_host.h
    include/lggpu_rt_cache.h include/lggpu_rt_cache.hpp include/lggpu_rt_image.h include/lggpu_rt_pool.h
    include/lggpu_rt_outbo.h include/lggpu_rt_pack.h include/lggpu_rt_gemm.hpp include/lggpu_rt_gemv.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
