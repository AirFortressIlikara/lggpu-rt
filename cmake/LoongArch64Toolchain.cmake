# Standalone LoongArch64 (2K3000 / LG200) cross-compilation toolchain file
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR loongarch64)

if(DEFINED ENV{LOONGARCH64_SYSROOT} AND NOT "$ENV{LOONGARCH64_SYSROOT}" STREQUAL "")
    set(CMAKE_SYSROOT "$ENV{LOONGARCH64_SYSROOT}")
else()
    set(CMAKE_SYSROOT "/var/ab/cross-root/loongarch64")
endif()

set(CMAKE_C_COMPILER /usr/bin/loongarch64-aosc-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER /usr/bin/loongarch64-aosc-linux-gnu-g++)
set(CMAKE_AR /usr/bin/loongarch64-aosc-linux-gnu-ar CACHE FILEPATH "ar")
set(CMAKE_RANLIB /usr/bin/loongarch64-aosc-linux-gnu-ranlib CACHE FILEPATH "ranlib")

# 2K3000 has 128-bit LSX, NO 256-bit LASX.
set(CMAKE_C_FLAGS_INIT "-mlsx -mno-lasx")
set(CMAKE_CXX_FLAGS_INIT "-mlsx -mno-lasx")

set(CMAKE_FIND_ROOT_PATH ${CMAKE_SYSROOT})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
