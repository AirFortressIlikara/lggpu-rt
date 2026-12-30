#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import os
import pathlib
import re
import struct
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
RT = ROOT / "lggpu-rt"
KERNELS = RT / "kernels"
COMP = ROOT / "lg200-llvm" / "tools" / "compile_opencl.py"
BC = ROOT / "lg200-llvm" / "build-libclc-native" / "spir64--.bc"
MC = ROOT / "lg200-llvm" / "build" / "bin" / "llvm-mc"

SPECS = [
    ("gemv_q4k_8816", "gemv_q4k_8816", "gemv_q4k_8816", "-DENABLE_SPLIT_K=0", 4),
    ("gemv_q4k_8816_sk", "gemv_q4k_8816", "gemv_q4k_8816", "-DENABLE_SPLIT_K=1", 4),
    ("gemv_q6k_8816", "gemv_q6k_8816", "gemv_q6k_8816", "-DENABLE_SPLIT_K=0", 4),
    ("gemv_q6k_8816_sk", "gemv_q6k_8816", "gemv_q6k_8816", "-DENABLE_SPLIT_K=1", 4),
    ("gemv_s6k_8816", "gemv_s6k_8816", "gemv_s6k_8816", "-DENABLE_SPLIT_K=0", 4),
    ("gemv_s6k_8816_sk", "gemv_s6k_8816", "gemv_s6k_8816", "-DENABLE_SPLIT_K=1", 4),
    ("gemv_s8k_8816", "gemv_s8k_8816", "gemv_s8k_8816", "-DENABLE_SPLIT_K=0", 4),
    ("gemv_s8k_8816_sk", "gemv_s8k_8816", "gemv_s8k_8816", "-DENABLE_SPLIT_K=1", 4),
]

for out_name, src_name, kern_name, opts, exp_stores in SPECS:
    cl = KERNELS / f"{src_name}.cl"
    ll = KERNELS / f"{out_name}.ll"
    lgb = KERNELS / f"{out_name}.lgb"
    err = KERNELS / f"{out_name}.err"
    cmd = [
        "clang-22", "-target", "spir64", "-x", "cl",
        "-Xclang", "-mlink-builtin-bitcode", "-Xclang", str(BC),
        "-cl-std=CL2.0", "-D__OPENCL_C_VERSION__=200",
        "-O3", "-fno-slp-vectorize", "-fno-vectorize",
    ]
    if opts:
        cmd.extend(opts.split())
    cmd.extend(["-S", "-emit-llvm", str(cl), "-o", str(ll)])
    subprocess.run(cmd, check=True)
    ir = ll.read_text()
    ir = ir.replace("@__lggpu_mma_8816_u8_i8_zero", "@llvm.lggpu.mma.8816.u8.i8.zero")
    ir = ir.replace(
        "insertelement <4 x i32> <i32 poison, i32 0, i32 0, i32 0>",
        "insertelement <4 x i32> poison",
    )
    _shuf_id = [0]
    def _fix_shuf(m):
        dst, vec, idx = m.group(1), m.group(2), int(m.group(3))
        if idx >= 4:
            idx -= 4
        tmp = f"%_shuf_e{_shuf_id[0]}"
        _shuf_id[0] += 1
        return (
            f"{tmp} = extractelement <4 x i32> {vec}, i64 {idx}\n"
            f"  {dst} = insertelement <4 x i32> poison, i32 {tmp}, i64 0"
        )
    ir = re.sub(
        r"(%\w+)\s*=\s*shufflevector <4 x i32> (%\w+), <4 x i32> <i32 poison, i32 0, i32 0, i32 0>, <4 x i32> <i32 (0), i32 5, i32 6, i32 7>",
        _fix_shuf,
        ir,
    )
    ir = re.sub(
        r"(%\w+)\s*=\s*shufflevector <4 x i32> <i32 poison, i32 0, i32 0, i32 0>, <4 x i32> (%\w+), <4 x i32> <i32 ([567]), i32 1, i32 2, i32 3>",
        _fix_shuf,
        ir,
    )
    ll.write_text(ir)
    env = dict(
        os.environ,
        LGGPU_OPENCL_FROM_IR="1",
        LGGPU_OPENCL_SIMT="1",
        LGGPU_OPENCL_ALLOW_ATOMIC="1",
        LGGPU_ASSUME_NO_HIGH_CARRY="1",
    )
    with open(ll, "rb") as fi, open(lgb, "wb") as fo, open(err, "wb") as fe:
        subprocess.run(
            ["python3", str(COMP), "--kernel", kern_name, "--abi", "5"],
            stdin=fi, stdout=fo, stderr=fe, env=env, check=True,
        )
    ll.unlink()
    err.unlink()
    b = lgb.read_bytes()
    code_off = len(b) - struct.unpack("<I", b[12:16])[0]
    code_sz = struct.unpack("<I", b[44:48])[0]
    code = b[code_off:code_off + code_sz]
    lines = [" ".join(f"0x{code[i+j]:02x}" for j in range(8)) for i in range(0, len(code), 8)]
    p = subprocess.run(
        [str(MC), "--disassemble", "--triple=lggpu"],
        input="\n".join(lines), capture_output=True, text=True, check=True,
    )
    dlines = [l.strip() for l in p.stdout.splitlines() if l.strip() and not l.strip().startswith(".text")]
    n_st = sum(1 for l in dlines if l.startswith("store_"))
    n_chk = sum(1 for l in dlines if l.startswith("check"))
    n_mulhi = sum(1 for l in dlines if "v_mul_hi" in l)
    max_v = max((int(m) for l in dlines for m in re.findall(r"\bv(\d+)\b", l)), default=0)
    print(
        f"built {lgb.name}: bytes={len(b)} insns={len(dlines)} max_v={max_v} "
        f"chk={n_chk} stores={n_st} mulhi={n_mulhi}"
    )
    assert n_st == exp_stores, f"unexpected stores={n_st} (expected {exp_stores}) in {out_name}"
