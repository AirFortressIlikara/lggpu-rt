#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build optimized fgemm32_k{512,1024,1792,2048}[_pad].lgb kernels for lggpu-rt.

Combines four verified optimizations (all bit-exact, max_abs=0.000e+00 vs CPU):
  1. General (any M, N) column-major ticket order (--col): replaces divisor
     `cols = n_pad >> 6` with `rows = m_pad >> 6` (v12 >> 22) and swaps (v1, v4),
     so consecutive waves reuse B across rows for both square and rectangular shapes.
  2. Cache hint bl1(0) on all 24 K-loop load_v_flat_b128 instructions (--load-bl0),
     keeping epilogue store_v_flat_b32 at bl1.
  3. Tightened 32-bit K-loop address arithmetic (--tight): hoists strideA/B*{1,4}
     into preheader, uses v_add_imm_u32 for +0x10/+0x20/+0x30 offsets, and drops
     redundant v_addc_u32 / v_sll_b64 / v_mov_imm_b32 inside the loop (64 -> ~22
     non-FMA ALU instructions per 4-k iteration; all buffers stay within a single
     256 MB-aligned GTT window so lo-32 never carries).
  4. Row-stride padding (--pad-a/--pad-b, 96 floats each): LG200 has no L2 and a
     small set-associative L1, so a packed row stride of 8192 B (2048 floats)
     maps every K row to the same cache sets.  The *_pad kernels add 96 floats
     to both packed row strides; the host selects them when m_pad or n_pad is a
     multiple of 2048 and packs with the same stride.

Committed images are rebuilt with (from the lggpu-rt directory):
  for k in 512 1024 1792; do
    python3 scripts/gen_fgemm32_col.py --kmax $k --load-bl0 --tight \\
      --out kernels/fgemm32_k${k}.lgb
  done
  python3 scripts/gen_fgemm32_col.py --kmax 512 --load-bl0 --tight \\
    --pad-a 96 --pad-b 96 --out kernels/fgemm32_k512_pad.lgb
  # k1024/k1792/k2048 _pad images use the SM-staged K loop (--staged):
  for k in 1024 1792; do
    python3 scripts/gen_fgemm32_col.py --kmax $k --load-bl0 --tight --staged \\
      --pad-a 96 --pad-b 96 --out kernels/fgemm32_k${k}_pad.lgb
  done
  python3 scripts/gen_fgemm32_col.py --kmax 2048 --no-col --load-bl0 --tight \\
    --out kernels/fgemm32_k2048.lgb
  python3 scripts/gen_fgemm32_col.py --kmax 2048 --no-col --load-bl0 --tight --staged \\
    --pad-a 96 --pad-b 96 --out kernels/fgemm32_k2048_pad.lgb
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ASM_DIR = Path(os.environ.get(
    "LGGPU_ASM_DIR", REPO_ROOT / "work/ort131/onnxruntime/core/providers/lggpu/asm"))
TOOLS = Path(os.environ.get("LGGPU_LLVM_BIN", REPO_ROOT / "lg200-llvm/build/bin"))
TEMPLATE_DIR = Path(os.environ.get(
    "LGGPU_FGEMM32_TEMPLATE_DIR", REPO_ROOT / "work/tmp/f32ship_deploy"))
sys.path.insert(0, str(ASM_DIR))
import mk_lgb  # noqa: E402


def branch_word(opcode, target_idx, cur_idx, pred=None):
    disp = (target_idx - (cur_idx + 1)) & 0xFFFFFFFF
    return f"b 0x{disp:08x}" if opcode == "b" else f"czb {pred}, 0x{disp:08x}"


# ---------------------------------------------------------------------------
# SM-staged double-buffered K loop (tight 1024-pad body only, work report
# §20.88/§20.90).  Replaces body[433:1005] with a 4-k loop that stages the
# block's A/B tiles through the work-group shared-memory window (0x2000 /
# 0x2800 buffers) and reads them with load_sm_b64.  Accumulation order
# k0,k1,k2,k3 is preserved; max_abs=0.000e+00 on 1024^3.
# ---------------------------------------------------------------------------
_STAGED_K0_A = ["v8", "v10", "v0", "v2", "v12", "v14", "v248", "v250"]
_STAGED_K0_B = ["v4", "v6", "v252", "v254"]
_STAGED_K1_A = ["v244", "v246", "v240", "v242", "v236", "v238", "v224", "v226"]
_STAGED_K1_B = ["v232", "v234", "v228", "v230"]
_STAGED_REMAP = {}
for _k2b, _k0b in ((220, 8), (216, 0), (212, 12), (200, 248), (208, 4), (204, 252)):
    for _j in range(4):
        _STAGED_REMAP[_k2b + _j] = _k0b + _j
for _k3b, _k1b in ((196, 244), (192, 240), (188, 236), (176, 224), (184, 232), (180, 228)):
    for _j in range(4):
        _STAGED_REMAP[_k3b + _j] = _k1b + _j
_STAGED_ADDR = [f"v{205 + i}" for i in range(12)]
_STAGED_DATA = [f"v{176 + i}" for i in range(16)]
_STAGED_A_OFF = [0, 8, 16, 24, 36, 44, 52, 60]


def staged_kloop_transform(body, kmax=1024, nop=()):
    """Return body with the tight K loop (body[433:1005]) replaced by the staged loop."""
    import re

    n = len(body)
    p = body.index("v_mov_imm_b32 p0, v173, 0x00000002")
    assert body[p + 4].startswith("v_sll_b32 p0, v170, v170"), body[p + 4]
    loop_head = p + 5
    assert body[loop_head] == "v_mov_b32 p0, v179, v157", body[loop_head]
    Lc = None
    for i, l in enumerate(body):
        m = re.match(r"czb p1, 0x([0-9a-fA-F]{8})$", l)
        if m and ((i + 1 + int(m.group(1), 16)) & 0xFFFFFFFF) == loop_head:
            Lc = i
            break
    assert Lc is not None
    assert body[Lc + 1] == "b 0x00000000", body[Lc + 1]
    assert body[Lc - 1] == "s_and_b32 (scc) p1, p0, s0", body[Lc - 1]
    loop_end = Lc + 2
    fmac0 = loop_head + 52
    assert body[fmac0].startswith("v_mac_f32"), body[fmac0]
    assert body[loop_head + 51] == "check k vm vs sm", body[loop_head + 51]
    assert body[fmac0 + 511].startswith("v_mac_f32"), body[fmac0 + 511]

    # the compiled FMA blocks must use the expected operand sets, in k order
    sets = {"k0": set(range(0, 16)) | set(range(248, 256)), "k1": set(range(224, 248)),
            "k2": set(range(200, 224)), "k3": set(range(176, 200))}
    for name, lo in (("k0", fmac0), ("k1", fmac0 + 128), ("k2", fmac0 + 256),
                     ("k3", fmac0 + 384)):
        used = set()
        for l in body[lo:lo + 128]:
            m = re.match(r"v_mac_f32 p0, (v\d+), (v\d+), (v\d+)", l)
            assert m, l
            used |= {int(m.group(2)[1:]), int(m.group(3)[1:])}
        assert used <= sets[name], (name, sorted(used - sets[name])[:5])

    def remap_line(l):
        def sub(m):
            r = int(m.group(1))
            return f"v{_STAGED_REMAP.get(r, r)}"
        return re.sub(r"\bv(\d+)\b", sub, l)

    fma_half0 = body[fmac0:fmac0 + 256]
    fma_half1 = [remap_line(l) for l in body[fmac0 + 256:fmac0 + 512]]

    def imm_add(dst, base, imm):
        return f"v_add_imm_u32 p0, {dst}, {base}, 0x{imm:08x}"

    def read_addrs_on(base_a, base_b, k):
        # bank-conflict-free layout (§20.95): A slot stride 36 B (9 words) and
        # a-region stride 288 B; reads offset 72*a + 36*p + 8*j
        off = 288 * k
        out = [imm_add(_STAGED_ADDR[i], base_a, off + _STAGED_A_OFF[i]) for i in range(8)]
        out += [imm_add(_STAGED_ADDR[8 + i], base_b, off + 8 * i) for i in range(4)]
        return out

    def read_loads(a_d, b_d):
        return ([f"load_sm_b64 p0, {a_d[i]}, {_STAGED_ADDR[i]}" for i in range(8)]
                + [f"load_sm_b64 p0, {b_d[i]}, {_STAGED_ADDR[8 + i]}" for i in range(4)])

    _ST_STORES = [(192, 0), (194, 8), (196, 16), (198, 24),
                  (200, 0x480), (202, 0x488), (204, 0x490), (206, 0x498)]

    pre = [
        "v_mov_imm_b32 p0, v217, 0x00000003",
        "v_mov_imm_b32 p0, v218, 0x00000006",
        "v_mov_imm_b32 p0, v219, 0x00000005",
        "v_mov_imm_b32 p0, v220, 0x00000002",
        "v_threadid_u32 p0, v205",
        "v_and_imm_b32 p0, v205, v205, 0x0000001f",
        "v_srl_b32 p0, v206, v205, v217",
        "v_and_imm_b32 p0, v207, v205, 0x00000007",
        "v_sll_b32 p0, v208, v206, v218",
        "v_sll_b32 p0, v209, v207, v219",
        "v_mul_i32 p0, v210, v206, v169",
        "v_mul_i32 p0, v211, v206, v171",
        "v_sub_i32 p0, v212, v156, v208, vcc(s0)",
        "v_add_u32 p0, v212, v212, v210, vcc(s0)",
        "v_add_u32 p0, v192, v212, v209, v205",  # placeholder fixed below
    ]
    pre = pre[:-1]
    pre += [
        "v_add_u32 p0, v192, v212, v209, vcc(s0)",
        "v_mov_b32 p0, v193, v157",
        "v_add_imm_u32 p0, v196, v192, 0x00000010",
        "v_mov_b32 p0, v197, v157",
        "v_add_u32 p0, v194, v158, v211, vcc(s0)",
        "v_mov_b32 p0, v195, v159",
        "v_add_imm_u32 p0, v198, v194, 0x00000010",
        "v_mov_b32 p0, v199, v159",
        "v_sll_b32 p0, v213, v206, v217",            # 8a
        "v_add_u32 p0, v214, v208, v213, vcc(s0)",   # 72a
        "v_add_imm_u32 p0, v200, v214, 0x00002000",  # RdA = 0x2000 + 72a
        "v_sll_b32 p0, v213, v207, v220",            # 4b
        "v_add_u32 p0, v214, v209, v213, vcc(s0)",   # 36b
        "v_add_imm_u32 p0, v201, v214, 0x00002480",  # RdB = 0x2480 + 36b
        "v_sll_b32 p0, v213, v208, v220",            # 256a
        "v_sll_b32 p0, v215, v206, v219",            # 32a
        "v_add_u32 p0, v215, v215, v213, vcc(s0)",   # 288a
        "v_add_u32 p0, v214, v215, v214, vcc(s0)",   # 288a + 36b
        "v_add_imm_u32 p0, v202, v214, 0x00002000",  # St = 0x2000 + 288a + 36b
        "v_mov_imm_b32 p0, v203, 0x00000900",
        "v_mov_imm_b32 p0, v204, 0x00000000",
        "load_v_flat_b128 p0, v176, v192-v193, s20-s21, bl1(0)",
        "load_v_flat_b128 p0, v180, v196-v197, s20-s21, bl1(0)",
        "load_v_flat_b128 p0, v184, v194-v195, s20-s21, bl1(0)",
        "load_v_flat_b128 p0, v188, v198-v199, s20-s21, bl1(0)",
        "check k vm vs sm",
        imm_add("v205", "v202", 0),
        imm_add("v206", "v202", 8),
        imm_add("v207", "v202", 16),
        imm_add("v208", "v202", 24),
        imm_add("v209", "v202", 0x480),
        imm_add("v210", "v202", 0x488),
        imm_add("v211", "v202", 0x490),
        imm_add("v212", "v202", 0x498),
        "store_sm_b64 p0, v176, v205",
        "store_sm_b64 p0, v178, v206",
        "store_sm_b64 p0, v180, v207",
        "store_sm_b64 p0, v182, v208",
        "store_sm_b64 p0, v184, v209",
        "store_sm_b64 p0, v186, v210",
        "store_sm_b64 p0, v188, v211",
        "store_sm_b64 p0, v190, v212",
        "v_add_u32 p0, v192, v192, v168, vcc(s0)",
        "v_add_u32 p0, v194, v194, v170, vcc(s0)",
        "v_add_u32 p0, v202, v202, v203, vcc(s0)",
    ]

    loop = ["check k vm vs sm"]
    loop += read_addrs_on("v200", "v201", 0)
    loop += read_loads(_STAGED_K0_A, _STAGED_K0_B)
    loop += read_addrs_on("v200", "v201", 1)
    loop += read_loads(_STAGED_K1_A, _STAGED_K1_B)
    loop += read_addrs_on("v200", "v201", 2)
    loop.append("check k vm vs sm")
    loop += [
        "v_add_imm_u32 p0, v196, v192, 0x00000010",
        "v_add_imm_u32 p0, v198, v194, 0x00000010",
        "load_v_flat_b128 p0, v176, v192-v193, s20-s21, bl1(0)",
        "load_v_flat_b128 p0, v180, v196-v197, s20-s21, bl1(0)",
        "load_v_flat_b128 p0, v184, v194-v195, s20-s21, bl1(0)",
        "load_v_flat_b128 p0, v188, v198-v199, s20-s21, bl1(0)",
    ]
    loop += fma_half0
    loop += read_loads(_STAGED_K0_A, _STAGED_K0_B)
    loop += read_addrs_on("v200", "v201", 3)
    loop += read_loads(_STAGED_K1_A, _STAGED_K1_B)
    for i, (_, off) in enumerate(_ST_STORES):
        loop.append(imm_add(_STAGED_ADDR[i], "v202", off))
    loop += [
        "v_add_u32 p0, v200, v200, v203, vcc(s0)",
        "v_add_u32 p0, v201, v201, v203, vcc(s0)",
        "v_sub_i32 p0, v202, v202, v203, vcc(s0)",
        "v_sub_i32 p0, v203, v204, v203, vcc(s0)",
        "v_add_imm_u32 p0, v172, v172, 0x00000004",
        "v_add_u32 p0, v192, v192, v168, vcc(s0)",
        "v_add_u32 p0, v194, v194, v170, vcc(s0)",
        "check k vm vs sm",
    ]
    for i, (d, _) in enumerate(_ST_STORES):
        loop.append(f"store_sm_b64 p0, {_STAGED_DATA[d - 192]}, {_STAGED_ADDR[i]}")
    loop += fma_half1
    loop += [
        "check k vm vs sm",
        f"v_cmp_imm_gt_u32 p0, s0, v172, 0x{(kmax - 9):08x}",
        "s_and_b32 (scc) p1, p0, s0",
        "CZB",
        "b 0x00000000",
    ]
    peeled = ["check k vm vs sm"]
    peeled += read_addrs_on("v200", "v201", 0)
    peeled += read_loads(_STAGED_K0_A, _STAGED_K0_B)
    peeled += read_addrs_on("v200", "v201", 1)
    peeled += read_loads(_STAGED_K1_A, _STAGED_K1_B)
    peeled += read_addrs_on("v200", "v201", 2)
    peeled.append("check k vm vs sm")
    peeled += fma_half0
    peeled += read_loads(_STAGED_K0_A, _STAGED_K0_B)
    peeled += read_addrs_on("v200", "v201", 3)
    peeled += read_loads(_STAGED_K1_A, _STAGED_K1_B)
    peeled.append("check k vm vs sm")
    peeled += fma_half1

    cut = loop_head
    nb = body[:cut] + pre + loop + peeled + body[loop_end:]
    if nop:
        cats = {
            "reads": lambda l: l.startswith("load_sm_b64"),
            "stage": lambda l: l.startswith("load_v_flat_b128"),
            "store": lambda l: l.startswith("store_sm_b64"),
            "check": lambda l: l == "check k vm vs sm",
            "fma": lambda l: l.startswith("v_mac_f32"),
        }
        for k in nop:
            assert k in cats, k
        for i in range(cut, cut + len(pre) + len(loop) + len(peeled)):
            for k in nop:
                if cats[k](nb[i]):
                    nb[i] = "nop"
                    break
    orig = list(range(cut)) + [-1] * (len(pre) + len(loop) + len(peeled)) \
        + list(range(loop_end, n))
    newpos = {}
    for i, o in enumerate(orig):
        if o >= 0 and o not in newpos:
            newpos[o] = i
    loop_head_new = cut + len(pre)
    czb_i = cut + len(pre) + len(loop) - 2
    assert nb[czb_i] == "CZB", nb[czb_i]
    nb[czb_i] = f"czb p1, 0x{(loop_head_new - (czb_i + 1)) & 0xffffffff:08x}"
    for i, line in enumerate(nb):
        if i == czb_i:
            continue
        mc = re.match(r"czb (p\d+), 0x([0-9a-fA-F]{8})$", line)
        mb = re.match(r"b 0x([0-9a-fA-F]{8})$", line)
        if mc and orig[i] >= 0:
            tgt = (orig[i] + 1 + int(mc.group(2), 16)) & 0xFFFFFFFF
            if tgt in newpos:
                nd = (newpos[tgt] - (i + 1)) & 0xFFFFFFFF
                nb[i] = f"czb {mc.group(1)}, 0x{nd:08x}"
        elif mb and orig[i] >= 0:
            tgt = (orig[i] + 1 + int(mb.group(1), 16)) & 0xFFFFFFFF
            if tgt in newpos:
                nd = (newpos[tgt] - (i + 1)) & 0xFFFFFFFF
                nb[i] = f"b 0x{nd:08x}"
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmax", type=int, choices=[512, 1024, 1792, 2048], required=True)
    ap.add_argument("--no-col", action="store_true", help="keep row-major block order")
    ap.add_argument("--load-bl0", action="store_true", help="set bl1(0) on K-loop load_v_flat_b128")
    ap.add_argument("--tight", action="store_true", help="use tightened 32-bit K-loop addressing")
    ap.add_argument(
        "--addr-parallel",
        action="store_true",
        help="tight mode with 10 independent address pairs (k3 operand registers) and "
             "batched address adds so each load's address is computed >=4 instructions earlier",
    )
    ap.add_argument(
        "--pad-a",
        type=int,
        default=0,
        help="extra floats per packed-A row (host must pack with rows_pad = m_pad + pad)",
    )
    ap.add_argument(
        "--pad-b",
        type=int,
        default=0,
        help="extra floats per packed-B/C row (host must pack with n_pad = n_pad + pad)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--staged", action="store_true",
                    help="replace the tight K loop with the SM-staged double-buffered loop "
                         "(1024 pad kernel only)")
    ap.add_argument("--nop", default="",
                    help="debug: comma-separated staged-body categories to replace with nop "
                         "(reads,stage,store,check,fma)")
    args = ap.parse_args()

    src = (ASM_DIR / f"fgemm32_k{args.kmax}.s").read_text().splitlines()
    tmpl = TEMPLATE_DIR / f"fgemm32_k{args.kmax}.lgb"

    # Fix two known disassembler defects recorded in images.txt (v102 misprinted)
    assert src[340] == "v_mov_b32 p0, v150, v150", src[340]
    src[340] = "v_mov_b32 p0, v102, v150"
    assert src[1374] == "store_v_flat_b32 p0, v0-v1, s20-s21, bl1", src[1374]
    src[1374] = "store_v_flat_b32 p0, v102, v0-v1, s20-s21, bl1"

    bl = "bl1(0)" if args.load_bl0 else "bl1"
    prologue = list(src[:422])
    macs = list(src[498:1010])
    epilogue = list(src[1022:])

    outer_target = 136
    if not args.no_col:
        assert prologue[134] == "v_srl_b32 p0, v20, v18, v0", prologue[134]
        assert prologue[136] == "v_mov_imm_b32 p0, v0, 0x00000003", prologue[136]
        prologue = (
            prologue[:134]
            + [
                "v_mov_imm_b32 p0, v0, 0x00000016",
                "v_srl_b32 p0, v20, v12, v0",
            ]
            + prologue[135:214]
            + [
                "v_mov_b32 p0, v5, v1",
                "v_mov_b32 p0, v1, v4",
                "v_mov_b32 p0, v4, v5",
            ]
            + prologue[214:]
        )
        outer_target = 137

    if args.pad_a:
        stride_line = "v_srl_b32 p0, v154, v8, v6"
        pos = prologue.index(stride_line)
        prologue.insert(
            pos + 1,
            f"v_add_imm_u32 p0, v154, v154, 0x{args.pad_a & 0xFFFFFFFF:08x}",
        )
    if args.pad_b:
        # Insert after the v20 (block-grid divisor) computation so the grid
        # still derives from the unpadded n_pad; only strideB and the C row
        # stride (both read v18 later) pick up the padding.
        pos = next(
            i
            for i, l in enumerate(prologue)
            if l.startswith("v_srl_b32 p0, v20,")
        )
        prologue.insert(
            pos + 1,
            f"v_add_imm_u32 p0, v18, v18, 0x{args.pad_b & 0xFFFFFFFF:08x}",
        )

    if args.tight:
        preheader = [
            "v_mov_imm_b32 p0, v173, 0x00000002",
            "v_sll_b32 p0, v169, v154, v173",  # 1 * strideA in bytes (v154 preserved)
            "v_sll_b32 p0, v171, v18, v173",   # 1 * strideB in bytes (v18 preserved)
            "v_sll_b32 p0, v168, v168, v173",  # 4 * strideA in bytes
            "v_sll_b32 p0, v170, v170, v173",  # 4 * strideB in bytes
        ]
        # v178-v179 (A_hi cached in v179) and v180-v181 (B_hi cached in v181) are only
        # overwritten by the final k+3 loads (dst v176 and v180), matching orig line 491/497.
        if args.addr_parallel:
            # v2: no load's address pair is written by an earlier load of the group.
            # k0..k2 addresses live in v188..v199 (P0..P5, re-used per k; the previous
            # k's loads read them at issue before the next k's adds); the k+3 addresses
            # live in v176..v187 (K0..K3, L0..L1) and its last three loads read their
            # own destination pair (self-alias, like the original kernel's final B).
            hi = ["v_mov_b32 p0, %s, %s" % (h, s) for h, s in [
                ("v177", "v157"), ("v179", "v157"), ("v183", "v157"), ("v187", "v157"),
                ("v181", "v159"), ("v185", "v159"),
                ("v189", "v157"), ("v191", "v157"), ("v193", "v157"),
                ("v195", "v159"), ("v197", "v157"), ("v199", "v159"),
            ]]

            def ld(dst, pair):
                return f"load_v_flat_b128 p0, {dst}, {pair}, s20-s21, {bl}"

            loads_block = [
                *hi,
                # k0 offsets (P0..P3), k1/k2 bases (P4/P5), k3 bases (K0/L0)
                "v_add_imm_u32 p0, v188, v156, 0x00000010",
                "v_add_imm_u32 p0, v190, v156, 0x00000020",
                "v_add_imm_u32 p0, v192, v156, 0x00000030",
                "v_add_imm_u32 p0, v194, v158, 0x00000010",
                "v_add_u32 p0, v196, v156, v169, vcc(s0)",
                "v_add_u32 p0, v198, v158, v171, vcc(s0)",
                "v_add_u32 p0, v178, v156, v164, vcc(s0)",
                "v_add_u32 p0, v184, v158, v166, vcc(s0)",
                # k0 loads
                ld("v8", "v156-v157"), ld("v0", "v188-v189"), ld("v12", "v190-v191"),
                ld("v248", "v192-v193"), ld("v4", "v158-v159"), ld("v252", "v194-v195"),
                # k1 offsets (P4/P5 now hold the k1 bases)
                "v_add_imm_u32 p0, v188, v196, 0x00000010",
                "v_add_imm_u32 p0, v190, v196, 0x00000020",
                "v_add_imm_u32 p0, v192, v196, 0x00000030",
                "v_add_imm_u32 p0, v194, v198, 0x00000010",
                # k1 loads
                ld("v244", "v196-v197"), ld("v240", "v188-v189"), ld("v236", "v190-v191"),
                ld("v224", "v192-v193"), ld("v232", "v198-v199"), ld("v228", "v194-v195"),
                # k2 bases (P4/P5), k3 offsets (K1..K3, L1)
                "v_add_u32 p0, v196, v156, v160, vcc(s0)",
                "v_add_u32 p0, v198, v158, v162, vcc(s0)",
                "v_add_imm_u32 p0, v186, v178, 0x00000010",
                "v_add_imm_u32 p0, v182, v178, 0x00000020",
                "v_add_imm_u32 p0, v176, v178, 0x00000030",
                "v_add_imm_u32 p0, v180, v184, 0x00000010",
                # k2 offsets
                "v_add_imm_u32 p0, v188, v196, 0x00000010",
                "v_add_imm_u32 p0, v190, v196, 0x00000020",
                "v_add_imm_u32 p0, v192, v196, 0x00000030",
                "v_add_imm_u32 p0, v194, v198, 0x00000010",
                # k2 loads
                ld("v220", "v196-v197"), ld("v216", "v188-v189"), ld("v212", "v190-v191"),
                ld("v200", "v192-v193"), ld("v208", "v198-v199"), ld("v204", "v194-v195"),
                # k3 loads
                ld("v196", "v178-v179"), ld("v192", "v186-v187"), ld("v188", "v182-v183"),
                ld("v176", "v176-v177"), ld("v184", "v184-v185"), ld("v180", "v180-v181"),
            ]
        else:
            loads_block = [
            "v_mov_b32 p0, v179, v157",
            "v_mov_b32 p0, v181, v159",
            # k+0 A
            f"load_v_flat_b128 p0, v8, v156-v157, s20-s21, {bl}",
            "v_add_imm_u32 p0, v178, v156, 0x00000010",
            f"load_v_flat_b128 p0, v0, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v178, v156, 0x00000020",
            f"load_v_flat_b128 p0, v12, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v178, v156, 0x00000030",
            f"load_v_flat_b128 p0, v248, v178-v179, s20-s21, {bl}",
            # k+0 B
            f"load_v_flat_b128 p0, v4, v158-v159, s20-s21, {bl}",
            "v_add_imm_u32 p0, v180, v158, 0x00000010",
            f"load_v_flat_b128 p0, v252, v180-v181, s20-s21, {bl}",
            # k+1 A
            "v_add_u32 p0, v178, v156, v169, vcc(s0)",
            f"load_v_flat_b128 p0, v244, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v174, v178, 0x00000000",
            "v_add_imm_u32 p0, v178, v174, 0x00000010",
            f"load_v_flat_b128 p0, v240, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v178, v174, 0x00000020",
            f"load_v_flat_b128 p0, v236, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v178, v174, 0x00000030",
            f"load_v_flat_b128 p0, v224, v178-v179, s20-s21, {bl}",
            # k+1 B
            "v_add_u32 p0, v180, v158, v171, vcc(s0)",
            f"load_v_flat_b128 p0, v232, v180-v181, s20-s21, {bl}",
            "v_add_imm_u32 p0, v180, v180, 0x00000010",
            f"load_v_flat_b128 p0, v228, v180-v181, s20-s21, {bl}",
            # k+2 A
            "v_add_u32 p0, v178, v156, v160, vcc(s0)",
            f"load_v_flat_b128 p0, v220, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v174, v178, 0x00000000",
            "v_add_imm_u32 p0, v178, v174, 0x00000010",
            f"load_v_flat_b128 p0, v216, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v178, v174, 0x00000020",
            f"load_v_flat_b128 p0, v212, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v178, v174, 0x00000030",
            f"load_v_flat_b128 p0, v200, v178-v179, s20-s21, {bl}",
            # k+2 B
            "v_add_u32 p0, v180, v158, v162, vcc(s0)",
            f"load_v_flat_b128 p0, v208, v180-v181, s20-s21, {bl}",
            "v_add_imm_u32 p0, v180, v180, 0x00000010",
            f"load_v_flat_b128 p0, v204, v180-v181, s20-s21, {bl}",
            # k+3 A
            "v_add_u32 p0, v178, v156, v164, vcc(s0)",
            f"load_v_flat_b128 p0, v196, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v174, v178, 0x00000000",
            "v_add_imm_u32 p0, v178, v174, 0x00000010",
            f"load_v_flat_b128 p0, v192, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v178, v174, 0x00000020",
            f"load_v_flat_b128 p0, v188, v178-v179, s20-s21, {bl}",
            "v_add_imm_u32 p0, v178, v174, 0x00000030",
            f"load_v_flat_b128 p0, v176, v178-v179, s20-s21, {bl}",
            # k+3 B
            "v_add_u32 p0, v180, v158, v166, vcc(s0)",
            f"load_v_flat_b128 p0, v184, v180-v181, s20-s21, {bl}",
            "v_add_imm_u32 p0, v180, v180, 0x00000010",
            f"load_v_flat_b128 p0, v180, v180-v181, s20-s21, {bl}",
        ]
        ptr_advance = [
            "v_add_u32 p0, v156, v156, v168, vcc(s0)",
            "v_add_u32 p0, v158, v158, v170, vcc(s0)",
            "v_add_imm_u32 p0, v172, v172, 0x00000004",
        ]
    else:
        preheader = []
        loads_block = list(src[422:497])
        if args.load_bl0:
            for i in range(len(loads_block)):
                if "load_v_flat_b128" in loads_block[i]:
                    loads_block[i] = loads_block[i].replace(", bl1", ", bl1(0)")
        ptr_advance = list(src[1010:1017])

    tail_ctrl = [
        *ptr_advance,
        "check k vm vs sm",
        src[1018],  # v_cmp_imm_gt_u32 p0, s0, v172, KMAX-5
        src[1019],  # s_and_b32 (scc) p1, p0, s0
        "CZB_KLOOP",
        "b 0x00000000",
    ]
    loop_idx = len(prologue) + len(preheader)
    body = prologue + preheader + loads_block + ["check k vm vs sm"] + macs + tail_ctrl + epilogue
    k_czb = len(prologue) + len(preheader) + len(loads_block) + 1 + len(macs) + len(ptr_advance) + 3
    assert body[k_czb] == "CZB_KLOOP"
    body[k_czb] = branch_word("czb", loop_idx, k_czb, pred="p1")
    o_czb = len(body) - 4
    assert body[o_czb].startswith("czb p1,"), body[o_czb]
    body[o_czb] = branch_word("czb", outer_target, o_czb, pred="p1")
    if args.staged:
        body = staged_kloop_transform(body, args.kmax,
                                      nop=[s for s in args.nop.split(",") if s])

    class Args:
        pass
    a = Args()
    a.args = []
    a.vgpr = 256
    a.sgpr = 22
    a.template = tmpl
    a.patch_word = []
    with tempfile.TemporaryDirectory() as td:
        img = mk_lgb.build(TOOLS, body, Path(td), a)
    Path(args.out).write_bytes(img)
    print(
        f"kmax={args.kmax} col={not args.no_col} bl0={args.load_bl0} tight={args.tight} "
        f"pad_a={args.pad_a} pad_b={args.pad_b}: {len(img)} B, {len(body)} instrs"
    )


if __name__ == "__main__":
    main()
