#!/usr/bin/env python3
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
    python3 scripts/gen_fgemm32_col.py --kmax $k --load-bl0 --tight \\
      --pad-a 96 --pad-b 96 --out kernels/fgemm32_k${k}_pad.lgb
  done
  python3 scripts/gen_fgemm32_col.py --kmax 2048 --no-col --load-bl0 --tight \\
    --out kernels/fgemm32_k2048.lgb
  python3 scripts/gen_fgemm32_col.py --kmax 2048 --no-col --load-bl0 --tight \\
    --pad-a 96 --pad-b 96 --out kernels/fgemm32_k2048_pad.lgb
"""
import argparse
import sys
import tempfile
from pathlib import Path

ASM_DIR = Path("/home/ilikara/loonggpu-slop/work/ort131/onnxruntime/core/providers/lggpu/asm")
TOOLS = Path("/home/ilikara/loonggpu-slop/lg200-llvm/build/bin")
sys.path.insert(0, str(ASM_DIR))
import mk_lgb  # noqa: E402


def branch_word(opcode, target_idx, cur_idx, pred=None):
    disp = (target_idx - (cur_idx + 1)) & 0xFFFFFFFF
    return f"b 0x{disp:08x}" if opcode == "b" else f"czb {pred}, 0x{disp:08x}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmax", type=int, choices=[512, 1024, 1792, 2048], required=True)
    ap.add_argument("--no-col", action="store_true", help="keep row-major block order")
    ap.add_argument("--load-bl0", action="store_true", help="set bl1(0) on K-loop load_v_flat_b128")
    ap.add_argument("--tight", action="store_true", help="use tightened 32-bit K-loop addressing")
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
    args = ap.parse_args()

    src = (ASM_DIR / f"fgemm32_k{args.kmax}.s").read_text().splitlines()
    tmpl = Path(f"/home/ilikara/loonggpu-slop/work/tmp/f32ship_deploy/fgemm32_k{args.kmax}.lgb")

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
