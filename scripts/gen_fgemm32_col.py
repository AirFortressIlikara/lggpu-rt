#!/usr/bin/env python3
"""Build general (any M, N) column-major ticket-order fgemm32_k{512,1024,1792}.lgb.

Replaces the block-grid divisor `cols = n_pad >> 6` (from v18 = nm & 0xFFFF) with
`rows = m_pad >> 6` (from v12 >> 22), then swaps (v1, v4) after the div/mod loop so:
  v1 = ticket % rows  (block_row in [0, rows))
  v4 = ticket / rows  (block_col in [0, cols))

Consecutive waves therefore march down a column of blocks and reuse B across rows,
working identically for square and rectangular (M != N) matrices.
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
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src = (ASM_DIR / f"fgemm32_k{args.kmax}.s").read_text().splitlines()
    tmpl = Path(f"/home/ilikara/loonggpu-slop/work/tmp/f32ship_deploy/fgemm32_k{args.kmax}.lgb")

    # Fix two known disassembler defects recorded in images.txt (v102 misprinted)
    assert src[340] == "v_mov_b32 p0, v150, v150", src[340]
    src[340] = "v_mov_b32 p0, v102, v150"
    assert src[1374] == "store_v_flat_b32 p0, v0-v1, s20-s21, bl1", src[1374]
    src[1374] = "store_v_flat_b32 p0, v102, v0-v1, s20-s21, bl1"

    n_bl0 = 0
    if args.load_bl0:
        for i in range(422, 497):
            if "load_v_flat_b128" in src[i]:
                src[i] = src[i].replace(", bl1", ", bl1(0)")
                n_bl0 += 1
        assert n_bl0 == 24, n_bl0

    if not args.no_col:
        assert src[134] == "v_srl_b32 p0, v20, v18, v0", src[134]
        assert src[136] == "v_mov_imm_b32 p0, v0, 0x00000003", src[136]
        src_mod = (
            src[:134]
            + [
                "v_mov_imm_b32 p0, v0, 0x00000016",
                "v_srl_b32 p0, v20, v12, v0",
            ]
            + src[135:214]
            + [
                "v_mov_b32 p0, v5, v1",
                "v_mov_b32 p0, v1, v4",
                "v_mov_b32 p0, v4, v5",
            ]
            + src[214:]
        )
        o_czb = 1597 + 4
        assert src_mod[o_czb].startswith("czb p1,"), src_mod[o_czb]
        src_mod[o_czb] = branch_word("czb", 137, o_czb, pred="p1")
    else:
        src_mod = src

    class Args:
        pass
    a = Args()
    a.args = []
    a.vgpr = 256
    a.sgpr = 22
    a.template = tmpl
    a.patch_word = []
    with tempfile.TemporaryDirectory() as td:
        img = mk_lgb.build(TOOLS, src_mod, Path(td), a)
    Path(args.out).write_bytes(img)
    print(f"kmax={args.kmax} col={not args.no_col} load_bl0={n_bl0}: {len(img)} bytes, {len(src_mod)} instrs")


if __name__ == "__main__":
    main()
