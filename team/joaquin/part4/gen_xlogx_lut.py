"""Write rtl/xlogx_lut.vh: the p ln p table of MonarchAttention, the same values as
build_xlogx_lut() in python/vit_fixed.py.
Run from the project folder: python team/joaquin/part4/gen_xlogx_lut.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
from vit_fixed import ONE, build_xlogx_lut  # noqa: E402

lut = build_xlogx_lut()
lines = [
    "// Same table as build_xlogx_lut() in python/vit_fixed.py (MonarchAttention, Part 4).",
    "// p * ln(p) in Q4.12 for the Q0.12 probability p = i / 4096, i = 0 .. 4096.",
    "// Values lie in [-1/e, 0] (-1507 .. 0); entry 0 is 0, the limit of p ln p.",
    "// xlogx_lut_lookup(p) returns xlogx_lut[p] for a probability p in 0 .. 4096.",
    "",
    f"reg signed [15:0] xlogx_lut [0:{ONE}];",
    "",
    "initial begin",
]
lines += [f"    xlogx_lut[{i}] = -16'sd{-v};" if v < 0 else f"    xlogx_lut[{i}] = 16'sd{v};"
          for i, v in enumerate(lut)]
lines += [
    "end",
    "",
    "function automatic logic signed [15:0] xlogx_lut_lookup(input logic signed [15:0] p);",
    "    xlogx_lut_lookup = xlogx_lut[p[12:0]];",
    "endfunction",
    "",
]
(ROOT / "rtl" / "xlogx_lut.vh").write_text("\n".join(lines))
print(f"wrote rtl/xlogx_lut.vh ({len(lut)} entries, min {lut.min()}, max {lut.max()})")
