#!/usr/bin/env python3
"""Rows START .. START+N-1 of a .fbin file (int32 n, int32 d, then n*d float32) -> .fvecs.
A .u8bin file (the same layout with uint8 values, e.g. Big-ANN YFCC) is converted to float32.

Standard library only. The input may be a prefix of the full file (a range download),
so its header n can be larger than the rows present; the requested rows must be present.
  python3 fbin_to_fvecs.py IN.{fbin,u8bin} OUT.fvecs START N
"""
import array
import os
import struct
import sys

src, out, START, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
tmp = f"{out}.tmp{os.getpid()}"   # private name: two runs may convert the same file at once
with open(src, "rb") as f, open(tmp, "wb") as g:
    n, d = struct.unpack("<ii", f.read(8))
    if START + N > n:
        sys.exit(f"{src}: header has {n} rows, rows {START}..{START + N - 1} requested")
    u8 = src.endswith(".u8bin")
    hdr, row = struct.pack("<i", d), (1 if u8 else 4) * d
    f.seek(8 + START * row)
    left = N
    while left:
        m = min(left, 65536)
        buf = f.read(m * row)
        if len(buf) != m * row:
            sys.exit(f"{src}: truncated at row {N - left}")
        if u8:
            buf = array.array("f", array.array("B", buf)).tobytes()   # uint8 -> float32
        r4 = 4 * d
        g.write(b"".join(hdr + buf[i * r4:(i + 1) * r4] for i in range(m)))
        left -= m
os.replace(tmp, out)
print(f"rows {START}..{START + N - 1} ({N} x {d}) -> {out}")
