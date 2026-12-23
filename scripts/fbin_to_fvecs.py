#!/usr/bin/env python3
"""First N rows of a .fbin file (int32 n, int32 d, then n*d float32) -> .fvecs.

Standard library only. The input may be a prefix of the full file (a range download),
so its header n can be larger than the rows present; N rows must be present.
  python3 fbin_to_fvecs.py IN.fbin OUT.fvecs N
"""
import os
import struct
import sys

src, out, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(src, "rb") as f, open(out + ".tmp", "wb") as g:
    n, d = struct.unpack("<ii", f.read(8))
    if N > n:
        sys.exit(f"{src}: header has {n} rows, {N} requested")
    hdr, row = struct.pack("<i", d), 4 * d
    left = N
    while left:
        m = min(left, 65536)
        buf = f.read(m * row)
        if len(buf) != m * row:
            sys.exit(f"{src}: truncated at row {N - left}")
        g.write(b"".join(hdr + buf[i * row:(i + 1) * row] for i in range(m)))
        left -= m
os.replace(out + ".tmp", out)
print(f"{N} x {d} -> {out}")
