#!/usr/bin/env python3
"""Copy the values at the rows listed in ROWS.ivecs out of a label / attribute file
([n] int32 + n 4-byte values: .ivecs labels or .f32 numeric attributes) into OUT, same layout.
Pure Python (no numpy); the bytes of every value are copied unchanged.
  python3 take_labels.py IN ROWS.ivecs OUT"""
import os
import struct
import sys

src, rows_f, dst = sys.argv[1], sys.argv[2], sys.argv[3]
with open(rows_f, "rb") as f:
    n = struct.unpack("<i", f.read(4))[0]
    rows = struct.unpack(f"<{n}i", f.read(4 * n))
with open(src, "rb") as f:
    b = f.read()
N = struct.unpack("<i", b[:4])[0]
if len(b) != 4 + 4 * N:
    sys.exit(f"{src}: not [n] + n 4-byte values")
out = bytearray(struct.pack("<i", n))
for r in rows:
    if not 0 <= r < N:
        sys.exit(f"row {r} out of range (n = {N})")
    out += b[4 + 4 * r: 8 + 4 * r]
tmp = f"{dst}.tmp{os.getpid()}"
with open(tmp, "wb") as f:
    f.write(out)
os.replace(tmp, dst)
print(f"{n} values of {src} -> {dst}")
