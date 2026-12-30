#!/usr/bin/env python3
"""Copy the rows listed in ROWS.ivecs ([n][row ids], int32) out of IN.fvecs, in that order,
into OUT.fvecs. Pure Python (no numpy); the bytes of every row are copied unchanged.
  python3 take_rows.py IN.fvecs ROWS.ivecs OUT.fvecs"""
import os
import struct
import sys

src, rows_f, dst = sys.argv[1], sys.argv[2], sys.argv[3]
with open(rows_f, "rb") as f:
    n = struct.unpack("<i", f.read(4))[0]
    rows = struct.unpack(f"<{n}i", f.read(4 * n))
tmp = f"{dst}.tmp{os.getpid()}"
with open(src, "rb") as fi, open(tmp, "wb") as fo:
    d = struct.unpack("<i", fi.read(4))[0]
    rec = 4 + 4 * d
    for r in rows:
        fi.seek(r * rec)
        b = fi.read(rec)
        if len(b) != rec or struct.unpack("<i", b[:4])[0] != d:
            sys.exit(f"row {r}: not a {d}-d record of {src}")
        fo.write(b)
os.replace(tmp, dst)
print(f"{n} rows of {src} -> {dst}")
