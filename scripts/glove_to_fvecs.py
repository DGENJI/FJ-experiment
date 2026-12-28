#!/usr/bin/env python3
"""glove.twitter.27B.200d.txt (read from stdin) -> glove1.2m_base.fvecs.

Every line is "<token> v1 ... v200"; tokens can contain odd unicode, so the
200 values are taken as the LAST 200 space-separated fields. Output: fvecs
(int32 dim, then dim float32 per row), rows in file order.
  unzip -p glove.twitter.27B.zip glove.twitter.27B.200d.txt | python3 glove_to_fvecs.py OUT.fvecs
"""
import struct
import sys

try:                      # numpy when available; otherwise struct, which gives the same bytes
    import numpy as np    # (both parse each value to a double and round it to float32)
except ImportError:
    np = None

D = 200
out = sys.argv[1]
hdr = struct.pack("i", D)
n = 0
with open(out + ".tmp", "wb") as f:
    buf = []
    for line in sys.stdin.buffer:
        parts = line.rstrip(b"\n").rstrip(b"\r").split(b" ")
        vals = parts[-D:]
        if len(vals) != D:
            sys.exit(f"line {n + 1}: {len(vals)} values")
        if np is not None:
            buf.append(hdr + np.array(vals, dtype=np.float32).tobytes())
        else:
            buf.append(hdr + struct.pack(f"{D}f", *map(float, vals)))
        n += 1
        if len(buf) == 65536:
            f.write(b"".join(buf)); buf = []
    f.write(b"".join(buf))
import os
os.replace(out + ".tmp", out)
print(f"{n} x {D} -> {out}")
