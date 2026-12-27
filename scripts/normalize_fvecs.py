#!/usr/bin/env python3
"""Scale every vector of an .fvecs file to unit length (squared L2 on unit vectors
ranks neighbours exactly like cosine / angular distance: |x-y|^2 = 2 - 2 cos(x, y)).
Pure Python (no numpy) and deterministic: the squared norm is math.fsum (the exactly
rounded sum, the same on every Python version), each value divided in double and rounded
to float32, so the output is byte-identical on every machine and Python (the md5 in datasets.sh checks it). Zero rows stay zero.
  python3 normalize_fvecs.py IN.fvecs OUT.fvecs"""
import math
import os
import struct
import sys
from array import array

src, dst = sys.argv[1], sys.argv[2]
tmp = f"{dst}.tmp{os.getpid()}"
n = 0
with open(src, "rb") as fi, open(tmp, "wb") as fo:
    while True:
        h = fi.read(4)
        if not h:
            break
        d = struct.unpack("<i", h)[0]
        row = array("f")
        row.frombytes(fi.read(4 * d))
        nrm = math.sqrt(math.fsum(x * x for x in row))   # exactly rounded on every Python (sum() is compensated only since 3.12)
        if nrm > 0:
            row = array("f", [x / nrm for x in row])
        fo.write(h)
        fo.write(row.tobytes())
        n += 1
os.replace(tmp, dst)
print(f"{n} vectors -> {dst} (unit length)")
