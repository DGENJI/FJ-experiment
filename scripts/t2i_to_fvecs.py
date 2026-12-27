#!/usr/bin/env python3
"""Text-to-Image (T2I) X ⋈ Y with inner-product distance, reduced EXACTLY to squared L2:
  X (probes)  x' = (x / |x|, 0)                 scaling a probe does not change its
                                                inner-product ranking
  Y (data)    y' = (y, sqrt(M^2 - |y|^2))       M = max |y| over Y, so every |y'| = M
  |x' - y'|^2 = 1 + M^2 - 2 <x, y> / |x|        -> nearest in L2 = largest inner product
so every program keeps using squared L2 (hnswlib L2Sqr, GitHub NSG, faiss ACORN-1),
unchanged. Pure Python (no numpy), deterministic: norms are math.fsum (exactly rounded on
every Python), each value computed in double and rounded to float32; md5-checked.
  python3 t2i_to_fvecs.py IN.fbin X_OUT.fvecs Y_OUT.fvecs [N=1000000]
X = rows 0 .. N-1, Y = rows N .. 2N-1 of IN.fbin (int32 rows, int32 dim, float32 data)."""
import math
import os
import struct
import sys
from array import array

src, xout, yout = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 1_000_000


def rows(f, start, count, d):
    f.seek(8 + 4 * d * start)
    for _ in range(count):
        r = array("f")
        r.frombytes(f.read(4 * d))
        yield r


with open(src, "rb") as f:
    total, d = struct.unpack("<ii", f.read(8))
    if f.seek(0, 2) < 8 + 4 * d * 2 * N:
        sys.exit(f"{src}: fewer than {2 * N} rows")
    hdr = struct.pack("<i", d + 1)
    # X: unit length, then 0
    tmp = f"{xout}.tmp{os.getpid()}"
    with open(tmp, "wb") as fo:
        for r in rows(f, 0, N, d):
            nrm = math.sqrt(math.fsum(v * v for v in r))
            out = array("f", [v / nrm for v in r] if nrm > 0 else r)
            out.append(0.0)
            fo.write(hdr); fo.write(out.tobytes())
    os.replace(tmp, xout)
    # Y: M^2 = max squared norm, then the extra coordinate
    n2 = array("d", (math.fsum(v * v for v in r) for r in rows(f, N, N, d)))
    M2 = max(n2)
    tmp = f"{yout}.tmp{os.getpid()}"
    with open(tmp, "wb") as fo:
        for i, r in enumerate(rows(f, N, N, d)):
            r.append(math.sqrt(max(0.0, M2 - n2[i])))
            fo.write(hdr); fo.write(r.tobytes())
    os.replace(tmp, yout)
print(f"X {N} x {d + 1} -> {xout} (unit length, 0 appended); Y {N} x {d + 1} -> {yout} "
      f"(sqrt(M^2 - |y|^2) appended, M = {math.sqrt(M2):.6f})")
