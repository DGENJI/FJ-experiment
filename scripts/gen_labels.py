#!/usr/bin/env python3
"""Uniform labels, as in the SIFT1M / GloVe1.2M uniform-label study; used for DEEP.

For each C in the list, every base vector gets one label drawn uniformly from
{1..C} (numpy default_rng(SEED_BASE + C)), so

    equal filter      y.label == x.label   selectivity ~ 1/C
    not-equal filter  y.label != x.label   selectivity ~ 1 - 1/C

Output format = one int32 count header followed by `count` int32 labels
(the "single ivec" attribute format read by bench::read_attributes).

  python3 gen_labels.py OUT_DIR [N=1000000] [C ...=2 5 10 20]
SEED_BASE (env, default 20261217) selects the random stream.
DEEP X ⋈ Y (the files in data/attr):
  X: python3 gen_labels.py DIR 1000000 5 10 15                     -> deep_x_C<c>.ivecs
  Y: SEED_BASE=20262217 python3 gen_labels.py DIR 1000000 5 10 15  -> deep_y_C<c>.ivecs
"""
import os
import sys

import numpy as np

SEED_BASE = int(os.environ.get("SEED_BASE", 20261217))


def main():
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
    cs = [int(c) for c in sys.argv[3:]] or [2, 5, 10, 20]
    os.makedirs(out, exist_ok=True)
    for c in cs:
        lab = np.random.default_rng(SEED_BASE + c).integers(1, c + 1, size=n, dtype=np.int32)
        p = os.path.join(out, f"labels_C{c}.ivecs")
        with open(p, "wb") as f:
            np.array([n], dtype=np.int32).tofile(f)
            lab.tofile(f)
        cnt = np.bincount(lab, minlength=c + 1)[1:]
        print(f"C={c:2d}  seed={SEED_BASE + c}  -> {p}   class sizes min {cnt.min()} max {cnt.max()} "
              f"(eq sel {cnt.min() / n:.4f}..{cnt.max() / n:.4f})")


if __name__ == "__main__":
    main()
