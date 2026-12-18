# Filtered self-join experiments (VecBench label datasets)

Each dataset X is joined with itself (Y = X). For every x, the task is to find the k nearest
y ≠ x whose label passes the filter. The labels are VecBench's `equal` attribute, 500 values
drawn from Zipf(s = 1.2), so the selectivity varies from probe to probe.

```bash
./run.sh 1      # SIFT1M     1,000,000 x 128
./run.sh 2      # GIST1M     1,000,000 x 960
./run.sh 3      # GloVe1.2M  1,193,514 x 200
```

One command per dataset does everything: build, fetch and verify the vectors, prepare,
run all searches. Re-running the same command resumes where it stopped. Results go to
`results/<dataset>/`; intermediate data goes to `work/<dataset>/`.

## Requirements

- Linux, g++ with C++17 and OpenMP, an x86-64 CPU with AVX2 (everything is compiled with
  `-march=native`).
- A BLAS that exports `cblas_sgemm`, used for the ground truth only: OpenBLAS
  (`apt install libopenblas-dev`), MKL or BLIS. It is detected automatically; `make info`
  shows which one was found.
- Optional: Boost and tcmalloc. GitHub NSG uses them when present, as its CMake build does.
  Without Boost, a minimal `dynamic_bitset` stand-in is used; it gives a byte-identical NSG graph.
- `curl`, `tar`, `unzip`, and `python3` with numpy (only for converting GloVe).

The vectors are not in this repository because they are too large (0.5–3.8 GB each).
`scripts/get_data.sh`, called by `run.sh`, downloads them from the original sources and
checks their md5 against the exact files these experiments were designed on:

| # | dataset | source | md5 of base .fvecs |
|---|---|---|---|
| 1 | SIFT | `ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz` | `469e2c5345fa5c655db16305970e0b42` |
| 2 | GIST | `ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz` | `b77185fcf47fde607da6343d435165d8` |
| 3 | GloVe | `http://downloads.cs.stanford.edu/nlp/data/glove.twitter.27B.zip`, 200-d file → fvecs (zip md5 `2d4ef08e896a46cd1bacedd0be5d0e75`) | `7cca61133aad78c43aa92d9990c16c72` |

If a server already has the file, set `DATA_SRC=/dir` (or `user@host:/dir`) and it is copied
instead of downloaded. The attributes are in the repository, in `data/attr/<dataset>.ivecs`
(int32 count, then one int32 label per row). They are VecBench's own columns, unchanged:
SIFT and GIST share the same column, and all 500 labels occur in each dataset.

## Experiment setting

The setting is the same as in the SIFT1M uniform-label study, except for the labels and the
y0 rule described below.

| setting | value |
|---|---|
| filters | `eq`: label(y) = label(x); `neq`: label(y) ≠ label(x). Self-pairs are excluded everywhere. |
| k | 10, 100 |
| ef / L | k = 10: 10, 20, 40, 80, 160; k = 100: 100, 150, 200, 300, 500 |
| φ | the number of labels: 500 |
| HNSW | M = 32, efC = 200, built single-threaded in row order |
| NSG | GitHub ZJULearning/nsg, unmodified, L = 40, R = 50, C = 500, built from the exact 100-NN graph |
| search | single-threaded, one probe at a time, every distance counted |

| # | method (CSV name) | what it does |
|---|---|---|
| 1 | `hnsw_post` | HNSW descent + beam(ef), unfiltered; keep the first k passers |
| 2 | `nsg_post` | GitHub NSG search (L = ef, its own init); keep the first k passers |
| 3 | `hnsw_acorn` | ACORN-1 on HNSW: descent + two-hop filtered search (cap 2M) |
| 4 | `nsg_acorn` | ACORN-1 two-hop on NSG's lists (cap = NSG max degree), NSG's own init |
| 5 | `hnsw_reuse` | reuse + combo + two-hop on HNSW level 0, φ-MST order |
| 6 | `nsg_reuse` | reuse + combo + two-hop on NSG, φ-AMST order |
| 7 | `vbase` | VBASE (relaxed monotonicity, term_cond 50) on HNSW |

**Reuse + combo (5, 6).** Probes run in BFS order of the tree. There is no descent and no fresh
init: the two-hop search starts on the bottom layer from the union of three result sets:

- the parent's results (when the parent is y0, y0's ANNS results, first k);
- the grandparent's results (skipped when the grandparent is y0);
- the results of the parent's children that have already run.

A probe with none of these falls back to the fresh ACORN-1 query (counted in `fresh_fallback`).

**φ-MST (HNSW).** The tree is built during HNSW construction. Before each insertion, one efC
search runs over the points already inserted. Among the first φ candidates, the point connects to
the nearest one with the same label, or to the nearest candidate if none has it.

**φ-AMST (NSG).** The tree is built on the exact 100-NN graph that NSG is built from. If any of
v's first φ neighbours has v's label, all of v's edges to neighbours with a different label are
dropped; otherwise v's edges are kept. Kruskal then runs on the remaining edges (undirected,
squared L2).

With φ = 500, both candidate lists are shorter than φ, so the rule looks at all 200 HNSW
candidates and all 100 kNN neighbours. Set `PHI=<n>` to override.

**Inserting y0 (new rule for varying selectivity).** y0 is the HNSW entry point or the NSG
navigating node.

1. One ANNS for y0 runs on X: HNSW beam with ef = 200, or NSG search with L = 200. Its first
   100 results are y0's kNN.
2. Among these 100, the 10 with the highest selectivity under the filter become y0's children.
   For eq, selectivity is |{y : label(y) = label(r)}| / n; for neq, |{y : label(y) ≠ label(r)}| / n.
   Ties go to the nearer one.
3. Kruskal runs for all other nodes on the tree edges, starting from these 10 forced edges.
   No other y0 edges are added.

eq and neq therefore get separate trees, which differ only in y0's children. The chosen
children are listed in `results/<dataset>/logs/prep_trees.log` (`Y0FORCE` lines).

**Ground truth and recall.** The ground truth is exact. Candidates come from BLAS sgemm, the
best 128 per list are re-scored with hnswlib's L2Sqr (the kernel every search and the evaluation
use), and the best 100 are kept. A brute-force check on 200 random probes must match exactly
(`VERIFY ... OK` in `prep_gt.log`). Recall is tie-aware: a returned y counts if it passes the
filter and d(x, y) ≤ the exact k-th distance. `recall_id` is the plain id overlap.

## Output

```
results/<dataset>/
  selfjoin_<dataset>.csv     all rows (merged when the run finishes)
  raw/<filter>_k<k>_<method>_ef<ef>.csv   one file per unit
  logs/run.log               overall progress
  logs/prep_*.log            ground truth (VERIFY), HNSW, NSG, trees (prep_trees.log)
  logs/run_<unit>.log        per-unit search log
  env.txt                    CPU, cores, RAM, JOBS, start/finish time
```

CSV columns:

| column | meaning |
|---|---|
| `dataset`, `filter`, `k`, `method`, `ef` | the grid point |
| `recall`, `recall_id` | tie-aware recall@k; plain id overlap |
| `dist_per_query` | distance computations per probe |
| `qps`, `ms_per_query`, `seconds` | probes per second (single thread), per-probe time, total time |
| `seed_nodes`, `seeds` | combo: source nodes and unique seeds per probe (reuse methods only) |
| `fresh_fallback` | probes that fell back to the fresh ACORN-1 query (reuse methods only) |
| `violations` | returned ids that fail the filter (always 0) |
| `probes` | number of probes |

## Running

Each dataset runs as many search processes in parallel as `JOBS` allows (default 4):

```bash
JOBS=16 ./run.sh 2      # GIST with 16 concurrent search processes
```

The grid is 2 filters × 2 k × 7 methods × 5 ef = 140 units. Each unit is independent, the
reuse methods included, because every (method, ef) run starts from empty results. Each unit
runs as its own single-threaded process, most expensive first. Wall time therefore keeps
dropping as `JOBS` grows, up to about 140. `JOBS` is capped automatically at the number of
cores, and so that the processes fit in 90% of RAM; the effective value is printed and
written to `env.txt`.

Preparation also uses the machine: the ground truth and the NSG build use all cores
(`THREADS`). The HNSW + φ-MST build is single-threaded by design, because insertion order
defines the tree. It runs at the same time as the ground truth.

Each process measures its own single-thread QPS, but the measurement is taken while `JOBS`
processes share the machine. For QPS that compares across datasets, use the same `JOBS` on
every server; the SIFT uniform study used 4. Recall and distance computations do not depend
on `JOBS`.

| env | default | meaning |
|---|---|---|
| `JOBS` | 4 | concurrent search processes (capped by cores and RAM) |
| `THREADS` | `nproc` | threads for ground truth and the NSG build |
| `DATA_SRC` | – | directory (or `user@host:/dir`) that already holds the vectors |
| `PHI` | number of labels | φ override |
| `NSG_L`, `NSG_R`, `NSG_C` | 40, 50, 500 | NSG build parameters |
| `EFS_K10`, `EFS_K100` | as above | ef grids |

Rough resources per dataset, scaled from the SIFT1M uniform runs on an i9-13900KF:

| dataset | disk (`work/` + vectors) | RAM, preparation | RAM per search process | search CPU time | wall time, JOBS = 4 |
|---|---|---|---|---|---|
| SIFT | ~4 GB | ~6 GB | ~3 GB | ~50 h | ~15 h |
| GIST | ~14 GB | ~16 GB | ~10 GB | ~300 h | ~4 days |
| GloVe | ~6 GB | ~8 GB | ~4 GB | ~100 h | ~1.5 days |

Wall time with more processes is roughly the CPU time divided by `JOBS`, until the most
expensive single unit dominates. Preparation adds about 0.5 h (SIFT), 3 h (GIST) and 1 h
(GloVe), most of it the single-threaded HNSW build. RAM scales with `JOBS`; at 4 processes
GIST needs about 40 GB.

To restart a dataset from scratch, delete `work/<dataset>` and `results/<dataset>`.

## Layout

```
run.sh                  ./run.sh 1|2|3
scripts/datasets.sh     dataset table (files, sizes, md5)
scripts/get_data.sh     download + md5 check
scripts/glove_to_fvecs.py
scripts/prepare.sh      ground truth, HNSW + φ-MST, NSG, φ-AMST (+ y0)
scripts/experiments.sh  the search grid: 140 independent units, JOBS processes at a time
src/sj_common.h         tree format, Kruskal (with forced y0 children), NSG loader + search port, NSG two-hop
src/sj_gt.cpp           exact ground truth (knn100, eq, neq) + NSG input graph
src/sj_build.cpp        stage hnsw: HNSW + φ-MST + y0; stage nsg: φ-AMST + y0
src/sj_run.cpp          the 7 methods
third_party/hnswlib     hnswlib (Apache-2.0), unmodified
third_party/demos       ACORN-repo demo headers: ACORN-1/two-hop search, φ-MST construction, VBASE port
third_party/nsg         GitHub ZJULearning/nsg (MIT), unmodified; boost stand-in in third_party/compat
data/attr               VecBench label columns
```
