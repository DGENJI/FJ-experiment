# Filtered join experiments (VecBench label datasets; DEEP, YFCC and Text-to-Image X ⋈ Y; GloVe angular and SIFT with uniform labels)

Datasets 1–3 are self-joins: X is joined with itself (Y = X). For every x, the task is to find
the k nearest y ≠ x whose label passes the filter. The labels are VecBench's `equal` attribute,
500 values drawn from Zipf(s = 1.2), so the selectivity varies from probe to probe.

Dataset 4 (DEEP) is a join of two different sets: X and Y are two disjoint 1M slices of
DEEP10M, each with its own uniform labels (C = 5, 10, 20; dataset 9 runs only C = 20, for
servers that already ran the earlier C = 5, 10, 15). For every x in X, the task is to find
the k nearest y in Y with label(y) = label(x).

```bash
./run.sh 1      # SIFT1M     1,000,000 x 128
./run.sh 2      # GIST1M     1,000,000 x 960
./run.sh 3      # GloVe1.2M  1,193,514 x 200
./run.sh 4      # DEEP       X ⋈ Y, 1,000,000 x 96 each (rows 0–1M and 1M–2M of DEEP10M), C = 5, 10, 20
./run.sh 5      # YFCC       X ⋈ Y, 1,000,000 x 192 each (rows 0–1M and 1M–2M of YFCC-10M), numeric attribute, a(x) < a(y)
./run.sh 6      # YFCC       the same, a(x) > a(y)
./run.sh 7      # GloVe1.2M  ANGULAR: unit-length vectors, uniform labels C = 5, 10, 20, self-join
./run.sh 8      # SIFT1M     uniform labels C = 5, 10, 20, self-join (the local SIFT1M study, exactly)
./run.sh 9      # DEEP       X ⋈ Y, only the label set C = 20
./run.sh 10     # YFCC       X ⋈ Y, filter |a(y) − a(x)| < c, c = 0.3 and 0.5
./run.sh 11     # T2I        X ⋈ Y, 1,000,000 x 200 each (rows 0–1M and 1M–2M of Text-to-Image-10M), inner product, C = 5, 10, 20
./run.sh 12a    # GloVe1.2M  ANGULAR with VecBench's labels, self-join, part 1 (VBASE + SimJoin); 12b: the rest
./run.sh 13     # GloVe      10,000 probes ⋈ GloVe1.2M (raw, L2), VecBench labels (the exploration study's subset)
./run.sh 14     # GloVe      the same 10,000 probes ⋈ GloVe1.2M angular
./run.sh e1     # extra: FJoin with top-result seeds, k = 100, on 7 and 1
./run.sh e2     # extra: the same on 8, 4, 11, 10, 5, 2
./run.sh a1     # extra: the ablation (tree x seeds, 2 x 2, NSG) on 3 (GloVe, VecBench labels)
./run.sh a2     # extra: the same ablation on 12 (GloVe angular, VecBench labels)
./run.sh g1     # extra: ablation 2 x 2 on HNSW and NSG, all-ancestor seeds, on 7 C = 10
./run.sh g2     # extra: the same on 7 C = 20
./run.sh g3     # extra: the NSG ablation on 12 again (all-ancestor seeds)
./run.sh g4     # extra: datasets 13 and 14 (every method + the ablation cells)
```

The extra runs are described in *Extra runs* below (g1–g4: *Ablation with all-ancestor seeds*).

Datasets 5 and 6 (YFCC) join two different sets with a **numeric** attribute instead of a label;
see *YFCC: numeric attribute* below.

Dataset 10 uses YFCC's numeric attribute with the filter |a(y) − a(x)| < c; dataset 11 is a
two-set join with inner-product distance; see the sections below.

Datasets 7 and 8 are self-joins with the uniform labels of the SIFT1M / GloVe1.2M study
(C = 5, 10, 20, one complete experiment per C); see *GloVe angular and SIFT uniform* below.

Dataset 12 is dataset 3 on angular GloVe (dataset 7's unit-length vectors) with dataset 3's
VecBench labels, split into 12a and 12b for two servers, with its ablation as a2; see
*GloVe angular, VecBench labels* below.

One command per dataset does everything: build, fetch and verify the vectors, prepare,
run all searches. Re-running the same command resumes where it stopped: vectors, prepared data
and result rows that already exist are kept (see *Updating*). Results go to
`results/<dataset>/`; intermediate data goes to `work/<dataset>/`. DEEP is three complete
experiments, one per label set: `results/deep/C5/`, `C10/`, `C15/` (and `work/deep/C<c>/`);
7, 8 and 11 likewise: `results/glove_angular/C5/`, `C10/`, `C20/`, `results/sift_uniform/C<c>/`,
`results/t2i/C<c>/`; 9 adds `results/deep/C20/`; 10 writes `results/yfcc_near/c0.3/` and `c0.5/`.

## Requirements

- Linux, g++ with C++17 and OpenMP, an x86-64 CPU with AVX2 (everything is compiled with
  `-march=native`).
- A BLAS that exports `cblas_sgemm`, used for the ground truth only: OpenBLAS
  (`apt install libopenblas-dev`), MKL or BLIS. It is detected automatically; `make info`
  shows which one was found.
- Optional: Boost and tcmalloc. GitHub NSG uses them when present, as its CMake build does.
  Without Boost, a minimal `dynamic_bitset` stand-in is used; it gives a byte-identical NSG graph.
- `curl`, `tar`, and `python3` (numpy only for converting GloVe).

The vectors are not in this repository because they are too large (0.5–3.8 GB each).
`scripts/get_data.sh`, called by `run.sh`, downloads them from the original sources and
checks their md5 against the exact files these experiments were designed on:

| # | dataset | source | md5 of base .fvecs |
|---|---|---|---|
| 1 | SIFT | `ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz` | `469e2c5345fa5c655db16305970e0b42` |
| 2 | GIST | `ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz` | `b77185fcf47fde607da6343d435165d8` |
| 3 | GloVe | `http://downloads.cs.stanford.edu/nlp/data/glove.twitter.27B.zip`, 200-d file → fvecs (zip md5 `2d4ef08e896a46cd1bacedd0be5d0e75`) | `7cca61133aad78c43aa92d9990c16c72` |
| 7 | GloVe angular | dataset 3's file with every vector scaled to unit length (`scripts/normalize_fvecs.py`, pure Python, deterministic; reuses `data/vectors/glove1.2m_base.fvecs` when dataset 3 ran on that server) | `10965b0404f91c005d1129a7303c0602` |
| 8 | SIFT uniform | dataset 1's file (shared) | `469e2c5345fa5c655db16305970e0b42` |
| 12 (12a, 12b) | GloVe angular, VecBench labels | dataset 7's file (shared) | `10965b0404f91c005d1129a7303c0602` |
| 13, 14 | GloVe 10k probes | Y = dataset 3's (13) or 7's (14) file; X = its 10,000 rows listed in `data/attr/glove_sub_rows.ivecs` (`scripts/take_rows.py`) | X 13 `f392a0e71a93d1897ef6f19269b67f78`, X 14 `bab9e991977bf6df2e771d83be7b5c78`; Y as 3 / 7 |
| `<n>s` | 10k × 1M version of `<n>` | Y = `<n>`'s file(s); X = 10,000 rows of `<n>`'s X listed in `data/attr/rows10k_1m.ivecs` (GloVe: `glove_sub_rows.ivecs`), cut by `scripts/take_rows.py` | X: SIFT `1967c86d…`, GIST `61a45209…`, GloVe angular `bab9e991…`, DEEP `7dc1765c…`, T2I `655992c6…`, YFCC `aeaacd47…` (full md5s in `scripts/datasets.sh`) |
| 11 | T2I | first 2,000,000 rows of `https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.10M.fbin` (200-d, inner product; HTTP range request, 1.6 GB; md5 of that part `7e9f2bfb28b532b969ab7d04f50fe1a4`), split into X and Y like DEEP, converted by `scripts/t2i_to_fvecs.py` (see below) → two 201-d fvecs | X `6a0e62b84c87c500a83a7c1afdb22ac6`, Y `c3154559ada0f3ca16367e74d2b2c7c5` |
| 10 | YFCC | the files of datasets 5 and 6 | as 5, 6 |
| 5, 6 | YFCC | first 2,000,000 rows of Big-ANN `https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/base.10M.u8bin` (192-d uint8 CLIP; HTTP range request, 384 MB; md5 of that part `e2cc256c03563b769ea4d712f41864ad`), split into X and Y like DEEP → two float32 fvecs | X `88dba620d0da7926b00bb9d52c225da4`, Y `80036c5b694ebab33f43e352b97ed668` |
| 4 | DEEP | first 2,000,000 rows of `https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.10M.fbin` (HTTP range request, 768 MB; md5 of that part `de06aa0e8506d696b07eb6d5fa943e0d`), split into X = rows 0–999,999 and Y = rows 1,000,000–1,999,999 → two fvecs | X `c92533883bdb0a52b54272b23806bae5`, Y `d142e551372088030eec0c4611273e1b` |

If a server already has the file, set `DATA_SRC=/dir` (or `user@host:/dir`) and it is copied
instead of downloaded. The attributes are in the repository, in `data/attr/<dataset>.ivecs`
(int32 count, then one int32 label per row). They are VecBench's own columns, unchanged:
SIFT and GIST share the same column, and all 500 labels occur in each dataset.
DEEP instead has uniform labels, as in the SIFT1M / GloVe1.2M study, drawn separately for X
and Y: for C = 5, 10, 20 (and the earlier 15), every row gets a label drawn uniformly from 1..C
(`scripts/gen_labels.py`, numpy `default_rng(SEED_BASE + C)`, X: SEED_BASE = 20261217,
Y: 20262217), so the eq selectivity is about 1/C for every probe. The files are
`data/attr/deep_x_C<c>.ivecs` and `deep_y_C<c>.ivecs`; their md5 values are in
`scripts/datasets.sh`. Every step that uses labels runs per label set; DEEP's φ is C.

**GloVe angular and SIFT uniform (datasets 7, 8).** Both repeat the SIFT1M / GloVe1.2M
uniform-label study on the servers, so that every dataset runs with the same code and setting.

- Labels: the study's exact files, `data/attr/glove_u_C<c>.ivecs` (1,193,514 rows) and
  `sift_u_C<c>.ivecs` (1,000,000 rows), C = 5, 10, 20: `scripts/gen_labels.py` with the default
  seed (SIFT's C = 5 and 10 are byte-identical to DEEP's `deep_x_C5` / `deep_x_C10`). φ = C.
- GloVe angular: every vector is divided by its length. On unit vectors, squared L2 ranks
  neighbours exactly like cosine distance (|x − y|² = 2 − 2 cos(x, y)), so all code keeps using L2.
  Raw GloVe (dataset 3) has lengths from 0.03 to 16.6, which leaves NSG's pruning with very few
  edges and a few huge hubs.
- Grid: as below, except VBASE at k = 100, which runs all five ef (100, 150, 200, 300, 500), as in
  the study. `vbase_tc1` is the study's minimum-latency VBASE point.
- Difference from the study's own runs: the y0 rule below (the study let Kruskal pick y0's
  children). With uniform labels every candidate has the same selectivity, so y0's forced
  children are simply its 10 nearest points; it changes about 10 of the 1M tree edges.

**YFCC with |a(y) − a(x)| < c (dataset 10).** The same X, Y and values as datasets 5 and 6, but
the join condition is |a(y) − a(x)| < c (filter `near<c>`, compared in float), for c = 0.3 and
c = 0.5: one complete experiment each (`results/yfcc_near/c0.3/`, `c0.5/`; dataset names
`yfcc_near_c0.3`, `yfcc_near_c0.5`). The trees use the same c as "similar", so the reuse methods
run once (`hnsw_reuse_c0.3`, `nsg_reuse_c0.3`). Selectivity on the 1M sets: c = 0.3 averages 20%
(median 22%, 4% of probes below 1%), c = 0.5 averages 32% (median 36%). y0's forced children
have the highest |{y : |a(y) − a(r)| < c}|. The original ACORN-1 gets one filter row that slides
over the y sorted by value: the passing y are one contiguous run that only moves right as a(x)
grows, so at most 2n updates over the whole join, inside the timed loop.

**Text-to-Image (dataset 11).** X and Y are rows 0–999,999 and 1,000,000–1,999,999 of Yandex
Text-to-Image-10M (200-d image embeddings), with DEEP's uniform label files (C = 5, 10, 20; labels
do not depend on the vectors). Distance is the inner product (larger = nearer). It is reduced
exactly to squared L2, so every program keeps using L2 unchanged:

- probes x' = (x / |x|, 0): scaling a probe does not change its inner-product ranking;
- data y' = (y, √(M² − |y|²)) with M = max |y| over Y (0.993), so every |y'| = M;
- then |x' − y'|² = 1 + M² − 2⟨x, y⟩ / |x|: the nearest in L2 are exactly the largest inner products.

The join trees over X therefore use the angle between probes, which is what decides whether two
probes share inner-product neighbours. On a check of 500 probes, the ground truth equals the exact
inner-product top-100 computed from the original vectors (no differences).

**DEEP as a two-set join.** X holds the probes and Y the data. The search structures are built
over Y: HNSW, NSG (from Y's exact 100-NN graph) and the ACORN-1 index. The join trees are built
over X:

- φ-MST: a separate HNSW insertion pass over X. Only its φ-MST is kept, not the graph.
- φ-AMST: X's exact 100-NN graph.
- SimJoin's Kruskal tree: the edges of X's own NSG (`index/nsg_x.nsg`, built from X's exact
  100-NN graph).

y0 is a Y point: the entry point of the Y HNSW, or the navigating node of the Y NSG. Its
"results", which y0's children start from, are its ANNS on that Y graph. Its forced children
are chosen among its exact 100 nearest X points, with selectivity counted on Y's labels. The
ground truth is X → Y, and no pair is excluded, since X and Y are disjoint.

**YFCC: numeric attribute (datasets 5, 6).** X and Y are rows 0–999,999 and 1,000,000–1,999,999
of YFCC-10M. Every row has one float value a: VecBench's `range` column (LogNormal(0, 1), from
0.005 to 291, median 1), rows 0–1M for X and 1M–2M for Y (`data/attr/yfcc_{x,y}_range.f32`:
int32 count, then one float32 per row). The join condition is a(x) < a(y) for dataset 5 (filter
`lt`) and a(x) > a(y) for dataset 6 (filter `gt`); the average selectivity is 50% for both, and a
probe's selectivity is the fraction of Y above (below) its own value, anywhere from 0 to 1.

Two values are **similar** if |a − b| < c. Similarity takes the place of "same label" wherever
the method uses labels, and everything else is as for DEEP:

- φ-MST: among the first φ candidates, the nearest one with a similar value, else the nearest
  candidate;
- φ-AMST: if one of v's first φ kNN neighbours has a similar value, v's edges to neighbours
  whose value is not similar are dropped;
- y0's forced children: the highest selectivity, lt |{y : a(y) > a(r)}| / n, gt |{y : a(y) < a(r)}| / n.

φ = all candidates (the values are continuous, so the analogue of "the number of labels" exceeds
both lists). c = 0.1 and 0.2 (env `SIM_C`). The c values are not separate experiments: only
the trees depend on c, so the reuse methods run once per c, as `hnsw_reuse_c0.1`,
`hnsw_reuse_c0.2`, `nsg_reuse_c0.1`, `nsg_reuse_c0.2`, and every other method runs once.
That makes 101 units per dataset. The original ACORN-1 gets its filter as one byte per data
point: the probes run in increasing a(x), and that one filter row is updated incrementally inside
the timed loop (n updates over the whole join; ACORN-1 keeps no state between queries, so the order
does not change its results).

## Experiment setting

The methods are the ones of the SIFT1M / GloVe1.2M uniform-label study; the labels and the
y0 rule described below differ.

| setting | value |
|---|---|
| filter | `eq`: label(y) = label(x). Self-pairs are excluded everywhere. (`neq` is no longer run; `FILTERS=eq,neq` turns it back on.) |
| k | 10, 100 |
| ef / L | k = 10: 10, 20, 40, 80, 160; k = 100: 100, 150, 200, 300, 500 |
| post-filtering (1, 2, 3) | also ef = 320, 640 (k = 10) and 1000, 2000 (k = 100): its recall is about ef × selectivity / k |
| VBASE | default term_cond = 50 at every ef for k = 10, and ef = 100 and 150 for k = 100 (larger ones take most of the run; 7, 8: all five); plus its minimum-latency setting, term_cond = 1 at ef = k |
| φ | the number of labels: 500 (DEEP, 7, 8: C; YFCC: all candidates) |
| HNSW | M = 32, efC = 200, built single-threaded in row order |
| NSG | GitHub ZJULearning/nsg, unmodified, L = 40, R = 50, C = 500, built from the exact 100-NN graph |
| ACORN-1 | faiss `IndexACORNFlat` from github.com/guestrin-lab/ACORN, unmodified, M = 32, γ = 1, M_β = 64 |
| search | single-threaded, one probe at a time, every distance counted |

| # | method (CSV name) | what it does |
|---|---|---|
| 1 | `hnsw_post` | HNSW descent + beam(ef), unfiltered; keep the first k passers |
| 2 | `nsg_post` | GitHub NSG search (L = ef, its own init); keep the first k passers |
| 3 | `nsg_simjoin_post` | SimJoin on NSG: start from the parent's results only, unfiltered; keep the first k passers |
| 4 | `faiss_acorn1` | the original ACORN-1: its own graph and its own search |
| 5 | `hnsw_reuse` | reuse + combo + two-hop on HNSW level 0, φ-MST order |
| 6 | `nsg_reuse` | reuse + combo + two-hop on NSG, φ-AMST order |
| 7 | `vbase`, `vbase_tc1` | VBASE (relaxed monotonicity) on HNSW, one method and one curve: `vbase` rows use the default term_cond = 50, `vbase_tc1` rows are the same search with term_cond = 1, its minimum latency |
| 8 | `hnsw_reuse_top`, `nsg_reuse_top` | FJoin with top-result seeds: as 5 and 6, but each ancestor gives only its first 10 results (extra runs e1, e2; dropped: slower at equal recall) |
| – | `<g>_kruskal_parent`, `<g>_phi_parent`, `<g>_kruskal_multi` (g = `hnsw`, `nsg`) | ablation cells with all-ancestor seeds; the fourth cell is 5 / 6 (extra runs g1, g2) |
| – | `nsg_kruskal_top` | ablation cell with top-result seeds (extra runs a1, a2; dropped) |

**Reuse + combo (5, 6).** Probes run in BFS order of the tree. There is no descent and no fresh
init: the two-hop search starts on the bottom layer from the union of three result sets:

- the parent's results (when the parent is y0, y0's ANNS results, first k);
- the grandparent's results (skipped when the grandparent is y0);
- the results of the parent's children that have already run.

A probe with none of these falls back to the fresh ACORN-1 query (counted in `fresh_fallback`).

**SimJoin (3).** The tree is a plain Kruskal MST over the edges of X's NSG (SimJoin builds its MST
from the proximity graph) plus an edge from every point to y0 (the NSG navigating node); labels are not used, and the y0 rule below does not apply.
Children of y0, and of parents without results, run `nsg_post` (counted in `fresh_fallback`).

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
results/<dataset>/            DEEP: results/deep/C<c>/ per label set (dataset name deep_C<c>); YFCC: results/yfcc_lt/, results/yfcc_gt/;
                              7: results/glove_angular/C<c>/ (glove_ang_C<c>); 8: results/sift_uniform/C<c>/ (sift_C<c>);
                              10: results/yfcc_near/c<c>/ (yfcc_near_c<c>); 11: results/t2i/C<c>/ (t2i_C<c>)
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
| `fresh_fallback` | probes that fell back to the fresh ACORN-1 query (reuse methods and SimJoin) |
| `violations` | returned ids that fail the filter (always 0; ACORN-1: ids it returned that fail the filter, dropped before the evaluation) |
| `probes` | number of probes |

## Running

Each dataset runs as many search processes in parallel as `JOBS` allows (default 4):

```bash
JOBS=16 ./run.sh 2      # GIST with 16 concurrent search processes
```

The grid has 81 units (one method, k and ef each; 84 for datasets 7 and 8). Units are independent, the reuse methods
included, because every run starts from empty results. Each unit runs as its own
single-threaded process, roughly most expensive first. `JOBS` is capped at the number of cores
and so that the processes fit in 90% of RAM; the effective value is printed and written to
`env.txt` (one block per start).

DEEP (`./run.sh 4`), 7, 8, 10 and 11 run their label sets (or c values) at the same time; their 3 × 81 units (7, 8: 3 × 84) share one
pool of `JOBS` processes. That pool counts all of your `sj_run` / `sj_acorn` processes on the
machine, so searches of another dataset running there take slots from it too.

To survive a closed terminal, start it detached: `nohup ./run.sh 1 > /dev/null 2>&1 &`, or use `tmux`.

```bash
tail -f results/sift/logs/run.log                                   # progress
grep "already done" results/sift/logs/run.log | tail -n 1           # units kept / to run
awk 'FNR == 2' results/sift/raw/eq_*.csv | wc -l                    # rows on disk
pkill -f run.sh; pkill -f experiments.sh; pkill "sj_(run|acorn)"    # stop everything
```

### GloVe angular, VecBench labels (12a, 12b, a2)

Three servers, one command each (any order; each prepares its own copy of the data, about 2–3 h):

```bash
JOBS=16 nohup ./run.sh 12a > /dev/null 2>&1 &    # VBASE (term_cond 50 and 1) + SimJoin
JOBS=16 nohup ./run.sh 12b > /dev/null 2>&1 &    # ACORN-1, both post-filters, FJoin (all-results seeds)
nohup ./run.sh a2 > /dev/null 2>&1 &             # the ablation on NSG (JOBS 16 by default)
tail -f results/glove_ang_vb/logs/run.log
```

VecBench's README lists GloVe as cosine, while its configuration files index it with L2; dataset
3 follows the configuration files, dataset 12 the cosine reading (vectors scaled to unit length,
so squared L2 ranks exactly like cosine). Labels, grid and phi are dataset 3's, k = 10 and 100.
`./run.sh 12` would run 12a and 12b together. Estimates from dataset 3's search times: 12a about
490 single-thread hours, bounded by its longest search (VBASE k = 10 ef = 160, about 54 h), so
about 2.3 days; 12b about 260 h, longest search about 31 h, so about 1.3 days; a2 (NSG only, from
a1's times) about 160 h, longest about 13 h, so about half a day; after a restart only the two
Kruskal cells run again, about 85 h, still bounded by the longest search. All write to `results/glove_ang_vb/raw/` on their server.

### Extra runs (e1, e2, a1)

Each runs one command for several datasets; start it detached like the others:

```bash
nohup ./run.sh e1 > /dev/null 2>&1 &      # or e2, a1
tail -f results/extra_e1.log              # which dataset / wave it is on
tail -n 4 results/*/logs/run.log results/*/*/logs/run.log 2>/dev/null   # per-dataset progress
```

- **e1, e2: FJoin with top-result seeds** (`hnsw_reuse_top`, `nsg_reuse_top`). The seeds are the
  same multi-ancestor set as `hnsw_reuse` / `nsg_reuse` (parent, grandparent, earlier siblings),
  but each ancestor gives only its first 10 results, nearest first (`SEED_TOP`), instead of all k.
  The two-hop search expands from there, so no extra expansion is needed. Only k = 100 runs: at
  k = 10 the first 10 results are all of them, so the method equals `hnsw_reuse` / `nsg_reuse`,
  which the earlier runs already have. e1: datasets 7 and 1; e2: 8, 4, 11, 10, 5 (c = 0.2) and 2.
- **a1: the ablation**, k = 10 and 100, on dataset 3 only (GloVe1.2M, VecBench labels). NSG only,
  since SimJoin builds its MST from NSG: order tree {SimJoin's Kruskal MST over the NSG's edges,
  φ-AMST} × seeds {the parent's results, multi-ancestor top results}, all with the same two-hop
  search. All four cells run on the same machine: `nsg_kruskal_parent` (SimJoin's tree and
  seeds), `nsg_phi_parent`, `nsg_kruskal_top` and `nsg_reuse_top` (FJoin (NSG)). a2 is the same on
  dataset 12. Kruskal cells from before 2026-12-30 used a tree over the exact 100-NN graph; a1/a2
  move them once to `results/<dataset>/raw_kruskal_knn/` and run them again.

Every dataset is prepared first, one at a time with all threads (nothing is redone where
`work/<dataset>` is complete). e1 and e2 then time the offline cost of one label set per dataset
with nothing else running (`scripts/offline.sh`; e1: 7 C10; e2: 8 C10, 4 C10, 11 C10, 10 c0.3, 2):
the NSG build from the exact 100-NN graph (all threads), a pure HNSW build over X and an HNSW
build over X with the φ-MST taken from the insertion candidates (single thread each), the φ-AMST
and SimJoin trees, and the file sizes, written to `results/<dataset>/[<set>/]offline.txt`.
Only then do the searches start, all datasets of a wave sharing
one pool of `JOBS` processes (default 16 here), so no preparation runs while searches are timed.
Results go to the usual folders
(`results/<dataset>/raw/`); the merged `selfjoin_<name>.csv` of a dataset then holds only the
methods of the last run, so take results from `raw/`.

### Ablation with all-ancestor seeds (g1–g4)

Four servers, one command each (one dataset per server, so every 2 x 2 is timed on one machine):

```bash
nohup ./run.sh g1 > /dev/null 2>&1 &      # on the others: g2, g3, g4
tail -f results/extra_g1.log
```

The ablation crosses the order tree {SimJoin's Kruskal MST over the graph's own edges (+ y0
edges), φ-tree (φ-MST on HNSW, φ-AMST on NSG)} with the seeds {the parent's results only,
multi-ancestor: all results of the parent, the grandparent and the earlier siblings}. Every cell
uses the same two-hop search; φ-tree + multi-ancestor is FJoin itself (`hnsw_reuse`,
`nsg_reuse`), run again on the same machine so all four cells are timed alike. k = 10 and 100.

- **g1**: dataset 7 (GloVe angular, uniform labels), C = 10 only, HNSW and NSG, 8 cells →
  `results/glove_angular_abl/C10/`.
- **g2**: dataset 7, C = 20 only, 8 cells → `results/glove_angular_abl/C20/`.
- **g3**: dataset 12 (GloVe angular, VecBench labels), NSG only, 4 cells → `results/glove_ang_vb_abl/`.
- **g4**: datasets 13 and 14 (GloVe 10,000 probes ⋈ GloVe1.2M with VecBench's labels, raw L2 and
  angular): every method of the paper plus the other six ablation cells, ef at k = 100 up to
  1000 → `results/glove_sub/`, `results/glove_ang_sub/`.

Datasets 13 and 14 are the setting in which the exploration study saw the attribute-aware tree
help: X = 10,000 rows of GloVe1.2M sampled uniformly without replacement (seed 12345), each
keeping its own VecBench label, joined with all of GloVe1.2M; a probe's own row is in Y and counts
in both the ground truth and the search. The trees are over X (X's own HNSW, NSG and 100-NN
graph), the search graphs over Y; SimJoin's HNSW tree is Kruskal over the level-0 edges of X's own
HNSW, kept as `work/<dataset>/index/hnsw_x_M32_efc200.bin`.

`ONLY=C10` / `ONLY=C20` (one label set) and `RES_TAG=abl` (results into `results/<dataset>_abl/`,
apart from earlier runs of the dataset) are set by `scripts/extra.sh`; they work for any
`./run.sh <n>`. Estimates from the earlier GloVe angular runs (JOBS = 16): g1 and g2 about
190 single-thread hours each, bounded by the longest search (HNSW, k = 100, ef = 500, about 9.5 h),
so about 12 h plus 2–3 h of preparation; g3 about 72 h, longest search about 7 h, so about 10 h
with preparation; g4 about 15 h of searches per dataset (10,000 probes) plus two preparations of
GloVe1.2M as Y, so about 8–10 h.

### The full ablation: every case, 1M × 1M and 10k × 1M (f1, f2)

Two servers, one command each:

```bash
nohup ./run.sh f1 > /dev/null 2>&1 &      # on the other: f2
tail -f results/extra_f1.log
```

The same 8 cells as g1/g2 (HNSW and NSG × {SimJoin MST, φ-tree} × {parent, all ancestors}),
k = 10 and 100, on every case that g1–g4 did not cover, each as the 1M × 1M join and as its
10k × 1M version:

- **f1**: 2 (GIST, VecBench), 4 (DEEP, C = 5, 10, 20), 10 (YFCC near, c = 0.3, 0.5),
  12 (GloVe angular VecBench, HNSW cells only; its NSG cells are g3), 1 (SIFT, VecBench);
  then 2s, 4s, 10s, 1s.
- **f2**: 11 (T2I, C = 5, 10, 20), 8 (SIFT, C = 5, 10, 20), 5 (YFCC a(x) < a(y), c = 0.2),
  7 (GloVe angular, C = 5; C = 10 and 20 are g1, g2); then 11s, 8s, 5s, 7s (C = 5, 10, 20).

`./run.sh <n>s` is the 10k × 1M version of dataset `<n>`: X = 10,000 rows of `<n>`'s probes
(`data/attr/rows10k_1m.ivecs`, sampled uniformly without replacement with seed 12345, sorted;
GloVe: `glove_sub_rows.ivecs`, the rows of 13 and 14), each keeping its own label or attribute
(`data/attr/sub10k/`, made by `scripts/take_labels.py`, md5s in `data/attr/sub10k/md5.txt`),
joined with all of `<n>`'s Y. For self-join datasets Y is all of the vectors, so X ⊂ Y and a
probe's own row counts, as in 13 and 14. 12s would be dataset 14 (done in g4). The X file is cut
on the server (`scripts/take_rows.py`) and md5-checked.

1M runs write to `results/<dataset>_abl/...`, 10k × 1M runs to `results/<dataset>_10k/...`
(CSV names `<name>_10k`). Each dataset's 1M and 10k runs are on the same server: the 10k run
hard-links Y's NSG from the 1M run of the same vectors (`YSHARE`, see `scripts/prepare.sh`) instead
of recomputing Y's 100-NN graph. No ACORN-1 index is built (`NO_ACORN=1`).

Estimate (JOBS = 16, from FJoin's search time in the earlier runs × 4 cells): f1 about 700 and
f2 about 750 single-thread hours of searches, so about 45 h each, plus several hours of
preparation (every dataset is prepared first). The 10k × 1M searches add about 1% of that.

### Updating a server that already has results

```bash
pkill -f run.sh; pkill -f experiments.sh; pkill "sj_(run|acorn)"    # stop the old version
git pull
./run.sh 1                                                          # same command as before
```

Kept and not repeated: the downloaded vectors (md5 check only), the ground truth, HNSW, NSG and
trees, and every `eq` row of the current methods in `raw/`. Only the new parts run: the Kruskal
tree, the ACORN-1 index, and the missing units. `neq` rows and rows of methods that were dropped
(`hnsw_acorn`, `nsg_acorn`: our own ACORN-1 ports) stay in `raw/` but are left out of the merged CSV.

Latency caveat: versions up to 9d3519f ran only one search at a time, whatever `JOBS` said
(`jobs_effective=1` in `env.txt`). Rows from such a run were timed on a nearly idle machine, so
their latency is not directly comparable with rows timed at a higher `JOBS`. Recall and distance
computations are not affected. For strictly comparable latency, delete those files from `raw/`
(they are then run again).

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
| `POST_K10`, `POST_K100` | `320,640`, `1000,2000` | extra ef of the post-filtering methods |
| `VBASE_K100` | `100,150` | VBASE's ef at k = 100 |
| `FILTERS`, `METHODS` | `eq`, all of the above | subset to run |

Rough resources per dataset for a full run of the current grid (search times are estimates scaled
from SIFT1M runs with uniform labels on an i9-13900KF; an update that keeps old rows needs less):

| dataset | disk (`work/` + vectors) | RAM, preparation | RAM per search process | search CPU time | wall time, JOBS = 4 |
|---|---|---|---|---|---|
| SIFT | ~4 GB | ~6 GB | ~3 GB | ~35 h | ~9 h |
| GIST | ~14 GB | ~16 GB | ~10 GB | ~200 h | ~2 days |
| GloVe | ~6 GB | ~8 GB | ~4 GB | ~100 h | ~1 day |

Wall time with more processes is roughly the CPU time divided by `JOBS`, until the most
expensive single unit dominates. Preparation adds about 0.5 h (SIFT), 3 h (GIST) and 1 h
(GloVe), most of it the single-threaded HNSW build. RAM scales with `JOBS`; at 4 processes
GIST needs about 40 GB.

To restart a dataset from scratch, delete `work/<dataset>` and `results/<dataset>`.

## Layout

```
run.sh                  ./run.sh 1|2|3|4|5|6  (4: DEEP X ⋈ Y; 5, 6: YFCC X ⋈ Y, a(x) < a(y) / a(x) > a(y))
scripts/datasets.sh     dataset table (files, sizes, md5)
scripts/get_data.sh     download + md5 check
scripts/glove_to_fvecs.py
scripts/fbin_to_fvecs.py  DEEP / YFCC: rows of an .fbin / .u8bin file -> float32 fvecs (standard library only)
scripts/gen_labels.py   DEEP uniform labels for X and Y (already in data/attr; kept for reference)
scripts/prepare.sh      ground truth, HNSW + φ-MST, NSG, φ-AMST (+ y0), Kruskal tree, ACORN-1 index
scripts/experiments.sh  the search grid: 81 independent units, JOBS processes at a time
src/sj_common.h         tree format, Kruskal (with forced y0 children), NSG loader + search port, NSG two-hop
src/sj_gt.cpp           exact ground truth (knn100, eq, neq) + NSG input graph
src/sj_build.cpp        stage hnsw: HNSW + φ-MST + y0; stage nsg: φ-AMST + y0; stage kruskal: SimJoin trees (NSG / HNSW level-0 edges)
src/sj_run.cpp          all methods except ACORN-1
src/sj_acorn.cpp        the original ACORN-1: index build + search
third_party/hnswlib     hnswlib (Apache-2.0), unmodified
third_party/demos       ACORN-repo demo headers: ACORN-1/two-hop search, φ-MST construction, VBASE port
third_party/faiss       the 15 faiss sources ACORN-1 needs, from guestrin-lab/ACORN (MIT), unmodified
third_party/nsg         GitHub ZJULearning/nsg (MIT), unmodified; boost stand-in in third_party/compat
data/attr               VecBench label columns; deep_{x,y}_C<c>.ivecs: DEEP uniform labels;
                        yfcc_{x,y}_range.f32: YFCC numeric values (VecBench range column)
```
