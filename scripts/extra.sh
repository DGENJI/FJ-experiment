#!/usr/bin/env bash
# Extra runs over several datasets, started as ./run.sh e1 | e2 | a1 | a2 | g1 | g2 | g3 | g4 | f1 | f2:
#   e1, e2  FJoin with top-result seeds (hnsw_reuse_top, nsg_reuse_top), k = 100 only (at
#           k = 10 the method equals hnsw_reuse / nsg_reuse, which other servers already ran)
#           e1: 7 (GloVe angular, C = 5, 10, 20), 1 (SIFT, VecBench labels)
#           e2: 8 (SIFT, C = 5, 10, 20), 4 (DEEP, C = 5, 10, 20), 11 (T2I, C = 5, 10, 20),
#               10 (YFCC |a(y) - a(x)| < c, c = 0.3, 0.5), 5 (YFCC a(x) < a(y), c = 0.2), 2 (GIST, VecBench)
#   a1      the ablation, k = 10 and 100, on dataset 3 only (GloVe1.2M raw, VecBench labels):
#           tree {SimJoin's Kruskal MST, phi-AMST} x seeds {parent's results, multi-ancestor top
#           results}, on NSG only (SimJoin builds its MST from NSG) -- all four cells, so the
#           2 x 2 comes from one machine: nsg_kruskal_parent, nsg_phi_parent, nsg_kruskal_top,
#           nsg_reuse_top (= FJoin (NSG)).
#   a2      the same ablation on dataset 12 (GloVe1.2M ANGULAR, VecBench labels)
#           SimJoin's tree in the ablation = Kruskal over the NSG's own edges, as in SimJoin. Kruskal cells from before that fix (tree over the
#           exact 100-NN graph) are moved once to results/<ds>/raw_kruskal_knn/ and run again.
#   (e1, e2, a1, a2 used top-result seeds; that variant is dropped. g1 and g2 use all-ancestor seeds.)
#   g1-g4   the ablation with all-ancestor seeds: tree {SimJoin's Kruskal MST over the graph's
#           own edges, phi-tree} x seeds {parent's results, multi-ancestor (all results of the
#           parent, grandparent and earlier siblings)}, two-hop search everywhere; the 4th cell
#           (phi-tree + multi-ancestor) is FJoin itself (hnsw_reuse / nsg_reuse), run again on the
#           same machine. k = 10 and 100.
#           One dataset per server, so every 2 x 2 is timed on one machine:
#           g1: 7 (GloVe angular, uniform labels) C = 10 only, HNSW and NSG (8 cells) -> results/glove_angular_abl/C10
#           g2: 7 C = 20 only, HNSW and NSG (8 cells) -> results/glove_angular_abl/C20
#           g3: 12 (GloVe angular, VecBench labels), NSG only (4 cells) -> results/glove_ang_vb_abl
#           g4: 13 (GloVe 10k probes ⋈ GloVe1.2M, raw L2, VecBench labels) and 14 (the same, angular):
#               every method of the paper + the 6 other ablation cells -> results/glove_sub, results/glove_ang_sub
#   f1, f2  the same 8 cells (HNSW and NSG) on every remaining case, the 1M x 1M join and its
#           10k x 1M version (<n>s: X = 10,000 rows of the probes, Y = all; scripts/datasets.sh):
#           f1: 2 (GIST VB), 4 (DEEP C = 5, 10, 20), 10 (YFCC near, c = 0.3, 0.5), 12 (GloVe angular VB,
#               HNSW cells only; NSG: g3), 1 (SIFT VB); then 2s, 4s, 10s, 1s
#           f2: 11 (T2I C = 5, 10, 20), 8 (SIFT C = 5, 10, 20), 5 (YFCC a(x) < a(y), c = 0.2),
#               7 (GloVe angular, C = 5 only; C = 10, 20: g1, g2); then 11s, 8s, 5s, 7s (C = 5, 10, 20)
#           (12s = dataset 14, done in g4.) 1M runs -> results/<ds>_abl/..., 10k x 1M -> results/<ds>_10k/...
#           The 10k x 1M runs link Y's NSG from the 1M run of the same vectors (prepare.sh YSHARE);
#           no ACORN-1 index is built (NO_ACORN). ~700 / 750 single-thread hours of searches,
#           ~45 h each with 16 jobs, plus preparation.
# Every dataset is prepared first, one at a time with all threads (skipped where work/<ds> is
# complete), so no preparation runs while searches are timed. e1 and e2 then time the offline
# cost of one label set per dataset (scripts/offline.sh, nothing else running): NSG build, pure
# HNSW and HNSW + phi-MST builds over X (single thread), phi-AMST and SimJoin tree, file sizes
# -> results/<ds>/[<set>/]offline.txt. Tree lengths against the exact MST are not redone here
# (OFFLINE_EMST=0; they do not depend on the machine). Then the searches of a wave of
# datasets run together in one pool of JOBS (default 16) processes.
# Results go where ./run.sh <n> puts them (results/<ds>/...); this log: results/extra_<id>.log.
set -uo pipefail
cd "$(dirname "$0")/.."
ID=${1:-}
FJOIN=hnsw_reuse_top,nsg_reuse_top
ABL=nsg_kruskal_parent,nsg_phi_parent,nsg_kruskal_top,nsg_reuse_top   # NSG only; the 4th cell is FJoin (NSG)
ABL_N=nsg_kruskal_parent,nsg_phi_parent,nsg_kruskal_multi,nsg_reuse   # all-ancestor seeds; 4th cell = FJoin (NSG)
ABL_HN=hnsw_kruskal_parent,hnsw_phi_parent,hnsw_kruskal_multi,hnsw_reuse,$ABL_N
case $ID in
  e1) export METHODS=$FJOIN KS=100;    WAVES=("7 1");             OFFLINE=("7 C10") ;;
  e2) export METHODS=$FJOIN KS=100;    WAVES=("8 4 11 10 5 2");   OFFLINE=("8 C10" "4 C10" "11 C10" "10 c0.3" "2") ;;
  a1) export METHODS=$ABL KS=10,100; WAVES=("3"); OFFLINE=(); ABL_RES=results/glove ;;
  a2) export METHODS=$ABL KS=10,100; WAVES=("12"); OFFLINE=(); ABL_RES=results/glove_ang_vb ;;
  g1|g2) export METHODS=$ABL_HN KS=10,100; WAVES=("7"); OFFLINE=() ;;
  g3) export METHODS=$ABL_N KS=10,100; WAVES=("12"); OFFLINE=() ;;
  g4) export KS=10,100; WAVES=("13 14"); OFFLINE=()                     # every method + the ablation cells
      export METHODS=vbase,vbase_tc1,faiss_acorn1,hnsw_reuse,nsg_reuse,nsg_simjoin_post,nsg_post,hnsw_post,hnsw_kruskal_parent,hnsw_phi_parent,hnsw_kruskal_multi,nsg_kruskal_parent,nsg_phi_parent,nsg_kruskal_multi ;;
  f1) export METHODS=$ABL_HN KS=10,100 NO_ACORN=1; WAVES=("2 4 10 12 1 2s 4s 10s 1s"); OFFLINE=() ;;
  f2) export METHODS=$ABL_HN KS=10,100 NO_ACORN=1; WAVES=("11 8 5 7 11s 8s 5s 7s"); OFFLINE=() ;;
  *) echo "usage: ./run.sh e1 | e2 | a1 | a2 | g1 | g2 | g3 | g4 | f1 | f2" >&2; exit 2 ;;
esac
export JOBS=${JOBS:-16}
envof() {   # dataset -> its environment in this run
  case $ID:$1 in
    f1:12) echo "RES_TAG=abl METHODS=hnsw_kruskal_parent,hnsw_phi_parent,hnsw_kruskal_multi,hnsw_reuse" ;;  # NSG cells: g3
    f2:5) echo "SIM_C=0.2 RES_TAG=abl" ;;
    f2:7) echo "ONLY=C5 RES_TAG=abl" ;;                       # C = 10, 20: g1, g2
    f2:5s) echo "SIM_C=0.2" ;;
    f?:*s) ;;                                                 # 10k x 1M: results/<dataset>_10k
    f?:*) echo "RES_TAG=abl" ;;
    *:5|*:5s) echo "SIM_C=0.2" ;;                                  # YFCC a(x) < a(y): only FJoin's c of the paper figure
    g1:7) echo "ONLY=C10 RES_TAG=abl" ;;
    g2:7) echo "ONLY=C20 RES_TAG=abl" ;;
    g3:12) echo "RES_TAG=abl" ;;
  esac
}
mkdir -p results work
exec 9> "work/.extra_$ID.lock"
flock -n 9 || { echo "./run.sh $ID is already running in this folder"; echo "$(date '+%F %T') ./run.sh $ID not started: already running here (pgrep -af \"extra.sh $ID|run.sh|sj_run|tee\")" >> "results/extra_$ID.log"; exit 1; }
exec > >(tee -a "results/extra_$ID.log" 9>&-) 2>&1   # 9>&-: only this script holds the lock
ts() { date '+%F %T'; }
echo "==== $(ts) extra run $ID: METHODS=$METHODS KS=$KS JOBS=$JOBS waves: ${WAVES[*]/%/ |}"
for w in "${WAVES[@]}"; do for ds in $w; do
  echo "$(ts) prepare dataset $ds (progress: results/<dataset>/logs/run.log)"
  env $(envof "$ds") PREP_ONLY=1 ./run.sh "$ds" > /dev/null 9>&- || { echo "$(ts) preparation of dataset $ds FAILED"; exit 1; }
done; done
if [ -n "${ABL_RES:-}" ] && [ ! -f "$ABL_RES/.kruskal2" ]; then   # once: old Kruskal cells aside
  old=$(ls "$ABL_RES"/raw/*_kruskal_*.csv 2>/dev/null | wc -l)
  if [ "$old" -gt 0 ]; then
    mkdir -p "$ABL_RES/raw_kruskal_knn" && mv "$ABL_RES"/raw/*_kruskal_*.csv "$ABL_RES/raw_kruskal_knn/"
    echo "$(ts) moved $old Kruskal cells built on the exact 100-NN graph to $ABL_RES/raw_kruskal_knn/ (they run again)"
  fi
  mkdir -p "$ABL_RES" && touch "$ABL_RES/.kruskal2"
fi
for o in ${OFFLINE[@]+"${OFFLINE[@]}"}; do
  read -r ods osub <<< "$o"
  echo "$(ts) offline timing of dataset $ods ${osub:-}"
  OFFLINE_EMST=0 scripts/offline.sh $ods ${osub:-} > /dev/null 2>&1 9>&- || echo "$(ts) offline timing of $ods FAILED (see results/<dataset>/.../offline.txt)"
done
export SHARED_POOL=$PWD/work/.pool_$ID
fail=0
for w in "${WAVES[@]}"; do
  echo "$(ts) searches of datasets $w"
  pids=()
  for ds in $w; do env $(envof "$ds") ./run.sh "$ds" > /dev/null 9>&- & pids+=($!); sleep 2; done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
done
[ $fail = 0 ] && echo "==== $(ts) extra run $ID: all done" \
              || echo "==== $(ts) extra run $ID: some searches failed; run ./run.sh $ID again to redo only those"
