#!/usr/bin/env bash
# Offline cost of one dataset: build times, index sizes, and the order trees' total length
# against the exact Euclidean MST.
#   scripts/offline.sh N [SUB]     N = dataset number as for run.sh; SUB = the label set
#                                  (subfolder, e.g. C10 or c0.3; default: the first one)
# Prepares that label set if it is not prepared yet (scripts/prepare.sh, the same as run.sh),
# then measures on the machine as it is -- run it when nothing else is running:
#   OFFLINE_NSG     GitHub NSG built again from the same exact kNN graph (THREADS threads)
#   OFFLINE_BUILD   pure HNSW build, and HNSW + phi-MST build (single thread each)
#   OFFLINE_TREES   phi-AMST and SimJoin Kruskal tree from the kNN graph
#   OFFLINE_EMST    exact Euclidean MST of X; OFFLINE_TREE: every tree's length against it
#   OFFLINE_SIZE    index and tree files
#   OFFLINE_LOG     ACORN-1 build and ground-truth time, from the preparation logs
# Output: results/<dataset>/[<SUB>/]offline.txt
# OFFLINE_BUILD_ONLY=1: only OFFLINE_BUILD, written to results/<dataset>/[<SUB>/]offline_build.txt
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { sed -n '2,15p' "$0"; exit 2; }
source scripts/datasets.sh
ds_select "$1"
make -s
scripts/get_data.sh "$DS"
BASE=data/vectors/$DS_FILE YBASE=${DS_YFILE:+data/vectors/$DS_YFILE}
line=$(ds_labels | if [ -n "${2:-}" ]; then awk -v s="$2" '$4 == s'; else head -n 1; fi)
[ -n "$line" ] || { echo "no label set '${2:-}' in dataset $1"; exit 1; }
read -r name attr _ sub yattr _ filt <<< "$line"
F=${filt:-$DS_FILTER}; export FILTERS=${F%%,*}
if [[ $FILTERS == near* ]]; then export SIM_C=${FILTERS#near}; elif [ -n "$DS_SIMC" ]; then export SIM_C=${SIM_C:-$DS_SIMC}; fi
W=work/$DS R=results/$DS
[ "$sub" != . ] && { W=$W/$sub; R=$R/$sub; }
mkdir -p "$R/logs"
YARGS=(); [ -n "$YBASE" ] && YARGS=("$YBASE" "$yattr")
TH=${THREADS:-$(nproc --all)}
export MKL_THREADING_LAYER=GNU   # MKL with the OpenMP runtime of the programs (as prepare.sh); 5x faster here
THREADS=$TH scripts/prepare.sh "$name" "$BASE" "$attr" "$W" "$R/logs" ${YARGS[@]+"${YARGS[@]}"}

if [ "${OFFLINE_BUILD_ONLY:-0}" = 1 ]; then   # re-time only the two HNSW builds
  OUT=$R/offline_build.txt
  { echo "OFFLINE_RUN,dataset=$name,filter=$FILTERS,started=$(date '+%F %T'),cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs),nproc=$(nproc --all),threads=$TH,commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)"
    OFFLINE_BUILD_ONLY=1 ./build/sj_build offline "$BASE" "$W" "$attr" ${YARGS[@]+"${YARGS[@]}"} | grep "^OFFLINE"
    echo "OFFLINE_DONE,finished=$(date '+%F %T')"; } | tee "$OUT"
  exit 0
fi
OUT=$R/offline.txt
{
  echo "OFFLINE_RUN,dataset=$name,filter=$FILTERS,started=$(date '+%F %T'),cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs),nproc=$(nproc --all),threads=$TH,commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)"
  KG=$W/gt/knn100.graph DATA=$BASE
  [ -n "$YBASE" ] && { KG=$W/gty/knn100.graph; DATA=$YBASE; }
  nsg=$(OMP_NUM_THREADS=$TH ./build/test_nsg_index "$DATA" "$KG" 40 50 500 "$W/index/nsg_offline.tmp" 2>&1 | grep "indexing time" | awk '{print $NF}')
  rm -f "$W/index/nsg_offline.tmp"
  echo "OFFLINE_NSG,build_s=$nsg,threads=$TH,L=40,R=50,C=500 (from the exact 100-NN graph)"
  grep -h ACORN1_BUILD "$R"/logs/prep_acorn1.log | sed 's/^/OFFLINE_LOG,/' || true
  for g in "$R"/logs/prep_gt*.log; do echo "OFFLINE_LOG,$(basename "$g" .log),$(grep -h '\] done' "$g" | tail -n 1)"; done
  OMP_NUM_THREADS=$TH ./build/sj_build offline "$BASE" "$W" "$attr" ${YARGS[@]+"${YARGS[@]}"} | grep "^OFFLINE"
  echo "OFFLINE_DONE,finished=$(date '+%F %T')"
} | tee "$OUT"
