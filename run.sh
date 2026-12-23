#!/usr/bin/env bash
# One-line run of the whole filtered self-join experiment for one dataset:
#   ./run.sh 1      # SIFT1M   (1,000,000 x 128)
#   ./run.sh 2      # GIST1M   (1,000,000 x 960)
#   ./run.sh 3      # GloVe1.2M (1,193,514 x 200)
#   ./run.sh 4      # DEEP1M    (1,000,000 x 96; first 1M of DEEP10M)
# Steps: build -> fetch + verify vectors -> ground truth, HNSW + phi-MST, NSG,
# phi-AMST, Kruskal tree, ACORN-1 index -> the searches (eq; k x method x ef).
# Re-running resumes: vectors, prepared data and result rows that exist are kept.
# Output: results/<dataset>/ (CSV + logs). Intermediate data: work/<dataset>/.
# Env: JOBS (4 concurrent search processes; e.g. JOBS=16 ./run.sh 2),
#      THREADS (nproc, for preparation),
#      DATA_SRC (dir or user@host:/dir that already holds the vectors).
set -euo pipefail
cd "$(dirname "$0")"
[ $# -eq 1 ] || { sed -n '2,5p' "$0"; exit 2; }
source scripts/datasets.sh
ds_select "$1"
RES=results/$DS; W=work/$DS
mkdir -p "$RES/logs" "$W"
exec 9> "$W/.lock"
flock -n 9 || { echo "a run of $DS is already active in this folder; stop it first (see README: Running)"; exit 1; }
# searches of an earlier start (or of an older version, which had no lock) would write the same files
if pgrep -f "build/sj_[a-z]* .*$W " > /dev/null; then echo "processes of an earlier $DS run are still active; stop them first (see README: Running)"; exit 1; fi
exec > >(tee -a "$RES/logs/run.log") 2>&1
echo "==== $(date '+%F %T') dataset $1 = $DS ($DS_N x $DS_D), JOBS=${JOBS:-4}"
[ -f "$RES/env.txt" ] && echo >> "$RES/env.txt"          # one block per start; earlier blocks are kept
{ echo "dataset=$DS n=$DS_N d=$DS_D"; echo "started=$(date '+%F %T')"; echo "commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)";
  echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"; echo "nproc=$(nproc --all)";
  echo "mem_gb=$(awk '/MemTotal/ {printf "%.0f", $2/1048576}' /proc/meminfo)"; echo "jobs=${JOBS:-4}"; } >> "$RES/env.txt"
make -s || { echo "build failed"; exit 1; }
scripts/get_data.sh "$DS"
BASE=data/vectors/$DS_FILE ATTR=data/attr/$DS.ivecs
scripts/prepare.sh "$DS" "$BASE" "$ATTR" "$W" "$RES/logs"
scripts/experiments.sh "$DS" "$BASE" "$ATTR" "$W" "$RES"
echo "finished=$(date '+%F %T')" >> "$RES/env.txt"
echo "==== $(date '+%F %T') all done: $RES/selfjoin_$DS.csv"
