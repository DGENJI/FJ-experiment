#!/usr/bin/env bash
# One-line run of the whole filtered self-join experiment for one dataset:
#   ./run.sh 1      # SIFT1M   (1,000,000 x 128)
#   ./run.sh 2      # GIST1M   (1,000,000 x 960)
#   ./run.sh 3      # GloVe1.2M (1,193,514 x 200)
# Steps: build -> fetch + verify vectors -> ground truth, HNSW + phi-MST, NSG,
# phi-AMST -> the 7 methods over filters x k x ef. Re-running resumes.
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
exec > >(tee -a "$RES/logs/run.log") 2>&1
echo "==== $(date '+%F %T') dataset $1 = $DS ($DS_N x $DS_D), JOBS=${JOBS:-4}"
{ echo "dataset=$DS n=$DS_N d=$DS_D"; echo "started=$(date '+%F %T')"; echo "commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)";
  echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"; echo "nproc=$(nproc)";
  echo "mem_gb=$(awk '/MemTotal/ {printf "%.0f", $2/1048576}' /proc/meminfo)"; echo "jobs=${JOBS:-4}"; } > "$RES/env.txt"
make -s || { echo "build failed"; exit 1; }
scripts/get_data.sh "$DS"
BASE=data/vectors/$DS_FILE ATTR=data/attr/$DS.ivecs
scripts/prepare.sh "$DS" "$BASE" "$ATTR" "$W" "$RES/logs"
scripts/experiments.sh "$DS" "$BASE" "$ATTR" "$W" "$RES"
echo "finished=$(date '+%F %T')" >> "$RES/env.txt"
echo "==== $(date '+%F %T') all done: $RES/selfjoin_$DS.csv"
