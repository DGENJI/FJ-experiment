#!/usr/bin/env bash
# One-line run of the whole filtered self-join experiment for one dataset:
#   ./run.sh 1      # SIFT1M   (1,000,000 x 128)
#   ./run.sh 2      # GIST1M   (1,000,000 x 960)
#   ./run.sh 3      # GloVe1.2M (1,193,514 x 200)
#   ./run.sh 4      # DEEP X ⋈ Y (two 1,000,000 x 96 slices of DEEP10M), uniform labels C = 5, 10, 15
#   ./run.sh 5      # YFCC X ⋈ Y (two 1,000,000 x 192 slices of YFCC-10M), numeric attribute, a(x) < a(y)
#   ./run.sh 6      # the same with a(x) > a(y)
#   ./run.sh 7      # GloVe1.2M ANGULAR (unit-length vectors), uniform labels C = 5, 10, 20
#   ./run.sh 8      # SIFT1M, uniform labels C = 5, 10, 20 (the local SIFT1M study, exactly)
#   ./run.sh 9      # DEEP X ⋈ Y, only the label set C = 20 (dataset 4 = C = 5, 10, 20)
#   ./run.sh 10     # YFCC X ⋈ Y, filter |a(y) - a(x)| < c, c = 0.3 and 0.5
#   ./run.sh 11     # Text-to-Image X ⋈ Y (two 1,000,000 x 200 slices, inner product), C = 5, 10, 20
#   ./run.sh 12a    # GloVe1.2M ANGULAR with VecBench's labels, part 1: VBASE + SimJoin (12b: the rest; 12: both)
#   ./run.sh 13     # GloVe 10k probes ⋈ GloVe1.2M (raw, L2), VecBench labels: the exploration study's subset
#   ./run.sh 14     # the same on GloVe angular
#   ./run.sh 8s     # <n>s: the 10k x 1M version of dataset <n> (X = 10,000 of its rows, Y = all; scripts/datasets.sh)
#   ./run.sh e1     # extra: FJoin with top-result seeds, k = 100, on 7 and 1
#   ./run.sh e2     # extra: the same on 8, 4, 11, 10, 5, 2
#   ./run.sh a1     # extra: the ablation (tree x seeds, 2 x 2, NSG) on 3 (GloVe, VecBench labels) (scripts/extra.sh)
#   ./run.sh a2     # extra: the same ablation on 12 (GloVe angular, VecBench labels)
#   ./run.sh g1     # extra: ablation 2 x 2 x {HNSW, NSG}, all-ancestor seeds, on 7 C = 10 (scripts/extra.sh)
#   ./run.sh g2     # extra: the same on 7 C = 20
#   ./run.sh g3     # extra: the NSG ablation on 12 again (all-ancestor seeds)
#   ./run.sh g4     # extra: datasets 13 and 14 (every method + the ablation cells)
#   ./run.sh f1     # extra: ablation 2 x 2 x {HNSW, NSG} on 2, 4, 10, 12 (HNSW), 1 and their 10k x 1M versions
#   ./run.sh f2     # extra: the same on 11, 8, 5, 7 (C = 5) and the 10k x 1M versions of 11, 8, 5, 7
# Steps: build -> fetch + verify vectors -> ground truth, HNSW + phi-MST, NSG,
# phi-AMST, Kruskal tree, ACORN-1 index -> the searches (eq; k x method x ef).
# DEEP is a two-set join (probes X, data Y; trees over X, search graphs over Y). It runs
# these steps once per label set (C = 5, 10, 15), the label sets in parallel, and its
# searches share one pool of JOBS processes. 7 and 8 do the same per C = 5, 10, 20 (self-joins).
# 10 runs one experiment per c with the filter near<c> (|a(y) - a(x)| < c; similar = the same c).
# YFCC (5, 6) is a two-set join with a numeric attribute; "same label" becomes |a - b| < c
# in the trees, for c = 0.1 and 0.2 (env SIM_C), and both c run in the same experiment.
# Re-running resumes: vectors, prepared data and result rows that exist are kept.
# Output: results/<dataset>/ (CSV + logs; DEEP, 7, 8: results/<dataset>/C<c>/). Intermediate data: work/<dataset>/.
# Env: JOBS (4 concurrent search processes; e.g. JOBS=16 ./run.sh 2),
#      THREADS (nproc, for preparation; split between DEEP's label sets),
#      DATA_SRC (dir or user@host:/dir that already holds the vectors),
#      ONLY (run one label set only, e.g. ONLY=C10), RES_TAG (results go to results/<dataset>_<tag>/).
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in e1|e2|a1|a2|g1|g2|g3|g4|f1|f2) exec scripts/extra.sh "$1" ;; esac
[ $# -eq 1 ] || { sed -n '2,29p' "$0"; exit 2; }
source scripts/datasets.sh
ds_select "$1"
[ -n "${ONLY:-}" ] && DS_ONLY=$ONLY                 # one label set only (extra runs)
export FILTERS=${FILTERS:-$DS_FILTER}            # eq; YFCC: lt (5) or gt (6)
[ -n "$DS_SIMC" ] && export SIM_C=${SIM_C:-$DS_SIMC}
[ -n "$DS_METHODS" ] && export METHODS=${METHODS:-$DS_METHODS}   # 12a / 12b: its half of the methods
[ -n "$DS_VBK100" ] && export VBASE_K100=${VBASE_K100:-$DS_VBK100}   # 7, 8: VBASE at k = 100 over all five ef
[ -n "$DS_EFS100" ] && export EFS_K100=${EFS_K100:-$DS_EFS100}        # 13, 14: one more ef at k = 100
RES=results/$DS${RES_TAG:+_$RES_TAG}; W=work/$DS
mkdir -p "$RES/logs" "$W"
exec 9> "$W/.lock"
flock -n 9 || { echo "a run of $DS is already active in this folder; stop it first (see README: Running)"; exit 1; }
# searches of an earlier start (or of an older version, which had no lock) would write the same files
if pgrep -f "build/sj_[a-z]* .*$W[ /]" > /dev/null; then echo "processes of an earlier $DS run are still active; stop them first (see README: Running)"; exit 1; fi
exec > >(tee -a "$RES/logs/run.log") 2>&1
echo "==== $(date '+%F %T') dataset $1 = $DS ($DS_N x $DS_D${DS_YFILE:+, joined with Y ${DS_NY:-$DS_N} x $DS_D}), filter $FILTERS${SIM_C:+, c = $SIM_C}, JOBS=${JOBS:-4}"
[ -f "$RES/env.txt" ] && echo >> "$RES/env.txt"          # one block per start; earlier blocks are kept
{ echo "dataset=$DS n=$DS_N d=$DS_D"; echo "started=$(date '+%F %T')"; echo "commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)";
  echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"; echo "nproc=$(nproc --all)";
  echo "mem_gb=$(awk '/MemTotal/ {printf "%.0f", $2/1048576}' /proc/meminfo)"; echo "jobs=${JOBS:-4}";
  echo "filter=$FILTERS${SIM_C:+ sim_c=$SIM_C}"; } >> "$RES/env.txt"
make -s || { echo "build failed"; exit 1; }
scripts/get_data.sh "$DS"
BASE=data/vectors/$DS_FILE YBASE=${DS_YFILE:+data/vectors/$DS_YFILE}
mapfile -t SETS < <(ds_labels)
NS=${#SETS[@]}
sub_of() { [ "$2" = . ] && echo "$1" || echo "$1/$2"; }   # DIR SUB -> folder of one label set

# preparation: the label sets in parallel, the threads split between them
TH=${THREADS:-$(nproc --all)}
pids=(); fail=0
yargs() { [ -n "$YBASE" ] && echo "$YBASE $1"; true; }   # YATTR -> the two-set-join arguments
setenv() {   # FILTER of a label set -> its FILTERS (and SIM_C for near<c>) for the commands that follow
  local f=$1
  if [ -z "$f" ]; then echo "FILTERS=$FILTERS"; elif [[ $f == near* ]]; then echo "FILTERS=$f SIM_C=${f#near}"; else echo "FILTERS=$f"; fi
}
yshare() {   # 10k x 1M: a work dir of the 1M run with Y's NSG (same vectors), if there is one
  [ -n "$DS_SUB" ] || return 0
  local d
  for d in "$(sub_of "work/$DS_ORIG" "$1")" "work/$DS_ORIG" work/"$DS_ORIG"/*; do
    [ -f "$d/index/.nsg_done" ] && [ -f "$d/index/nsg.nsg" ] && { echo "YSHARE=$d"; return 0; }
  done; return 0
}
for s in "${SETS[@]}"; do
  read -r name attr _ sub yattr _ filt <<< "$s"
  mkdir -p "$(sub_of "$RES" "$sub")/logs"
  env $(setenv "${filt:-}") $(yshare "$sub") THREADS=$(( TH / NS > 1 ? TH / NS : 1 )) scripts/prepare.sh "$name" "$BASE" "$attr" "$(sub_of "$W" "$sub")" "$(sub_of "$RES" "$sub")/logs" $(yargs "${yattr:-}") & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ $fail = 0 ] || { echo "preparation FAILED (see the messages above)"; exit 1; }
[ -n "${PREP_ONLY:-}" ] && { echo "==== $(date '+%F %T') prepared (PREP_ONLY): no searches started"; exit 0; }

# searches: several label sets share one pool of JOBS processes
if [ "$NS" -gt 1 ] || [ -n "${SHARED_POOL:-}" ]; then export SHARED_POOL=${SHARED_POOL:-$W/.pool}; fi   # extra runs: one pool for several datasets
pids=()
for s in "${SETS[@]}"; do
  read -r name attr _ sub yattr _ filt <<< "$s"
  env $(setenv "${filt:-}") scripts/experiments.sh "$name" "$BASE" "$attr" "$(sub_of "$W" "$sub")" "$(sub_of "$RES" "$sub")" $(yargs "${yattr:-}") & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "finished=$(date '+%F %T')" >> "$RES/env.txt"
[ $fail = 0 ] || { echo "==== $(date '+%F %T') some searches failed or are missing; run ./run.sh $1 again to redo only those"; exit 1; }
echo "==== $(date '+%F %T') all done: $(for s in "${SETS[@]}"; do read -r name _ _ sub _ <<< "$s"; printf '%s ' "$(sub_of "$RES" "$sub")/selfjoin_$name.csv"; done)"
