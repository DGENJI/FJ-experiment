#!/usr/bin/env bash
# The search grid for one dataset: 2 filters x 2 k x 7 methods x 5 ef = 140
# units. Every unit is independent (each (method, ef) run starts from empty
# results, the reuse methods included), so each runs as its own
# single-threaded process, at most JOBS at a time, most expensive first.
# Each unit writes RES/raw/<filter>_k<k>_<method>_ef<ef>.csv; finished units
# are not started again (resume).
#   scripts/experiments.sh NAME BASE.fvecs ATTR.ivecs WORK RES
# env: JOBS (default 4). JOBS is capped at the number of cores and so that
#      JOBS search processes fit in 90% of RAM (each loads the vectors, HNSW,
#      NSG and the ground truth).
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=$1 BASE=$2 ATTR=$3 W=$4 RES=$5
JOBS=${JOBS:-4}
EFS_K10=${EFS_K10:-10,20,40,80,160}
EFS_K100=${EFS_K100:-100,150,200,300,500}
export EVAL_THREADS=${EVAL_THREADS:-2} OMP_NUM_THREADS=1
mkdir -p "$RES/raw" "$RES/logs"
ts() { date '+%F %T'; }

# ---- memory guard: per-process footprint ~ vectors + HNSW + NSG + one GT list + results
fsz() { stat -c %s "$1" 2>/dev/null || echo 0; }
per=$(( $(fsz "$BASE") + $(fsz "$W"/index/hnsw_M32_efc200.bin) + $(fsz "$W"/index/nsg.nsg) \
        + 2 * $(fsz "$W"/gt/eq.ivecs) + $(fsz "$W"/gt/eq.ivecs) / 2 ))
mem=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) * 1024 ))   # kB -> bytes in bash (awk prints big numbers as 2.7e+11)
fit=$(( mem * 9 / 10 / (per > 0 ? per : 1) )); [ $fit -lt 1 ] && fit=1
if [ "$JOBS" -gt "$fit" ]; then
  echo "$(ts) [$NAME] JOBS=$JOBS would need ~$(( JOBS * per / 1073741824 )) GB; RAM $(( mem / 1073741824 )) GB -> JOBS=$fit"
  JOBS=$fit
fi
if [ "$JOBS" -gt "$(nproc)" ]; then echo "$(ts) [$NAME] JOBS=$JOBS > $(nproc) cores -> JOBS=$(nproc)"; JOBS=$(nproc); fi
echo "$(ts) [$NAME] search: $JOBS processes in parallel, ~$(( per / 1048576 )) MB each"
echo "jobs_effective=$JOBS" >> "$RES/env.txt"

# ---- the units, most expensive first (k=100 before k=10, large ef first)
rev() { echo "$1" | tr ',' '\n' | grep . | sort -rn; }
units=()
for k in 100 10; do
  efs=$([ $k = 10 ] && rev "$EFS_K10" || rev "$EFS_K100")
  for ef in $efs; do
    for m in vbase hnsw_acorn nsg_acorn hnsw_reuse nsg_reuse hnsw_post nsg_post; do
      for f in eq neq; do units+=("$f $k $m $ef"); done
    done
  done
done

run_unit() {
  local f=$1 k=$2 m=$3 ef=$4
  local tag="${f}_k${k}_${m}_ef${ef}"
  local csv="$RES/raw/$tag.csv" log="$RES/logs/run_$tag.log"
  if [ -f "$csv" ] && [ "$(wc -l < "$csv")" -ge 2 ]; then return 0; fi
  echo "$(ts) [$NAME] start $f k=$k $m ef=$ef"
  if FILTERS=$f KS=$k METHODS=$m EFS_K10=$ef EFS_K100=$ef \
     ./build/sj_run "$W" "$BASE" "$ATTR" "$NAME" "$csv" >> "$log" 2>&1; then
    echo "$(ts) [$NAME] done  $f k=$k $m ef=$ef"
  else
    echo "$(ts) [$NAME] FAILED $f k=$k $m ef=$ef (see $log)"; return 1
  fi
}

fail=0
for u in "${units[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || fail=1; done
  run_unit $u &
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n || fail=1; done

# ---- one merged CSV for the dataset
out="$RES/selfjoin_${NAME}.csv"
first=1; rows=0
for u in "${units[@]}"; do
  set -- $u; csv="$RES/raw/${1}_k${2}_${3}_ef${4}.csv"
  [ -f "$csv" ] || continue
  if [ $first = 1 ]; then cat "$csv"; first=0; else tail -n +2 "$csv"; fi
done > "$out.tmp" && mv "$out.tmp" "$out"
rows=$(( $(wc -l < "$out") - 1 ))
echo "$(ts) [$NAME] experiments finished: $rows of ${#units[@]} rows (failures: $fail) -> $out"
[ $fail = 0 ] && [ $rows = ${#units[@]} ]
