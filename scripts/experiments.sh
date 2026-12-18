#!/usr/bin/env bash
# The search grid for one dataset: 2 filters x 2 k x 7 methods x 5 ef.
# The 28 (filter, k, method) units are independent and run as separate
# single-threaded processes, at most JOBS (default 4) at a time, longest first.
# Each unit writes RES/raw/<filter>_k<k>_<method>.csv (resumable: finished
# rows are skipped, finished units are not started again).
#   scripts/experiments.sh NAME BASE.fvecs ATTR.ivecs WORK RES
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=$1 BASE=$2 ATTR=$3 W=$4 RES=$5
JOBS=${JOBS:-4}
export EFS_K10=${EFS_K10:-10,20,40,80,160}
export EFS_K100=${EFS_K100:-100,150,200,300,500}
export EVAL_THREADS=${EVAL_THREADS:-2} OMP_NUM_THREADS=1
NEF10=$(echo "$EFS_K10" | tr ',' '\n' | grep -c .); NEF100=$(echo "$EFS_K100" | tr ',' '\n' | grep -c .)
mkdir -p "$RES/raw" "$RES/logs"
ts() { date '+%F %T'; }

units=()
for k in 100 10; do
  for m in vbase hnsw_acorn nsg_acorn hnsw_reuse nsg_reuse hnsw_post nsg_post; do
    for f in eq neq; do units+=("$f $k $m"); done
  done
done

run_unit() {
  local f=$1 k=$2 m=$3
  local csv="$RES/raw/${f}_k${k}_${m}.csv" log="$RES/logs/run_${f}_k${k}_${m}.log"
  local need=$([ "$k" = 10 ] && echo $NEF10 || echo $NEF100)
  if [ -f "$csv" ] && [ $(( $(wc -l < "$csv") - 1 )) -ge "$need" ]; then return 0; fi
  echo "$(ts) [$NAME] start $f k=$k $m"
  if FILTERS=$f KS=$k METHODS=$m ./build/sj_run "$W" "$BASE" "$ATTR" "$NAME" "$csv" >> "$log" 2>&1; then
    echo "$(ts) [$NAME] done  $f k=$k $m"
  else
    echo "$(ts) [$NAME] FAILED $f k=$k $m (see $log)"; return 1
  fi
}

fail=0; pids=()
for u in "${units[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || fail=1; done
  run_unit $u &
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n || fail=1; done
wait || fail=1

# one merged CSV for the dataset
out="$RES/selfjoin_${NAME}.csv"
first=1
for u in "${units[@]}"; do
  set -- $u; csv="$RES/raw/${1}_k${2}_${3}.csv"
  [ -f "$csv" ] || continue
  if [ $first = 1 ]; then cat "$csv"; first=0; else tail -n +2 "$csv"; fi
done > "$out.tmp" && mv "$out.tmp" "$out"
echo "$(ts) [$NAME] experiments finished (failures: $fail) -> $out ($(( $(wc -l < "$out") - 1 )) rows)"
exit $fail
