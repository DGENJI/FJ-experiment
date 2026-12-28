#!/usr/bin/env bash
# The search grid for one dataset. A unit = one (filter, k, method, ef); units
# are independent (every run starts from empty results, the reuse methods
# included), so each is its own single-threaded process, at most JOBS at a
# time, roughly most expensive first.
# Each unit writes RES/raw/<filter>_k<k>_<method>_ef<ef>.csv. A unit whose file
# already holds its row is NOT run again -- rows from earlier versions of this
# repository count too.
#   scripts/experiments.sh NAME BASE.fvecs ATTR.ivecs WORK RES [YBASE.fvecs YATTR.ivecs]
#   (YBASE YATTR: two-set join, X = BASE probes, Y = YBASE data)
# env: JOBS (4; capped by the number of cores and by 90% of RAM), FILTERS (eq; numeric: lt or gt),
#      SIM_C (numeric attributes: the c values; hnsw_reuse / nsg_reuse run once per c, as
#      hnsw_reuse_c<c> / nsg_reuse_c<c>),
#      SHARED_POOL=<lock file>: JOBS counts all of this user's sj_run / sj_acorn processes,
#      so several experiments.sh (DEEP1M's label sets) share one pool,
#      KS (10,100), METHODS, EFS_K10, EFS_K100, POST_K10, POST_K100, VBASE_K100
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=$1 BASE=$2 ATTR=$3 W=$4 RES=$5
YARGS=(); [ -n "${6:-}" ] && YARGS=("$6" "$7")
JOBS=${JOBS:-4}
FILTERS=${FILTERS:-eq} KS=${KS:-10,100}
METHODS=${METHODS:-vbase,vbase_tc1,faiss_acorn1,hnsw_reuse,nsg_reuse,nsg_simjoin_post,nsg_post,hnsw_post}
if [ -n "${SIM_C:-}" ]; then              # numeric attribute: one reuse method per c
  ms=""
  for m in ${METHODS//,/ }; do
    case $m in hnsw_reuse|nsg_reuse|hnsw_reuse_top|nsg_reuse_top|hnsw_phi_parent|nsg_phi_parent) for c in ${SIM_C//,/ }; do ms+="${m}_c$c,"; done ;; *) ms+="$m," ;; esac
  done
  METHODS=${ms%,}
fi
EFS_K10=${EFS_K10:-10,20,40,80,160}
EFS_K100=${EFS_K100:-100,150,200,300,500}
POST_K10=${POST_K10-320,640}            # extra ef of the *_post methods (post-filtering needs ef ~ k / selectivity)
POST_K100=${POST_K100-1000,2000}
VBASE_K100=${VBASE_K100:-100,150}       # VBASE at k = 100: its fastest ef and one more (the larger ones cost most of the run)
CORES=$(nproc --all)                    # plain nproc would honour OMP_NUM_THREADS
export EVAL_THREADS=${EVAL_THREADS:-2} OMP_NUM_THREADS=1
mkdir -p "$RES/raw" "$RES/logs"
ts() { date '+%F %T'; }

# ---- memory guard: per-process footprint ~ vectors + HNSW + NSG + one GT list + results
fsz() { stat -c %s "$1" 2>/dev/null || echo 0; }
per=$(( $(fsz "$BASE") + $(fsz "${6:-/nonexistent}") + $(fsz "$W"/index/hnsw_M32_efc200.bin) + $(fsz "$W"/index/nsg.nsg) \
        + 5 * $(fsz "$W/gt/${FILTERS%%,*}.ivecs") / 2 ))
mem=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) * 1024 ))   # kB -> bytes in bash (awk prints big numbers as 2.7e+11)
fit=$(( mem * 9 / 10 / (per > 0 ? per : 1) )); [ $fit -lt 1 ] && fit=1
if [ "$JOBS" -gt "$fit" ]; then
  echo "$(ts) [$NAME] JOBS=$JOBS would need ~$(( JOBS * per / 1073741824 )) GB; RAM $(( mem / 1073741824 )) GB -> JOBS=$fit"
  JOBS=$fit
fi
if [ "$JOBS" -gt "$CORES" ]; then echo "$(ts) [$NAME] JOBS=$JOBS > $CORES cores -> JOBS=$CORES"; JOBS=$CORES; fi
echo "jobs_effective=$JOBS" >> "$RES/env.txt"

# ---- the units: method by method (expensive first), k = 100 before 10, large ef first
efs_of() {   # METHOD K -> its ef list, largest first
  local m=$1 k=$2 l
  case $m in
    vbase_tc*) l=$k ;;                                       # VBASE at its minimum latency: term_cond = 1, ef = k
    vbase)     [ $k = 10 ] && l=$EFS_K10 || l=$VBASE_K100 ;;
    *_post)    [ $k = 10 ] && l=$EFS_K10,$POST_K10 || l=$EFS_K100,$POST_K100 ;;
    *)         [ $k = 10 ] && l=$EFS_K10 || l=$EFS_K100 ;;
  esac
  echo "$l" | tr ',' '\n' | grep . | sort -rnu
}
units=()
for m in ${METHODS//,/ }; do for k in $(echo "$KS" | tr ',' '\n' | sort -rn); do for ef in $(efs_of $m $k); do
  for f in ${FILTERS//,/ }; do units+=("$f $k $m $ef"); done
done; done; done
csv_of() { echo "$RES/raw/${1}_k${2}_${3}_ef${4}.csv"; }
have() { local c; c=$(csv_of "$@"); [ -f "$c" ] && [ "$(wc -l < "$c")" -ge 2 ]; }
todo=()
for u in "${units[@]}"; do have $u || todo+=("$u"); done
echo "$(ts) [$NAME] ${#units[@]} units: $(( ${#units[@]} - ${#todo[@]} )) already done (kept), ${#todo[@]} to run; $JOBS processes in parallel, ~$(( per / 1048576 )) MB each"

run_unit() {
  local f=$1 k=$2 m=$3 ef=$4 bin=sj_run cmd=""
  local tag="${f}_k${k}_${m}_ef${ef}"
  local csv log="$RES/logs/run_$tag.log"
  csv=$(csv_of "$@")
  [ $m = faiss_acorn1 ] && { bin=sj_acorn; cmd=run; }
  echo "$(ts) [$NAME] start $f k=$k $m ef=$ef"
  if FILTERS=$f KS=$k METHODS=$m EFS_K10=$ef EFS_K100=$ef \
     ./build/$bin $cmd "$W" "$BASE" "$ATTR" "$NAME" "$csv" ${YARGS[@]+"${YARGS[@]}"} >> "$log" 2>&1; then
    echo "$(ts) [$NAME] done  $f k=$k $m ef=$ef"
  else
    echo "$(ts) [$NAME] FAILED $f k=$k $m ef=$ef (see $log)"; return 1
  fi
}

fail=0
if [ -n "${SHARED_POOL:-}" ]; then
  # one pool for several experiments.sh: count the user's searches; the lock makes
  # "count, then start" atomic between them
  exec 8> "$SHARED_POOL"; pids=()
  for u in ${todo[@]+"${todo[@]}"}; do
    flock 8
    while [ "$(pgrep -u "$(id -u)" -c -x 'sj_run|sj_acorn')" -ge "$JOBS" ]; do sleep 5; done
    run_unit $u 8>&- & pids+=($!)
    sleep 1; flock -u 8                     # the new search is visible before the next count
  done
  for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || fail=1; done
else
  for u in ${todo[@]+"${todo[@]}"}; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || fail=1; done
    run_unit $u &
  done
  while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n || fail=1; done
fi

# ---- one merged CSV: every row on disk of the selected filters and methods
# (also ef values that are no longer in the grid)
out="$RES/selfjoin_${NAME}.csv"; missing=0
for u in "${units[@]}"; do have $u || missing=$((missing + 1)); done
head=1
for f in ${FILTERS//,/ }; do for k in ${KS//,/ }; do for m in ${METHODS//,/ }; do
  for csv in $(ls "$RES"/raw/${f}_k${k}_${m}_ef*.csv 2>/dev/null | sort -V); do
    if [ $head = 1 ]; then head -n 1 "$csv"; head=0; fi
    tail -n +2 "$csv"
  done
done; done; done > "$out.tmp" && mv "$out.tmp" "$out"
rows=$(( $(wc -l < "$out") - 1 ))
echo "$(ts) [$NAME] experiments finished: $rows rows in $out; $missing of ${#units[@]} units missing"
[ $fail = 0 ] && [ $missing = 0 ]
