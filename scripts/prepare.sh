#!/usr/bin/env bash
# Everything the searches need, built fresh into WORK:
#   [1] exact ground truth (knn100 / eq / neq) + kNN graph   (all threads)
#       || HNSW + phi-MST                                     (1 thread)
#   [2] GitHub NSG from the exact 100-NN graph (L=40 R=50 C=500)
#   [3] phi-AMST on the kNN graph
#   [4] SimJoin's Kruskal trees on X's NSG edges and (self-join) on X's HNSW level-0 edges;
#       the original ACORN-1 index (all threads)
#   y0 insertion (forced children) is part of [1]'s HNSW stage and of [3].
# Two-set join (YBASE YATTR given; X = BASE probes, Y = YBASE data):
#   [1] ground truth X -> Y (WORK/gt), Y's own 100-NN graph (WORK/gty, NSG input) and
#       X's own 100-NN graph (WORK/gtx, for the phi-AMST and SimJoin trees)
#       || HNSW over Y (search index) + HNSW pass over X for X's phi-MST
#   [2] NSG over Y and X's own NSG (index/nsg_x.nsg, for SimJoin's tree); [3] phi-AMST over X;
#   [4] Kruskal tree over X's NSG; ACORN-1 index over Y
# A stage is skipped when its outputs from an earlier, completed run exist.
# Env YSHARE=<work dir> (two-set join): Y's NSG is hard-linked from <work dir>/index/nsg.nsg,
#   built there over the same Y (the 1M run of the same vectors); Y's 100-NN graph is then not
#   computed. NO_ACORN=1: no ACORN-1 index (runs without faiss_acorn1).
#   scripts/prepare.sh NAME BASE.fvecs ATTR.ivecs WORK LOGDIR [YBASE.fvecs YATTR.ivecs]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=$1 BASE=$2 ATTR=$3 W=$4 LOG=$5 YBASE=${6:-} YATTR=${7:-}
THREADS=${THREADS:-$(nproc --all)}
NSG_L=${NSG_L:-40} NSG_R=${NSG_R:-50} NSG_C=${NSG_C:-500}
mkdir -p "$W/gt" "$W/index" "$W/trees" "$LOG"
ts() { date '+%F %T'; }
export MKL_THREADING_LAYER=GNU
GTT=$((THREADS > 2 ? THREADS - 1 : 1))
if [ -n "$YBASE" ]; then
  Y=("$YBASE" "$YATTR"); DATA=$YBASE; KG=$W/gty/knn100.graph; mkdir -p "$W/gty" "$W/gtx"
else
  Y=(); DATA=$BASE; KG=$W/gt/knn100.graph
fi

echo "$(ts) [$NAME] [1/4] exact ground truth + kNN graph ($GTT threads) || HNSW + phi-MST (1 thread)"
gt_all() {      # self-join: one pass; two-set join: X -> Y, then Y's and X's own kNN graphs
  OMP_NUM_THREADS=$GTT ./build/sj_gt "$BASE" "$ATTR" "$W/gt" ${Y[@]+"${Y[@]}"} > "$LOG/prep_gt.log" 2>&1 || return 1
  if [ -n "$YBASE" ]; then
    [ -n "${YSHARE:-}" ] || OMP_NUM_THREADS=$GTT ./build/sj_gt "$YBASE" "$YATTR" "$W/gty" > "$LOG/prep_gty.log" 2>&1 || return 1
    OMP_NUM_THREADS=$GTT ./build/sj_gt "$BASE" "$ATTR" "$W/gtx" > "$LOG/prep_gtx.log" 2>&1 || return 1
  fi
}
GT=""; HB=""
if [ ! -f "$W/gt/.done" ]; then
  ( gt_all && touch "$W/gt/.done" ) & GT=$!
else echo "  ground truth: done earlier"; fi
if [ ! -f "$W/trees/.hnsw_done" ]; then
  ( OMP_NUM_THREADS=1 ./build/sj_build hnsw "$BASE" "$W" "$ATTR" ${Y[@]+"${Y[@]}"} > "$LOG/prep_hnsw.log" 2>&1 \
    && touch "$W/trees/.hnsw_done" ) & HB=$!
else echo "  HNSW + phi-MST: done earlier"; fi
if [ -n "$GT" ]; then wait $GT || { echo "ground truth FAILED, see $LOG/prep_gt*.log"; exit 1; }
  echo "$(ts)   ground truth: $(grep -h VERIFY "$LOG"/prep_gt*.log | tr '\n' ' ')"; fi
if [ -n "$HB" ]; then wait $HB || { echo "HNSW build FAILED, see $LOG/prep_hnsw.log"; exit 1; }
  echo "$(ts)   HNSW + phi-MST done"; fi

echo "$(ts) [$NAME] [2/4] GitHub NSG from the exact 100-NN graph (L=$NSG_L R=$NSG_R C=$NSG_C)"
if [ ! -f "$W/index/.nsg_done" ] && [ -n "${YSHARE:-}" ]; then
  ln -f "$YSHARE/index/nsg.nsg" "$W/index/nsg.nsg" 2>/dev/null || cp "$YSHARE/index/nsg.nsg" "$W/index/nsg.nsg"
  touch "$W/index/.nsg_done"; echo "  NSG over Y: linked from $YSHARE/index/nsg.nsg (same Y)"
elif [ ! -f "$W/index/.nsg_done" ]; then
  OMP_NUM_THREADS=$THREADS ./build/test_nsg_index "$DATA" "$KG" $NSG_L $NSG_R $NSG_C "$W/index/nsg.nsg" \
    > "$LOG/prep_nsg.log" 2>&1 || { echo "NSG FAILED, see $LOG/prep_nsg.log"; exit 1; }
  touch "$W/index/.nsg_done"; tail -2 "$LOG/prep_nsg.log"
else echo "  NSG: done earlier"; fi
if [ -n "$YBASE" ]; then
  if [ ! -f "$W/index/.nsgx_done" ]; then
    OMP_NUM_THREADS=$THREADS ./build/test_nsg_index "$BASE" "$W/gtx/knn100.graph" $NSG_L $NSG_R $NSG_C "$W/index/nsg_x.nsg" \
      > "$LOG/prep_nsgx.log" 2>&1 || { echo "NSG over X FAILED, see $LOG/prep_nsgx.log"; exit 1; }
    touch "$W/index/.nsgx_done"; echo "  X's own NSG: $(tail -1 "$LOG/prep_nsgx.log")"
  else echo "  X's own NSG: done earlier"; fi
fi

echo "$(ts) [$NAME] [3/4] phi-AMST on the kNN graph"
if [ ! -f "$W/trees/.nsg_done" ]; then
  OMP_NUM_THREADS=1 ./build/sj_build nsg "$BASE" "$W" "$ATTR" ${Y[@]+"${Y[@]}"} > "$LOG/prep_amst.log" 2>&1 \
    || { echo "phi-AMST FAILED, see $LOG/prep_amst.log"; exit 1; }
  touch "$W/trees/.nsg_done"
else echo "  phi-AMST: done earlier"; fi

echo "$(ts) [$NAME] [4/4] SimJoin Kruskal trees, then the ACORN-1 index (faiss)"
# .kruskal2_done: the trees over the graphs' own edges (before: over the exact 100-NN graph)
if [ ! -f "$W/trees/.kruskal2_done" ]; then
  OMP_NUM_THREADS=1 ./build/sj_build kruskal "$BASE" "$W" "$ATTR" ${Y[@]+"${Y[@]}"} > "$LOG/prep_kruskal.log" 2>&1 \
    || { echo "Kruskal tree FAILED, see $LOG/prep_kruskal.log"; exit 1; }
  touch "$W/trees/.kruskal2_done"
else echo "  Kruskal tree: done earlier"; fi
if [ -n "${NO_ACORN:-}" ]; then echo "  ACORN-1 index: not built (NO_ACORN)"
elif [ ! -f "$W/index/.acorn1_done" ]; then
  OMP_NUM_THREADS=$THREADS ./build/sj_acorn build "$W" "$DATA" > "$LOG/prep_acorn1.log" 2>&1 \
    || { echo "ACORN-1 build FAILED, see $LOG/prep_acorn1.log"; exit 1; }
  touch "$W/index/.acorn1_done"; grep ACORN1_BUILD "$LOG/prep_acorn1.log"
else echo "  ACORN-1 index: done earlier"; fi
grep -hE '^(PHIMST|PHIAMST|Y0FORCE|TREE)' "$LOG/prep_hnsw.log" "$LOG/prep_amst.log" "$LOG/prep_kruskal.log" > "$LOG/prep_trees.log" || true
cat "$LOG/prep_trees.log" | cut -c1-240
echo "$(ts) [$NAME] prepare done"
