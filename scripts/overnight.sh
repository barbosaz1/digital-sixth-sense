#!/usr/bin/env bash
# Unattended pipeline for the full (rgb + flow + obj) model. Waits for the flow download and for
# any training already on the GPU, then runs every step in order. A failed step is logged and its
# dependants are skipped; nothing is ever deleted.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
TAG=rgb_flow_obj
LOG=logs/overnight.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
run() {  # run <name> <cmd...>
  local name=$1; shift
  log "start $name"
  if "$@" > "logs/$name.log" 2>&1; then log "ok    $name"; return 0; fi
  log "FAIL  $name (see logs/$name.log)"; return 1
}

log "waiting for flow download"
until grep -q "done flow" logs/download_features.log 2>/dev/null; do sleep 30; done
log "waiting for the GPU (rgb_obj run)"
while pgrep -f "train_anticipation.py --modalities rgb obj" > /dev/null; do sleep 20; done

run extract_flow   $PY scripts/extract_features.py --modality flow || exit 1
run grid_flow      $PY scripts/extract_grid.py --modality flow
GRID_OK=$?
while pgrep -f "fuse_context.py --tag rgb_obj" > /dev/null; do sleep 10; done

for s in 0 1 2; do
  run "train_${TAG}_seed$s" $PY scripts/train_anticipation.py --modalities rgb flow obj --tag $TAG --seed $s \
    && run "fuse_${TAG}_seed$s" $PY scripts/fuse_context.py --tag $TAG --seed $s
done
run "conformal_$TAG" $PY scripts/conformal_what.py --tag $TAG
[ $GRID_OK -eq 0 ] && run "when_$TAG" $PY scripts/train_when.py --modalities rgb flow obj --tag $TAG

# single-modality ablations (seed 0): which stream carries the signal?
for m in rgb flow; do
  run "train_${m}_seed0" $PY scripts/train_anticipation.py --modalities $m --tag $m --seed 0 \
    && run "fuse_${m}_seed0" $PY scripts/fuse_context.py --tag $m --seed 0
done

run summarize $PY scripts/summarize_results.py
run figures   $PY scripts/make_figures.py $TAG
log "all done"
