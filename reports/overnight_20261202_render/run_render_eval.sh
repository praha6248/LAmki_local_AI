#!/usr/bin/env bash
# d2 evaluation chain for the Blender close-up clips (render session).
# Waits for the pass renders, composes the clips, tracks them, extracts 6/12-D flash + flicker-grid
# features, compares them with real / CARLA windows and evaluates the default model end to end.
set -u
L=/home/natalia/Desktop/lamki
R=$L/cache/wt_render
PY=$L/LAmki_local_AI/.venv/bin/python
B=$L/dataset_syntetyczny/blender_v1
O=$L/cache/night/render
export OCL_ICD_VENDORS=/nonexistent PYTHONPATH=$R
cd "$R"
log() { echo "[$(date -Is)] $*"; }
while systemctl --user is-active nightr-blender-passes nightr-blender-rerender 2>/dev/null | grep -qE "^(active|activating)"; do sleep 60; done
log "renders done: $(ls -d $B/_passes/seq_*/meta.json 2>/dev/null | wc -l) sequences"
log "STEP compose"; nice -n 10 $PY -m sim.blender.compose --passes $B/_passes --out $B --workers 3
log "STEP tracks"; nice -n 10 $PY -m training.extract_tracks --carla --data $B --out $L/cache/blender_tracks --weights $L/LAmki_local_AI/yolo11n.pt
log "STEP features"; nice -n 10 $PY -m training.build_sequences extract --data $B --tracks $L/cache/blender_tracks \
  --features $L/cache/blender_feats_grid --student $L/LAmki_local_AI/models/student_best.pt --extended-flash --flicker-grid
log "STEP compare"; nice -n 10 $PY -m sim.blender.compare_flicker --real-seq $L/cache/night/grid/seq \
  --domain blender:$B:$L/cache/blender_tracks:$L/cache/blender_feats_grid \
  --domain carla:$L/dataset_syntetyczny/carla_500:$L/cache/carla_tracks:$L/cache/carla_feats_grid \
  --out $O/blender_flicker_compare.json > $O/compare.log 2>&1
for s in train valid test; do
  log "STEP evaluate_carla $s"; nice -n 10 $PY -m training.evaluate_carla --carla $B --split $s --models $L/LAmki_local_AI/models --out $O/eval_default_$s.json
done
log "ALL DONE"
