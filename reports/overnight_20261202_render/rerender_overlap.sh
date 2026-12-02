#!/usr/bin/env bash
# Re-render pass sequences whose civilian traffic drove through the EV (follow + EV in the opposite lane,
# rendered before the fix in render_passes.py). Waits for the main batch first.
set -u
P=/home/natalia/Desktop/lamki/dataset_syntetyczny/blender_v1/_passes
while systemctl --user is-active nightr-blender-passes | grep -qE "^(active|activating)"; do sleep 30; done
for seed in "$@"; do
  d=$(printf "%s/seq_%04d" "$P" "$seed")
  mv "$d" "$d.overlap_bug" 2>/dev/null
  /home/natalia/Desktop/lamki/cache/wt_render/sim/blender/render_batch.sh "$P" "$seed" 1 --samples 8
  rm -rf "$d.overlap_bug"
done
