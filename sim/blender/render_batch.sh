#!/usr/bin/env bash
# Render a batch of pass sequences with sim/blender/render_passes.py, one Blender process at a time.
# Usage: sim/blender/render_batch.sh OUT_ROOT FIRST_SEED COUNT [extra render_passes args...]
# Scenario / vehicle / time of day cycle deterministically with the seed so the batch is balanced.
set -u
out=$1; first=$2; count=$3; shift 3
here=$(cd "$(dirname "$0")" && pwd)
scen=(follow oncoming parked crossing follow parked)
veh=(ambulance_van police_sedan fire_truck police_van)
tods=(day_clear overcast dusk night night_wet day_clear night)
for ((i = 0; i < count; i++)); do
  seed=$((first + i))
  dir=$(printf "%s/seq_%04d" "$out" "$seed")
  [ -f "$dir/meta.json" ] && continue
  rm -rf "$dir"
  blender -b --factory-startup -P "$here/render_passes.py" -- --out "$dir" --seed "$seed" \
    --scenario "${scen[$((seed % 6))]}" --vehicle "${veh[$((seed % 4))]}" --tod "${tods[$((seed % 7))]}" "$@" \
    2>&1 | grep -E "render_passes|Error|Traceback" || true
done
echo "batch done"
