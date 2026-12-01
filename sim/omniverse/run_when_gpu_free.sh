#!/bin/bash
# Wait until GPU has >= MIN_FREE_MIB free VRAM (i.e. CARLA / priority GPU tasks finished)
# and >= 50 GB free disk space, then run the Omniverse OpenUSD Replicator batch.
set -euo pipefail

MIN_FREE_MIB=${MIN_FREE_MIB:-10000}
MIN_DISK_GB=${MIN_DISK_GB:-50}
CLIPS=${1:-40}
FRAMES=${2:-90}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ISAAC_PY="${ISAAC_PY:-/home/natalia/Desktop/omniverse/env_isaaclab/bin/python}"
ASSETS="${ASSETS:-/home/natalia/Desktop/lamki/dataset_syntetyczny/omniverse_v1/assets_usd}"
OUT="${OUT:-/home/natalia/Desktop/lamki/dataset_syntetyczny/omniverse_v1}"

echo "[$(date -Is)] Waiting for >= ${MIN_FREE_MIB} MiB free VRAM before starting Omniverse..."
while true; do
  FREE_VRAM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  FREE_DISK_GB=$(df -BG /home/natalia | awk 'NR==2 {gsub("G","",$4); print $4}')
  if [ "${FREE_DISK_GB}" -lt "${MIN_DISK_GB}" ]; then
    echo "[$(date -Is)] ERROR: Free disk (${FREE_DISK_GB} GB) below ${MIN_DISK_GB} GB safety limit. Aborting." >&2
    exit 1
  fi
  if [ "${FREE_VRAM}" -ge "${MIN_FREE_MIB}" ]; then
    echo "[$(date -Is)] GPU free VRAM=${FREE_VRAM} MiB, disk=${FREE_DISK_GB} GB -> launching Omniverse Replicator!"
    break
  fi
  sleep 60
done

if [ ! -f "${ASSETS}/asset_manifest.json" ]; then
  echo "[$(date -Is)] Exporting OpenUSD assets via Blender..."
  /snap/bin/blender -b --factory-startup -P "${REPO_ROOT}/sim/blender/export_usd.py" -- --out "${ASSETS}"
fi

export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
exec "${ISAAC_PY}" "${REPO_ROOT}/sim/omniverse/replicator_beacons.py" \
  --assets "${ASSETS}" --out "${OUT}" --clips "${CLIPS}" --frames "${FRAMES}"
