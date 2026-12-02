#!/usr/bin/env bash
# Start the aLArmki desktop app on Linux from this repository (the code as it is now:
# after `git pull` the next start already runs the new version).
# Used by the desktop icon (scripts/install_desktop_icon.sh); messages go to output/app.log.
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
mkdir -p output
[ -t 1 ] || exec >>output/app.log 2>&1   # started from the icon (no terminal): keep the messages

if [ ! -x .venv/bin/python ]; then
  # First start on this computer: create .venv from uv.lock (needs uv and internet).
  notify-send "aLArmki" "Pierwsze uruchomienie: instalowanie zależności…" 2>/dev/null || true
  uv sync --frozen --extra cpu || { notify-send "aLArmki" "Nie udało się utworzyć .venv (patrz output/app.log)" 2>/dev/null; exit 1; }
fi

exec .venv/bin/python -m src.evd.app "$@"
