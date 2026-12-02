#!/usr/bin/env bash
set -u
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
mkdir -p output
[ -t 1 ] || exec >>output/app.log 2>&1

if [ ! -x .venv/bin/python ]; then
  notify-send "aLArmki" "Pierwsze uruchomienie: instalowanie zależności…" 2>/dev/null || true
  uv sync --frozen --extra cpu || { notify-send "aLArmki" "Nie udało się utworzyć .venv (patrz output/app.log)" 2>/dev/null; exit 1; }
fi

exec .venv/bin/python -m src.evd.app "$@"
