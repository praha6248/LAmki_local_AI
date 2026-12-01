#!/usr/bin/env bash
# Install the LAmki quality-run user service (no root needed).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"
sed "s|@REPO@|$REPO|g" "$REPO/scripts/systemd/lamki-quality.service" > "$UNIT_DIR/lamki-quality.service"
systemctl --user daemon-reload
echo "Installed $UNIT_DIR/lamki-quality.service"
echo "Start:  systemctl --user start --no-block lamki-quality"
echo "Follow: journalctl --user -u lamki-quality -f"
