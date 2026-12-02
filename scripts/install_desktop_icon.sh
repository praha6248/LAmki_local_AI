#!/usr/bin/env bash
# Add an "aLArmki" icon to the desktop and to the application menu (Linux, GNOME/KDE/XFCE).
# The icon runs scripts/run_app.sh, i.e. always the current code of this repository.
# Run once: bash scripts/install_desktop_icon.sh   (again only if the repository folder moves)
set -eu
REPO="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
APPS_DIR="$HOME/.local/share/applications"
chmod +x "$REPO/scripts/run_app.sh"
mkdir -p "$APPS_DIR"

entry() {
  cat <<EOF
[Desktop Entry]
Type=Application
Name=aLArmki
Comment=Wykrywanie pojazdów uprzywilejowanych na nagraniach
Exec="$REPO/scripts/run_app.sh" %f
Path=$REPO
Icon=camera-video
Terminal=false
Categories=AudioVideo;Video;
MimeType=video/mp4;video/x-matroska;video/quicktime;video/webm;video/x-msvideo;
StartupNotify=true
EOF
}

for target in "$APPS_DIR/aLArmki.desktop" "$DESKTOP_DIR/aLArmki.desktop"; do
  entry >"$target"
  chmod +x "$target"
  gio set "$target" metadata::trusted true 2>/dev/null || true   # GNOME: allow launching without asking
done
update-desktop-database "$APPS_DIR" 2>/dev/null || true
echo "Ikona aLArmki: $DESKTOP_DIR/aLArmki.desktop oraz w menu aplikacji."
