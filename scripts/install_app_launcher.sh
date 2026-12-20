#!/usr/bin/env bash
# Add "Sixth Sense CCTV" to the Linux app menu (fuzzel, GNOME, etc.). Only writes one file:
#   ~/.local/share/applications/sixth-sense-cctv.desktop   (a copy is kept if it already exists)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DST="$HOME/.local/share/applications/sixth-sense-cctv.desktop"
mkdir -p "$(dirname "$DST")"
[ -f "$DST" ] && cp "$DST" "$DST.bak.$(date +%Y%m%d%H%M%S)"
cat > "$DST" <<EOF
[Desktop Entry]
Type=Application
Name=Sixth Sense CCTV
Comment=Local AI video surveillance (uploads, webcam, IP cameras)
Exec=$REPO/start_app.sh
Path=$REPO
Icon=camera-web
Terminal=true
Categories=Video;Security;
EOF
echo "Added: $DST"
