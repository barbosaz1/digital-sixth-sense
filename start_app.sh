#!/usr/bin/env bash
# Sixth Sense CCTV app: one command to start it (Linux and macOS).
#   ./start_app.sh            this computer only, opens the browser
#   ./start_app.sh --lan      also other devices on the network (prints a link with an access token)
set -euo pipefail
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "ffmpeg is missing. Ubuntu: sudo apt install ffmpeg · macOS: brew install ffmpeg"; exit 1; }
PY=.venv/bin/python
[ -x "$PY" ] || { echo "No .venv found. See docs/APP.md (Install)."; exit 1; }
if [ ! -f data/app/model/cctv_bundle.pt ]; then
  echo "The model bundle is missing: building it from the cycle-10 checkpoints…"
  "$PY" scripts/build_app_model.py
fi
exec "$PY" -m dss.app --open "$@"
