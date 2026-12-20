#!/usr/bin/env bash
# Downloads the RU-LSTM EK-100 per-frame features (obj 45 GB, rgb 89 GB, flow 89 GB). Resumable.
set -u
ROOT="$(dirname "$0")/../data/raw/rulstm_features"
for m in obj rgb flow; do
  mkdir -p "$ROOT/$m"
  for try in 1 2 3 4 5; do
    curl -sS -C - --retry 5 --retry-delay 10 -o "$ROOT/$m/data.mdb" \
      "https://iplab.dmi.unict.it/sharing/rulstm/features/ek100/${m}_full/data.mdb" && break
    echo "$(date) retry $m ($try)"; sleep 30
  done
  echo "$(date) done $m $(stat -c %s "$ROOT/$m/data.mdb") bytes"
done
