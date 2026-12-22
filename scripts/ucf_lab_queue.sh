#!/usr/bin/env bash
# Run lab experiments from a list file (one argument line per run), N at a time on the GPU.
# Usage: scripts/ucf_lab_queue.sh LIST [N]   -> logs/lab/<name>_s<seed>.log
set -u
cd "$(dirname "$0")/.."
LIST=$1; N=${2:-2}
run() { name=$(sed -E 's/.*--name ([^ ]+).*/\1/' <<<"$1"); seed=$(grep -oE -- '--seed [0-9]+' <<<"$1" | awk '{print $2}'); seed=${seed:-0}
  if [ -f "results/cycle13_lab/${name}_s${seed}.json" ]; then echo "skip $name s$seed"; return; fi
  mkdir -p logs/lab/.claim; mkdir "logs/lab/.claim/${name}_s${seed}.$(basename "$LIST")" 2>/dev/null || { echo "claimed $name s$seed"; return; }
  .venv/bin/python scripts/ucf_lab.py $1 > "logs/lab/${name}_s${seed}.log" 2>&1 && echo "done $name s$seed" || echo "FAILED $name s$seed"; }
export -f run; export LIST
grep -v '^\s*#' "$LIST" | grep -v '^\s*$' | xargs -P "$N" -I{} bash -c 'run "$@"' _ {}
