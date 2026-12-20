"""Build the 4-fps whole-video feature grid (cycle 6, "when").

Usage: .venv/bin/python scripts/extract_grid.py --modality obj [--modality rgb ...]
Output: data/features/grid_{modality}.npy (+ .json with per-video offsets)
"""

from __future__ import annotations

import argparse
import json
import time

from dss import paths
from dss.data import epic100
from dss.data.grid import extract_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", action="append", required=True, choices=["rgb", "flow", "obj"])
    args = parser.parse_args()
    videos = set(epic100.load_segments("train").video_id) | set(epic100.load_segments("validation").video_id)
    for modality in args.modality:
        t0 = time.time()
        meta = extract_grid(paths.RULSTM_FEATURES / modality, videos, paths.DATA_ROOT / "features" / f"grid_{modality}")
        print(json.dumps({"modality": modality, **meta, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
