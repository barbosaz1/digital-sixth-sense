"""Build the compact (N, 14, D) float16 feature caches from the RU-LSTM LMDBs (lesson 02).

Usage: .venv/bin/python scripts/extract_features.py --modality obj [--modality rgb ...]
Output: data/features/{train,validation}_{modality}.npy + .json
"""

from __future__ import annotations

import argparse
import json
import time

from dss import paths
from dss.data import epic100
from dss.data.features import extract_anchored


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", action="append", required=True, choices=["rgb", "flow", "obj"])
    args = parser.parse_args()
    for modality in args.modality:
        for split in ("train", "validation"):
            t0 = time.time()
            segments = epic100.load_segments(split)
            out = paths.DATA_ROOT / "features" / f"{split}_{modality}"
            meta = extract_anchored(paths.RULSTM_FEATURES / modality, segments, out)
            meta["seconds"] = round(time.time() - t0, 1)
            print(json.dumps({"split": split, "modality": modality, **meta}), flush=True)


if __name__ == "__main__":
    main()
