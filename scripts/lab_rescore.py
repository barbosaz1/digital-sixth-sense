"""Re-score a trained lab run on DEV with a test-time change (cycle 14), without training again.

Used to check that the shot-cut restart of the scene memory (inputs.py, --cut) leaves real CCTV untouched:
a trained run is scored on dev as trained and with the change, and both are printed.

Usage: .venv/bin/python scripts/lab_rescore.py --cut 0.85 RUN [RUN ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from ucf_lab import dev_final, make_model, metrics, score  # noqa: E402

from dss import paths  # noqa: E402

from dss.surveillance import inputs, ucf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cut", type=float, required=True)
    a = ap.parse_args()
    dv, _ = dev_final()
    ann = ucf.read_annotations()
    keys = ("auc", "auc_anomalous_only", "auc_theft", "ap", "antic_within_5s_from_p")
    for run in a.runs:
        ck = torch.load(paths.DATA_ROOT / "checkpoints" / "lab" / f"{run}.pt", map_location="cuda", weights_only=False)
        args = argparse.Namespace(**ck["args"])
        model = make_model(args, ck["in_dim"]).cuda()
        model.load_state_dict(ck["state"])
        text = inputs.load_text() if args.text else None
        for cut in (getattr(args, "cut", 0.0), a.cut):
            args.cut = cut
            m = metrics(score(model, dv, args, text, torch.device("cuda"), args.tta), dv, ann, [])
            print(f"{run:20s} cut {cut:<5g}", json.dumps({k: round(m[k], 4) for k in keys}), flush=True)


if __name__ == "__main__":
    main()
