"""Cycle 12 (issue #10): pack everything the CCTV app needs into one file.

The bundle holds the 3 cycle-10 TCNs (seeds 0-2) and the conformal calibration of their ensemble:
the maximum smoothed score of every 60-s window of the held-out normal training videos (cal split).
With it, the app turns any alpha into a threshold without the UCF-Crime dataset on disk.

Usage: .venv/bin/python scripts/build_app_model.py     ->  data/app/model/cctv_bundle.pt
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from dss import paths
from dss.app.engine import BUNDLE
from dss.surveillance import alarm, ucf
from dss.surveillance.model import CausalAnomalyNet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tcn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--window-sec", type=float, default=60.0)
    args = ap.parse_args()
    models, nets = [], []
    for s in args.seeds:
        ck = torch.load(paths.DATA_ROOT / "checkpoints" / f"ucf_{args.tag}_seed{s}.pt", map_location="cpu")
        a = ck["args"]
        net = CausalAnomalyNet(d=a["d_model"], dropout=a["dropout"], input_dropout=a["input_dropout"]).eval()
        net.load_state_dict(ck["state"])
        nets.append(net)
        models.append({"args": {k: a[k] for k in ("d_model", "dropout", "input_dropout")}, "state": ck["state"]})

    scores = []
    with torch.no_grad():
        for v in ucf.splits()["cal"]:
            x = torch.from_numpy(ucf.load(v, 0))[None]
            p = torch.stack([torch.sigmoid(n(x)[0][0]) for n in nets]).mean(0).numpy()
            scores.append(alarm.causal_smooth(p, args.smooth))
    window = int(round(args.window_sec / ucf.SNIPPET_SEC))
    cal_max = alarm.window_maxima(scores, window)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": f"causal TCN (cycle 10), mean of seeds {args.seeds}",
        "calibration": f"{len(cal_max)} windows of {args.window_sec:.0f} s from {len(scores)} held-out normal UCF-Crime videos",
        "models": models, "classes": ucf.CLASSES, "theft": ucf.THEFT, "cal_maxima": cal_max.astype(np.float32),
        "smooth": args.smooth, "window_s": args.window_sec,
    }, BUNDLE)
    print(f"wrote {BUNDLE} ({BUNDLE.stat().st_size / 1e6:.1f} MB), {len(cal_max)} calibration windows")
    for a in (0.02, 0.05, 0.2):
        print(f"  alpha {a}: threshold {alarm.threshold(cal_max, a):.3f}")


if __name__ == "__main__":
    main()
