"""Cycles 12 and 14 (issues #10, #12): pack everything the CCTV app needs into one file.

The bundle holds the 10 networks frozen in cycle 14 (zs_text and zs_text_e8, seeds 0-4), the CLIP text
prompts they read, and the conformal calibration of their ensemble:
the maximum smoothed score of every 60-s window of the held-out normal training videos (cal split).
With it, the app turns any alpha into a threshold without the UCF-Crime dataset on disk.

Usage: .venv/bin/python scripts/build_app_model.py     ->  data/app/model/cctv_bundle.pt
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from dss import paths
from dss.app.engine import BUNDLE, load_net
from dss.surveillance import alarm, inputs, ucf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["zs_text", "zs_text_e8"], help="lab runs (scripts/ucf_lab.py)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--window-sec", type=float, default=60.0)
    args = ap.parse_args()
    prompts = np.load(inputs.TEXT_FILE, allow_pickle=True)
    text, text_normal = prompts["emb"].astype(np.float32), np.asarray(prompts["names"] == "Normal", bool)
    models, nets = [], []
    for run in args.runs:
        for s in args.seeds:
            ck = torch.load(paths.DATA_ROOT / "checkpoints" / "lab" / f"{run}_s{s}.pt", map_location="cpu")
            a = ck["args"]
            if a["scene"] or a["ahead"] or a["noncausal"] or not a["text"]:
                raise SystemExit(f"{run}: the app supports causal runs with --text and no --scene/--ahead")
            m = {"args": {k: a[k] for k in ("d_model", "dropout", "input_dropout")}, "state": ck["state"],
                 "in_dim": ck["in_dim"], "zs_anchor": bool(a["zs_anchor"])}
            models.append(m)
            nets.append(load_net(m, text, text_normal))

    scores = []
    with torch.no_grad():
        for v in ucf.splits()["cal"]:
            x = torch.from_numpy(inputs.build(ucf.load(v, 0), None, text))[None]
            p = torch.stack([torch.sigmoid(n(x)[0][0]) for n in nets]).mean(0).numpy()
            scores.append(alarm.causal_smooth(p, args.smooth))
    window = int(round(args.window_sec / ucf.SNIPPET_SEC))
    cal_max = alarm.window_maxima(scores, window)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": f"causal TCN on CLIP + text prompts (cycle 14), mean of {len(nets)} networks",
        "calibration": f"{len(cal_max)} windows of {args.window_sec:.0f} s from {len(scores)} held-out normal UCF-Crime videos",
        "models": models, "text": text, "text_normal": text_normal, "classes": ucf.CLASSES, "theft": ucf.THEFT, "cal_maxima": cal_max.astype(np.float32),
        "smooth": args.smooth, "window_s": args.window_sec,
    }, BUNDLE)
    print(f"wrote {BUNDLE} ({BUNDLE.stat().st_size / 1e6:.1f} MB), {len(cal_max)} calibration windows")
    for a in (0.02, 0.05, 0.2):
        print(f"  alpha {a}: threshold {alarm.threshold(cal_max, a):.3f}")


if __name__ == "__main__":
    main()
