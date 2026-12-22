"""Cycle 14: training-free baseline. CLIP zero-shot with the 16 CCTV prompts (3 normal + 13 crimes, the
same file the text model uses): p(anomaly) = 1 - softmax mass on the normal prompts, per snippet.
Scored on UCF dev and on XD-Violence. Nothing is trained, so this is the floor any trained model must beat
on never-seen video.

Usage: .venv/bin/python scripts/zeroshot_eval.py [--temp 100]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import xd_eval  # noqa: E402
from ucf_lab import CACHE, dev_final, load_crop, metrics  # noqa: E402

from dss import paths  # noqa: E402
from dss.surveillance import alarm, inputs, ucf  # noqa: E402


def zs(x: np.ndarray, emb: np.ndarray, normal: np.ndarray, temp: float) -> np.ndarray:
    xn = x / np.linalg.norm(x, axis=-1, keepdims=True)
    z = temp * xn @ emb.T
    z = np.exp(z - z.max(-1, keepdims=True))
    p = z / z.sum(-1, keepdims=True)
    return 1.0 - p[:, normal].sum(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", type=float, default=100.0)
    a = ap.parse_args()
    d = np.load(inputs.TEXT_FILE, allow_pickle=True)
    emb, normal = d["emb"], d["names"] == "Normal"
    dv, _ = dev_final()
    ann = ucf.read_annotations()
    sc = {}
    for v in dv:
        p = zs(load_crop(v, 5), emb, normal, a.temp)
        sc[v.name] = {"p": alarm.causal_smooth(p, 3), "raw": p, "cls": None, "ahead": None}
    md = metrics(sc, dv, ann, [])
    _, fin = dev_final()
    flat = {f"p__{v.name}": zs(load_crop(v, 5), emb, normal, a.temp) for v in [*dv, *fin, *ucf.splits()["cal"]]}
    np.savez_compressed(CACHE / "zeroshot.npz", **flat)     # same layout as a lab run, for fusion_eval
    vids = xd_eval.videos()
    xs = {v["name"]: alarm.causal_smooth(zs(np.load(v["files"][0]).astype(np.float32), emb, normal, a.temp), 3)
          for v in vids}
    np.savez_compressed(xd_eval.SCORES / "zeroshot.npz", **xs)
    mx = xd_eval.report(xs, vids)
    out = {"temp": a.temp, "dev": md, "xd": mx}
    (paths.RESULTS / "cycle14_xd" / "zeroshot.json").write_text(json.dumps(out, indent=1))
    print(f"zero-shot DEV auc {md['auc']:.4f} ano {md['auc_anomalous_only']:.4f} | XD auc {mx['auc']:.4f} "
          f"ap {mx['ap']:.4f} ano {mx['auc_anomalous_only']:.4f} video {mx['video_auc']:.4f}")


if __name__ == "__main__":
    main()
