"""Cycle 14: fuse groups of models, on DEV (UCF) and on XD-Violence (never seen), from saved scores.

A group is runs joined by commas (their scores are averaged: a seed ensemble); "zeroshot" is the
training-free CLIP baseline (scripts/zeroshot_eval.py). Groups are fused by averaging their scores:
  --norm none : average of the probabilities as they are
  --norm cal  : each group standardised first with its mean and sd on the UCF CAL split (the split kept for
                calibration), so a model with squeezed probabilities does not lose the vote. Fixed in advance.

What we learnt on the way (cycle 14 log): the scene memory is best on UCF dev and worst on XD, because 37%
of XD's violent clips start with the violence (9% in UCF); a warm-up gate w(t) = min(1, t/T) did not fix it
(results/cycle14_fusion/text_scene225.jsonl), so it is not kept here.

Usage: .venv/bin/python scripts/fusion_eval.py --groups text_s0,text_s1,text_s2 zeroshot --norm cal
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import xd_eval  # noqa: E402
from ucf_lab import CACHE, dev_final, metrics  # noqa: E402

from dss import paths  # noqa: E402
from dss.surveillance import alarm, ucf  # noqa: E402

OUT = paths.RESULTS / "cycle14_fusion"


class Group:
    def __init__(self, spec: str):
        self.spec, runs = spec, spec.split(",")
        self.ucf = [np.load(CACHE / f"{r}.npz") for r in runs]
        self.xd = [np.load(xd_eval.SCORES / f"{r}.npz") for r in runs]
        cal = np.concatenate([self.dev(v.name) for v in ucf.splits()["cal"]])
        self.mu, self.sd = float(cal.mean()), float(cal.std() + 1e-6)

    def dev(self, name: str) -> np.ndarray:
        return np.mean([c[f"p__{name}"] for c in self.ucf], 0)

    def xdv(self, name: str) -> np.ndarray:
        return np.mean([c[name] for c in self.xd], 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", required=True)
    ap.add_argument("--norm", choices=["none", "cal"], default="cal")
    ap.add_argument("--weights", type=float, nargs="*", default=None)
    a = ap.parse_args()
    gs = [Group(s) for s in a.groups]
    w = np.array(a.weights or [1.0] * len(gs)) / sum(a.weights or [1.0] * len(gs))

    def z(g, p):
        return (p - g.mu) / g.sd if a.norm == "cal" else p

    dv, _ = dev_final()
    ann = ucf.read_annotations()
    sc = {}
    for v in dv:
        p = sum(wi * z(g, g.dev(v.name)) for wi, g in zip(w, gs))
        sc[v.name] = {"p": alarm.causal_smooth(p, 3), "raw": p, "cls": None, "ahead": None}
    md = metrics(sc, dv, ann, [])
    vids = xd_eval.videos()
    mx = xd_eval.report({v["name"]: sum(wi * z(g, g.xdv(v["name"])) for wi, g in zip(w, gs)) for v in vids}, vids)
    tag = " + ".join(a.groups) + f"  [{a.norm}{'' if a.weights is None else ' w=' + ','.join(map(str, a.weights))}]"
    print(f"DEV auc {md['auc']:.4f} ano {md['auc_anomalous_only']:.4f} theft {md['auc_theft']:.4f} "
          f"vid {md['video_auc']:.4f} pre5 {md['antic_within_5s_from_p']:.4f} | XD auc {mx['auc']:.4f} "
          f"ap {mx['ap']:.4f} ano {mx['auc_anomalous_only']:.4f} vid {mx['video_auc']:.4f} | {tag}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "fusions.jsonl", "a") as f:
        f.write(json.dumps({"groups": a.groups, "norm": a.norm, "weights": a.weights, "dev": md, "xd": mx}) + "\n")


if __name__ == "__main__":
    main()
