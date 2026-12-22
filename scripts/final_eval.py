"""Cycle 14: the final split (200 UCF-Crime test videos), read once, for the model frozen in docs/RESEARCH_LOG.md.

Reports the frozen ensemble and the previous app model (cycle 10) on the same videos, with a paired bootstrap
over videos. "official" = all 290 test videos: comparable with papers, but 90 of them (dev) were used to choose
the model, so `final` is the clean number. Models see the past only and use one crop.

Usage: .venv/bin/python scripts/final_eval.py   ->  results/cycle14_final.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ucf_lab import CACHE, dev_final, metrics  # noqa: E402

from dss import paths  # noqa: E402
from dss.eval.metrics import roc_auc  # noqa: E402
from dss.surveillance import alarm, ucf  # noqa: E402

FROZEN = [f"{n}_s{s}" for n in ("zs_text", "zs_text_e8") for s in range(5)]
OUT = paths.RESULTS / "cycle14_final.json"


def ensemble(members, vids) -> dict:
    out = {}
    for v in vids:
        p = np.mean([m[f"p__{v.name}"] for m in members], 0)
        out[v.name] = {"p": alarm.causal_smooth(p, 3), "raw": p, "cls": None, "ahead": None}
    return out


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the final split is read once.\n{OUT.read_text()}")
    dv, fin = dev_final()
    ann = ucf.read_annotations()
    models = {"frozen": [np.load(CACHE / f"{r}.npz") for r in FROZEN],
              "cycle10": [np.load(paths.DATA_ROOT / "cache" / f"ucf_scores_tcn_seed{s}.npz") for s in range(3)]}
    res = {"frozen_members": FROZEN, "videos": {"final": len(fin), "official": len(dv) + len(fin)}}
    sc = {k: ensemble(m, dv + fin) for k, m in models.items()}
    window = int(round(60 / ucf.SNIPPET_SEC))
    for k in models:
        res[k] = {"final": metrics(sc[k], fin, ann, []), "official": metrics(sc[k], dv + fin, ann, [])}
        if k == "frozen":
            cal = alarm.window_maxima([r["p"] for r in ensemble(models[k], ucf.splits()["cal"]).values()], window)
            nv = np.concatenate([alarm.window_maxima([sc[k][v.name]["p"]], window) for v in fin if not v.anomalous])
            res[k]["normal_windows_in_alarm"] = {str(a): float((nv > alarm.threshold(cal, a)).mean()) for a in (0.02, 0.05, 0.2)}
    # paired bootstrap over videos; one label per snippet (majority of its frames) to keep it quick
    y = [ucf.frame_labels(len(sc["frozen"][v.name]["p"]), ann.get(v.name, [])).reshape(-1, ucf.SNIPPET_FRAMES).mean(1) >= 0.5 for v in fin]
    s = {k: [sc[k][v.name]["p"] for v in fin] for k in models}
    rng, boot = np.random.default_rng(0), {"frozen": [], "cycle10": [], "difference": []}
    for _ in range(1000):
        i = rng.integers(len(fin), size=len(fin))
        yy = np.concatenate([y[j] for j in i]).astype(float)
        a, b = (float(roc_auc(yy, np.concatenate([s[k][j] for j in i]))) for k in ("frozen", "cycle10"))
        boot["frozen"].append(a), boot["cycle10"].append(b), boot["difference"].append(a - b)
    res["auc_ci95"] = {k: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])] for k, v in boot.items()}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
