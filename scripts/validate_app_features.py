"""Cycles 12 and 14 (issues #10, #12): does the app, reading raw video, give the same scores as the released features?

For every UCF-Crime test video on disk (the 50 of the demo), compare:
  features  our CLIP features (ffmpeg sampling + centre crop) vs VadCLIP's released centre crop (__0):
            cosine. Note: the official test list (ucf_CLIP_rgbtest.csv) points to crop __5, the centre crop
            FLIPPED horizontally, which is what cycles 10-11 were evaluated on; we report both.
  scores    the smoothed ensemble score from our features vs from the released features (__0 and __5)
  alarms    time in alarm per period, and theft videos with an alarm during the annotated event
Output: results/cycle14_app_features.json (cycle 12: cycle12_app_features.json)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dss import paths
from dss.app.engine import Engine
from dss.app.video import sample_file
from dss.eval.metrics import roc_auc
from dss.surveillance import ucf


def main() -> None:
    eng = Engine()
    thr = {"open": eng.threshold(0.02), "closing": eng.threshold(0.05), "closed": eng.threshold(0.2)}
    files = {p.stem: p for p in (paths.UCF_CRIME / "test_videos").rglob("*.mp4")}
    test = {v.name: v for v in ucf.splits()["test"]}
    ann = ucf.read_annotations()
    rows, all_ref, all_app, all_flip, all_y = [], [], [], [], []
    for name in sorted(files):
        v = test[name]
        flip_f = ucf.load(v, 0)                                       # __5 (official test crop)
        ref_f = np.load(str(v.files[0]).replace("__5.npy", "__0.npy")).astype(np.float32)
        app_f = eng.encode(list(sample_file(files[name])))
        T = min(len(ref_f), len(app_f))
        a, b = ref_f[:T], app_f[:T]
        cos = float(np.mean((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))))
        p_ref, _ = eng.scores(ref_f)
        p_app, _ = eng.scores(app_f)
        p_flip, _ = eng.scores(flip_f)
        p_ref, p_app, p_flip = p_ref[:T], p_app[:T], p_flip[:T]
        y = ucf.snippet_labels(len(ref_f), ann.get(name, []))[:T]
        r = {"video": name, "label": v.label, "n_ref": len(ref_f), "n_app": len(app_f), "cos": round(cos, 4),
             "corr": round(float(np.corrcoef(p_ref, p_app)[0, 1]), 4) if p_ref.std() > 0 and p_app.std() > 0 else None,
             "mean_abs_diff": round(float(np.abs(p_ref - p_app).mean()), 4),
             "corr_flip_vs_ref": round(float(np.corrcoef(p_ref, p_flip)[0, 1]), 4) if p_ref.std() > 0 and p_flip.std() > 0 else None}
        for k, q in thr.items():
            r[f"alarm_{k}_ref"] = round(float((p_ref > q).mean()), 3)
            r[f"alarm_{k}_app"] = round(float((p_app > q).mean()), 3)
            r[f"alarm_{k}_flip"] = round(float((p_flip > q).mean()), 3)
            if y.any():
                r[f"hit_{k}_ref"] = bool((p_ref[y > 0] > q).any())
                r[f"hit_{k}_app"] = bool((p_app[y > 0] > q).any())
                r[f"hit_{k}_flip"] = bool((p_flip[y > 0] > q).any())
        rows.append(r)
        all_ref.append(p_ref); all_app.append(p_app); all_flip.append(p_flip); all_y.append(y)
        print(f"{name:28s} T {len(ref_f):5d}/{len(app_f):5d}  cos {cos:.4f}  corr {r['corr']}  |diff| {r['mean_abs_diff']:.4f}")
    y = np.concatenate(all_y)
    summary = {
        "videos": len(rows),
        "length_mismatch": sum(r["n_ref"] != r["n_app"] for r in rows),
        "cos_mean": round(float(np.mean([r["cos"] for r in rows])), 4),
        "cos_min": round(float(np.min([r["cos"] for r in rows])), 4),
        "score_corr_median": round(float(np.median([r["corr"] for r in rows if r["corr"] is not None])), 4),
        "mean_abs_diff": round(float(np.mean([r["mean_abs_diff"] for r in rows])), 4),
        "snippet_auc_ref": round(roc_auc(y, np.concatenate(all_ref)), 4),
        "snippet_auc_app": round(roc_auc(y, np.concatenate(all_app)), 4),
        "snippet_auc_flip": round(roc_auc(y, np.concatenate(all_flip)), 4),
        "score_corr_flip_vs_ref_median": round(float(np.median([r["corr_flip_vs_ref"] for r in rows if r["corr_flip_vs_ref"] is not None])), 4),
        "thresholds": {k: round(q, 4) for k, q in thr.items()},
    }
    for k in thr:
        hits = [r for r in rows if f"hit_{k}_ref" in r and r["label"] in ucf.THEFT]
        summary[f"theft_hit_{k}"] = {"ref": sum(r[f"hit_{k}_ref"] for r in hits),
                                     "app": sum(r[f"hit_{k}_app"] for r in hits),
                                     "flip": sum(r[f"hit_{k}_flip"] for r in hits), "of": len(hits)}
        normal = [r for r in rows if r["label"] == "Normal"]
        summary[f"normal_time_in_alarm_{k}"] = {"ref": round(float(np.mean([r[f"alarm_{k}_ref"] for r in normal])), 4),
                                                "app": round(float(np.mean([r[f"alarm_{k}_app"] for r in normal])), 4),
                                                "flip": round(float(np.mean([r[f"alarm_{k}_flip"] for r in normal])), 4)}
    out = paths.RESULTS / "cycle14_app_features.json"
    out.write_text(json.dumps({"summary": summary, "videos": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
