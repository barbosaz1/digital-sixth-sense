"""Cycle 10 (issue #3): what the CCTV model really detects, and a summary over seeds.

Two questions the standard UCF-Crime metric hides:
1. Scene bias: do anomalous videos score high even long BEFORE the event? We compare the part of
   each anomalous test video more than 20 s before the annotated start with the normal test videos.
   A high AUC here means the model partly recognises "a crime-type video" (source, camera, place),
   not the event itself, and "alarm before the start" against normal videos is not early warning.
2. Precursors, measured within the same video (removes the scene bias): is the score in the last
   10 s before the start higher than in the same video's early part (> 30 s before)? Plus the mean
   profile of (score - video median) from -30 s to +20 s around the start.

Usage: .venv/bin/python scripts/analyze_ucf.py --tag tcn --seeds 0 1 2
Output: results/cycle10_ucf_{tag}_summary.json, docs/figures/ucf_onset_profile.png
"""

from __future__ import annotations

import argparse
import json
from math import comb

import numpy as np

from dss import paths
from dss.eval.metrics import roc_auc
from dss.surveillance import ucf


def sign_test_p(k: int, n: int) -> float:
    """One-sided binomial sign test P(X >= k | n, 0.5)."""
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


def analyse(z, vids, ann, lead=10.0, gap=20.0):
    S = ucf.SNIPPET_SEC
    w, g = int(round(lead / S)), int(round(gap / S))
    out = {}
    norm = np.concatenate([z[f"p__{v.name}"] for v in vids if not v.anomalous])
    for fam, sel in (("all", lambda v: v.anomalous), ("theft", lambda v: v.label in ucf.THEFT)):
        pre, early, during, far, prof = [], [], [], [], []
        for v in vids:
            if not sel(v) or not ann.get(v.name):
                continue
            p = z[f"p__{v.name}"]
            s0 = ann[v.name][0][0] // ucf.SNIPPET_FRAMES
            e0 = -(-ann[v.name][0][1] // ucf.SNIPPET_FRAMES)
            if s0 >= w + g:
                pre.append(p[s0 - w:s0].mean())
                early.append(p[:s0 - w - g].mean())
                during.append(p[s0:e0].mean())
                far.append(p[:s0 - g])
            ks = np.arange(-int(30 / S), int(20 / S) + 1)
            row = np.full(len(ks), np.nan)
            ok = (s0 + ks >= 0) & (s0 + ks < len(p))
            row[ok] = p[s0 + ks[ok]] - np.median(p)
            prof.append(row)
        pre, early, during = map(np.array, (pre, early, during))
        k = int((pre > early).sum())
        far_all = np.concatenate(far) if far else np.zeros(0)
        out[fam] = {
            "videos_with_30s_lead_in": len(pre),
            "mean_score_early": float(early.mean()), "mean_score_last10s": float(pre.mean()),
            "mean_score_during": float(during.mean()),
            "frac_last10s_gt_early": k / max(1, len(pre)), "sign_test_p": sign_test_p(k, len(pre)),
            "scene_bias_auc_far_before_vs_normal": float(roc_auc(np.r_[np.ones(len(far_all)), np.zeros(len(norm))],
                                                                 np.r_[far_all, norm])) if len(far_all) else None,
            "profile_t_s": [float(x) for x in np.arange(-int(30 / S), int(20 / S) + 1) * S],
            "profile": [float(x) for x in np.nanmean(np.array(prof), 0)],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tcn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    sp, ann = ucf.splits(), ucf.read_annotations()
    runs, ana = [], []
    for s in args.seeds:
        runs.append(json.loads((paths.RESULTS / f"cycle10_ucf_{args.tag}_seed{s}.json").read_text()))
        ana.append(analyse(np.load(paths.DATA_ROOT / "cache" / f"ucf_scores_{args.tag}_seed{s}.npz"), sp["test"], ann))

    def ms(vals):
        v = np.array([x for x in vals if x is not None], float)
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}

    summ = {"tag": args.tag, "seeds": args.seeds,
            "frame_auc": ms([r["frame"]["all"]["auc"] for r in runs]),
            "frame_ap": ms([r["frame"]["all"]["ap"] for r in runs]),
            "anomalous_only_auc": ms([r["frame"]["anomalous_videos_only"]["auc"] for r in runs]),
            "theft_auc": ms([r["frame"]["theft_family_plus_normal"]["auc"] for r in runs]),
            "per_class_auc": {c: ms([r["frame"]["per_class_plus_normal"][c]["auc"] for r in runs])
                              for c in runs[0]["frame"]["per_class_plus_normal"]},
            "acc13": ms([r["classification"]["acc13"] for r in runs]),
            "theft_recall": ms([r["classification"]["theft_recall"] for r in runs]),
            "theft_vs_other_acc": ms([r["classification"]["theft_vs_other_acc"] for r in runs]),
            "alarm": {a: {"budget_alpha": float(a),
                          "normal_windows_with_alarm": ms([r["alarm"][a]["false_alarms_normal_test"]["windows_with_alarm"] for r in runs]),
                          "alarm_onsets_per_hour": ms([r["alarm"][a]["false_alarms_normal_test"]["alarm_onsets_per_hour"] for r in runs]),
                          "detected_in_event": ms([r["alarm"][a]["early_warning"]["detected"] for r in runs]),
                          "theft_detected_in_event": ms([r["alarm"][a]["early_warning_theft"]["detected"] for r in runs])}
                      for a in runs[0]["alarm"]},
            "within_video": {fam: {k: ms([a[fam][k] for a in ana]) for k in
                                   ("mean_score_early", "mean_score_last10s", "mean_score_during",
                                    "frac_last10s_gt_early", "sign_test_p", "scene_bias_auc_far_before_vs_normal")}
                             for fam in ("all", "theft")},
            "videos_with_30s_lead_in": {fam: ana[0][fam]["videos_with_30s_lead_in"] for fam in ("all", "theft")}}
    (paths.RESULTS / f"cycle10_ucf_{args.tag}_summary.json").write_text(json.dumps(summ, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    for fam, col in (("all", "#4a9ad0"), ("theft", "#e5735e")):
        P = np.array([a[fam]["profile"] for a in ana])
        t = np.array(ana[0][fam]["profile_t_s"])
        lab = "todas as anomalias" if fam == "all" else "furto / assalto"
        ax.plot(t, P.mean(0), color=col, lw=1.8, label=lab)
        if len(P) > 1:
            ax.fill_between(t, P.min(0), P.max(0), color=col, alpha=0.2, lw=0)
    ax.axvline(0, color="#6f86a3", lw=1, ls="--")
    ax.axhline(0, color="#6f86a3", lw=0.6)
    ax.set_xlabel("segundos em relação ao início anotado")
    ax.set_ylabel("score − mediana do vídeo")
    ax.set_title(f"Score à volta do início da anomalia (UCF-Crime teste, {len(args.seeds)} seeds)")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(paths.REPO_ROOT / "docs" / "figures" / "ucf_onset_profile.png")
    print(json.dumps({k: v for k, v in summ.items() if k not in ("per_class_auc", "alarm")}, indent=1))


if __name__ == "__main__":
    main()
