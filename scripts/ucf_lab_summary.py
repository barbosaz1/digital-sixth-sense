"""Table of the lab runs on DEV (mean ± sd over seeds), and ensembles of their saved scores.

    .venv/bin/python scripts/ucf_lab_summary.py                      # dev table
    .venv/bin/python scripts/ucf_lab_summary.py --ens base:0,1,2     # dev metrics of an ensemble
    .venv/bin/python scripts/ucf_lab_summary.py --final RUN ...      # the final split (only at the end)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ucf_lab import CACHE, OUT, dev_final, metrics  # noqa: E402

from dss.surveillance import alarm, ucf  # noqa: E402

COLS = [("auc", "AUC"), ("auc_anomalous_only", "ano-only"), ("auc_theft", "theft"), ("ap", "AP"),
        ("antic_within_5s_from_p", "pre5 p"), ("antic_within_5s_head", "pre5 head"), ("antic_within_10s_head", "pre10 head")]


def table(part: str) -> None:
    runs = defaultdict(list)
    for f in sorted(OUT.glob("*.json")):
        r = json.loads(f.read_text())
        if r["name"] != "smoke":
            runs[r["name"]].append(r[part])
    print(f"{'run':22s} n  " + "  ".join(f"{c:>13s}" for _, c in COLS))
    for name, rs in sorted(runs.items(), key=lambda kv: -np.mean([r["auc"] for r in kv[1]])):
        cells = []
        for k, _ in COLS:
            v = [r[k] for r in rs if r.get(k) is not None]
            cells.append(f"{np.mean(v):.4f}±{np.std(v):.3f}" if v else f"{'—':>13s}")
        print(f"{name:22s} {len(rs)}  " + "  ".join(f"{c:>13s}" for c in cells))


def ensemble(spec: str, part: str) -> dict:
    dv, fin = dev_final()
    vids = dv if part == "dev" else fin
    members = []
    for item in spec.split("+"):
        name, seeds = item.split(":")
        members += [np.load(CACHE / f"{name}_s{s}.npz") for s in seeds.split(",")]
    ann = ucf.read_annotations()
    scores = {}
    for v in vids:
        p = np.mean([m[f"p__{v.name}"] for m in members], 0)
        hs = [m[f"h__{v.name}"] for m in members if f"h__{v.name}" in m]
        scores[v.name] = {"p": alarm.causal_smooth(p, 3), "raw": p, "cls": None,
                          "ahead": np.mean(hs, 0) if len(hs) == len(members) else None}
    H = [5.0, 10.0][: scores[vids[0].name]["ahead"].shape[1]] if scores[vids[0].name]["ahead"] is not None else []
    return metrics(scores, vids, ann, H)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens", nargs="*", default=[])
    ap.add_argument("--final", action="store_true", help="report the FINAL split (end of the cycle only)")
    a = ap.parse_args()
    part = "final" if a.final else "dev"
    if not a.ens:
        table(part)
    for spec in a.ens:
        m = ensemble(spec, part)
        print(spec, part, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}))


if __name__ == "__main__":
    main()
