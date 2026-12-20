"""Cycle 8 (issue #1): random hyperparameter search for the anticipation transformer.

Each configuration is trained with scripts/train_anticipation.py (seed 0, tag hp{i}). The ONLY
selection criterion is the tune-split action MCR@5 after logit adjustment (the max over the tau
grid, itself tuned on the tune split). Validation numbers are recorded for the report, never used
to choose.

Usage: .venv/bin/python scripts/hparam_search.py --n 12
Output: results/cycle8_hparam_search.json
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time

from dss import paths

SPACE = {
    "d-model": [256, 384, 512],
    "layers": [2, 3, 4],
    "dropout": [0.2, 0.3, 0.4],
    "input-dropout": [0.3, 0.5, 0.6],
    "lr": [3e-4, 5e-4, 8e-4],
    "epochs": [60, 80],
    "label-smoothing": [0.1, 0.2],
    "wd": [0.05, 0.1],
}
BASELINE = {"d-model": 256, "layers": 2, "dropout": 0.3, "input-dropout": 0.5, "lr": 5e-4, "epochs": 40,
            "label-smoothing": 0.1, "wd": 0.05}


def run(i: int, cfg: dict, modalities: list[str]) -> dict:
    tag = f"hp{i:02d}"
    cmd = [sys.executable, str(paths.REPO_ROOT / "scripts" / "train_anticipation.py"), "--modalities", *modalities,
           "--tag", tag, "--seed", "0"] + [x for k, v in cfg.items() for x in (f"--{k}", str(v))]
    t0 = time.time()
    log = paths.REPO_ROOT / "logs" / f"train_{tag}.log"
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        return {"tag": tag, "config": cfg, "failed": True, "log": str(log)}
    d = json.loads((paths.RESULTS / f"cycle3_{tag}_seed0.json").read_text())
    la = d["results_tau1"]["logit_adjusted"]["overall"]
    return {"tag": tag, "config": cfg, "minutes": round((time.time() - t0) / 60, 1), "best_epoch": d["best_epoch"],
            "n_params": d["n_params"], "tune_la_action_mcr@5": max(d["logit_adjustment"]["grid"].values()),
            "la_tau": d["logit_adjustment"]["tau"],
            "val": {k: la[f"{k}_mcr@5"] for k in ("verb", "noun", "action")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modalities", nargs="+", default=["rgb", "flow", "obj"])
    args = ap.parse_args()
    rng = random.Random(args.seed)
    configs = [BASELINE | {"epochs": 80}]                 # the cycle-3 model, just trained longer
    seen = {json.dumps(configs[0], sort_keys=True)}
    while len(configs) < args.n:
        cfg = {k: rng.choice(v) for k, v in SPACE.items()}
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    out_path = paths.RESULTS / "cycle8_hparam_search.json"
    runs = []
    for i, cfg in enumerate(configs):
        r = run(i, cfg, args.modalities)
        runs.append(r)
        print(json.dumps(r), flush=True)
        ok = [x for x in runs if not x.get("failed")]
        best = max(ok, key=lambda x: x["tune_la_action_mcr@5"]) if ok else None
        out_path.write_text(json.dumps({"criterion": "tune_la_action_mcr@5", "baseline_cycle3": BASELINE,
                                        "runs": runs, "best": best}, indent=2))
    print("BEST", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
