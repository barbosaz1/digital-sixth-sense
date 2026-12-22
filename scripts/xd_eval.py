"""Cycle 14: videos the model has never seen. Train on UCF-Crime, test on XD-Violence with NO training there.

XD-Violence (Wu et al. ECCV 2020) comes from films, sports, news and CCTV, with other cameras, other events
(riots, car accidents, shootings, fights, explosions, abuse) and 24 fps. We use the CLIP ViT-B/16 test
features that the VadCLIP authors publish (the same extractor as our UCF features) and their frame labels.
This is the honest "never seen in its life" test: nothing from XD is used to train, choose or calibrate.

Usage: .venv/bin/python scripts/xd_eval.py RUN [RUN ...]      (lab runs like scene225_s0, world runs like world_s0)
       .venv/bin/python scripts/xd_eval.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from ucf_lab import make_model  # noqa: E402

from dss import paths  # noqa: E402
from dss.eval.metrics import average_precision, roc_auc  # noqa: E402
from dss.surveillance import alarm, inputs  # noqa: E402

XD = paths.DATA_ROOT / "raw" / "xd_violence"
LISTS = paths.DATA_ROOT / "raw" / "ucf_crime" / "vadclip_repo" / "list"
OUT = paths.RESULTS / "cycle14_xd"
SCORES = paths.DATA_ROOT / "cache" / "xd"          # per-video scores, for ensembles without re-running
SNIP = 16


def videos() -> list[dict]:
    ann = {}
    for line in (LISTS / "annotations.txt").read_text().splitlines():
        p = line.split()
        if p:
            nums = list(map(int, p[1:]))
            ann[p[0]] = list(zip(nums[0::2], nums[1::2]))
    out = []
    root = next(XD.glob("**/XDTestClipFeatures"), None)
    if root is None:
        raise SystemExit(f"unzip XDTestClipFeatures.zip under {XD}")
    by_name: dict[str, list[Path]] = {}
    for f in root.iterdir():                                   # names hold '[', '#', '...': no glob
        if f.suffix == ".npy":
            by_name.setdefault(f.name.rsplit("__", 1)[0], []).append(f)
    for line in (LISTS / "xd_CLIP_rgbtest.csv").read_text().splitlines()[1:]:
        f = Path(line.split(",")[0]).name
        name = f[: -len("__0.npy")]
        crops = sorted(by_name.get(name, []), key=lambda q: int(q.stem.rsplit("__", 1)[1]))
        out.append({"name": name, "files": crops, "anomalous": "label_A" not in name, "segs": ann.get(name, [])})
    return out


def labels(T: int, segs) -> np.ndarray:
    g = np.zeros(T * SNIP, np.float32)
    for s, e in segs:
        g[s:e] = 1.0
    return g


def report(scores: dict[str, np.ndarray], vids) -> dict:
    g = np.concatenate([labels(len(scores[v["name"]]), v["segs"]) for v in vids])
    s = np.concatenate([np.repeat(scores[v["name"]], SNIP) for v in vids])
    an = [v for v in vids if v["anomalous"]]
    ga = np.concatenate([labels(len(scores[v["name"]]), v["segs"]) for v in an])
    sa = np.concatenate([np.repeat(scores[v["name"]], SNIP) for v in an])
    return {"auc": float(roc_auc(g, s)), "ap": float(average_precision(g, s)), "auc_anomalous_only": float(roc_auc(ga, sa)),
            "video_auc": float(roc_auc([v["anomalous"] for v in vids], [scores[v["name"]].max() for v in vids])),
            "videos": len(vids)}


@torch.no_grad()
def score_lab(run: str, vids, crops, cut: float = 0.0) -> dict[str, np.ndarray]:
    ck = torch.load(paths.DATA_ROOT / "checkpoints" / "lab" / f"{run}.pt", map_location="cuda", weights_only=False)
    a = argparse.Namespace(**ck["args"])
    model = make_model(a, ck["in_dim"]).cuda().eval()
    model.load_state_dict(ck["state"])
    text = inputs.load_text() if a.text else None
    out = {}
    for v in vids:
        ps = []
        for f in [v["files"][c] for c in crops if c < len(v["files"])]:
            x = torch.from_numpy(inputs.build(np.load(f).astype(np.float32), a.scene, text, cut))[None].cuda()
            ps.append(torch.sigmoid(model(x)[0][0]))
        out[v["name"]] = alarm.causal_smooth(torch.stack(ps).mean(0).cpu().numpy(), 3)
    return out


@torch.no_grad()
def score_world(run: str, vids, crops, j: int) -> dict[str, np.ndarray]:
    from ucf_world import WorldNet, norm, surprise
    ck = torch.load(paths.DATA_ROOT / "checkpoints" / "world" / f"{run}.pt", map_location="cuda", weights_only=False)
    a = ck["args"]
    model = WorldNet(ck["in_dim"], len(ck["steps"]), ck["steps"], a["d_model"], tuple(a["dilations"]),
                     a["dropout"], a["input_dropout"]).cuda().eval()
    model.load_state_dict(ck["state"])
    out = {}
    for v in vids:
        vs, xs = [], []
        for f in [v["files"][c] for c in crops if c < len(v["files"])]:
            xn = norm(np.load(f).astype(np.float32))
            vi, _ = model(torch.from_numpy(inputs.build(xn * 10.0, a["scene"], None))[None].cuda())
            vs.append(vi[0])
            xs.append(xn)
        vis = torch.nn.functional.normalize(torch.stack(vs).mean(0), dim=-1).cpu().numpy()
        out[v["name"]] = surprise(vis, norm(np.mean(xs, 0)), ck["steps"])[:, j]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--crops", type=int, nargs="+", default=[0])
    ap.add_argument("--cut", type=float, default=None, help="test-time shot-cut restart of the scene memory (default: as trained)")
    a = ap.parse_args()
    runs = a.runs
    if a.all:
        runs = sorted(p.stem for p in (paths.DATA_ROOT / "checkpoints" / "lab").glob("*.pt") if "smoke" not in p.stem)
    vids = videos()
    OUT.mkdir(parents=True, exist_ok=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    for run in runs:
        if (paths.DATA_ROOT / "checkpoints" / "world" / f"{run}.pt").exists():
            for j, h in enumerate(("2s", "5s", "10s")):
                r = report(score_world(run, vids, a.crops, j), vids)
                (OUT / f"{run}_surprise{h}.json").write_text(json.dumps(r, indent=1))
                print(f"{run}_surprise{h:4s}", json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
        else:
            ck_cut = torch.load(paths.DATA_ROOT / "checkpoints" / "lab" / f"{run}.pt", map_location="cpu",
                                weights_only=False)["args"].get("cut", 0.0)
            cut = ck_cut if a.cut is None else a.cut
            tag = f"{run}_cut{cut:g}" if cut != ck_cut else run
            sc = score_lab(run, vids, a.crops, cut)
            np.savez_compressed(SCORES / f"{tag}.npz", **sc)
            r = report(sc, vids)
            (OUT / f"{tag}.json").write_text(json.dumps(r, indent=1))
            print(f"{tag:22s}", json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)


if __name__ == "__main__":
    main()
