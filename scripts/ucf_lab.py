"""Cycles 13-14 (issues #12, #13): experiments to improve CCTV anomaly detection and to anticipate events.

Protocol (the user's rule: choices on held-out data, the final test read once):
  train / tune / cal  as in cycle 10 (tune: video labels only, ~0.98 video AUC, too saturated to choose)
  dev   = 30 % of the official test videos, stratified by class (frame labels)  -> every choice
  final = the other 70 %                                                          -> read at the end
This script prints DEV metrics only. Final metrics are written to the JSON for the end of the cycle.

Options:
  --scene TAU ...  add x_t - EMA(x) of the camera's past (scene normalisation); several = multi-scale
  --text           add CLIP text-prompt similarities
  --k-div N        MIL top-k = len / N
  --dilations ...  receptive field
  --noncausal      the teacher (sees the future; not usable live, used to make targets)
  --teacher RUN    distil a teacher's snippet scores into this causal model (+ anticipation targets)
  --fold i --nfolds K   teacher cross-fitting: train without fold i, score only fold i (targets on unseen videos)
  --monotone       anticipation horizons as a discrete hazard (P within 5 s <= P within 10 s)
  --wema DECAY     evaluate an exponential moving average of the weights (steadier, less epoch picking)
  --ahead H ...    anticipation horizons in seconds: "an anomaly is under way within the next H s"
  --tta 0 5        test crops averaged (0 = centre, 5 = centre mirrored, the official test crop)

Usage: .venv/bin/python scripts/ucf_lab.py --name base --seed 0
Output: results/cycle13_lab/{name}_s{seed}.json, data/checkpoints/lab/{name}_s{seed}.pt,
        data/cache/lab/{name}_s{seed}.npz (dev+final scores per video, for ensembles)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dss import paths
from dss.eval.metrics import average_precision, roc_auc
from dss.surveillance import alarm, inputs, ucf
from dss.surveillance.model import CausalAnomalyNet, mil_losses

OUT = paths.RESULTS / "cycle13_lab"
CK = paths.DATA_ROOT / "checkpoints" / "lab"
CACHE = paths.DATA_ROOT / "cache" / "lab"


def dev_final(seed: int = 0, frac: float = 0.3) -> tuple[list[ucf.Video], list[ucf.Video]]:
    test = ucf.splits()["test"]
    rng = np.random.default_rng(seed)
    dev, fin = [], []
    for lab in sorted({v.label for v in test}):
        g = sorted((v for v in test if v.label == lab), key=lambda v: v.name)
        idx = rng.permutation(len(g))
        n = int(round(frac * len(g)))
        dev += [g[i] for i in idx[:n]]
        fin += [g[i] for i in idx[n:]]
    return dev, fin


def crop_file(v: ucf.Video, crop: int) -> Path:
    f = str(v.files[0])
    return Path(f.rsplit("__", 1)[0] + f"__{crop}.npy")


def load_crop(v: ucf.Video, crop: int) -> np.ndarray:
    return np.load(crop_file(v, crop)).astype(np.float32)


def ahead_targets(p: np.ndarray, steps: list[int]) -> np.ndarray:
    """y[t, j] = max p over (t, t + steps[j]]: is something abnormal under way within the next H?"""
    T = len(p)
    out = np.zeros((T, len(steps)), np.float32)
    for j, h in enumerate(steps):
        pad = np.concatenate([p[1:], np.full(h, -np.inf, np.float32)])
        m = np.lib.stride_tricks.sliding_window_view(pad, h)[:T].max(1)       # m[t] = max p[t+1 : t+1+h]
        out[:, j] = np.where(np.isinf(m), p, m)                                # last snippet: itself
    return out


class Clips(Dataset):
    def __init__(self, vids, args, text, teacher, seed):
        self.vids, self.a, self.text, self.teacher = vids, args, text, teacher
        self.rng = np.random.default_rng(seed)
        self.steps = [int(round(h / ucf.SNIPPET_SEC)) for h in args.ahead]

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, i):
        v = self.vids[i]
        crop = int(self.rng.integers(len(v.files)))
        x = inputs.build(ucf.load(v, crop), self.a.scene, self.text, getattr(self.a, "cut", 0.0))
        T = len(x)
        tp = self.teacher[v.name][crop] if self.teacher is not None else np.zeros(T, np.float32)
        tp = tp[:T] if len(tp) >= T else np.pad(tp, (0, T - len(tp)))
        ah = ahead_targets(tp, self.steps) if self.steps else np.zeros((T, 0), np.float32)
        idx = np.arange(T)
        if T > self.a.max_len:
            if v.anomalous:
                idx = np.linspace(0, T - 1, self.a.max_len).round().astype(int)
            else:
                s = int(self.rng.integers(T - self.a.max_len + 1))
                idx = idx[s:s + self.a.max_len]
        cls = ucf.CLASSES.index(v.label) if v.anomalous else -1
        return torch.from_numpy(x[idx]), float(v.anomalous), cls, torch.from_numpy(tp[idx]), torch.from_numpy(ah[idx])


def reseed(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2**32)


def collate(batch):
    xs, ys, cs, tps, ahs = zip(*batch)
    lens = torch.tensor([len(x) for x in xs])
    T = int(lens.max())
    X = torch.zeros(len(xs), T, xs[0].shape[1])
    TP = torch.zeros(len(xs), T)
    AH = torch.zeros(len(xs), T, ahs[0].shape[1])
    for i in range(len(xs)):
        n = len(xs[i])
        X[i, :n], TP[i, :n], AH[i, :n] = xs[i], tps[i], ahs[i]
    return X, lens, torch.tensor(ys), torch.tensor(cs), TP, AH


def make_model(a, in_dim: int) -> CausalAnomalyNet:
    zs = {}
    if getattr(a, "zs_anchor", False):
        d = np.load(inputs.TEXT_FILE, allow_pickle=True)
        zs = {"zs_text": torch.from_numpy(d["emb"]), "zs_normal": torch.from_numpy(d["names"] == "Normal")}
    return CausalAnomalyNet(in_dim=in_dim, d=a.d_model, dropout=a.dropout, input_dropout=a.input_dropout,
                            dilations=tuple(a.dilations), causal=not a.noncausal, n_ahead=len(a.ahead),
                            monotone=getattr(a, "monotone", False), **zs)


def fold_of(v: ucf.Video, nfolds: int) -> int:
    """Deterministic fold for teacher cross-fitting (stable across runs, independent of list order)."""
    import zlib
    return zlib.crc32(v.name.encode()) % nfolds


@torch.no_grad()
def score(model, vids, a, text, dev, crops, smooth=3):
    model.eval()
    out = {}
    for v in vids:
        ps, cs, hs = [], [], []
        for c in crops:
            x = torch.from_numpy(inputs.build(load_crop(v, c), a.scene, text, getattr(a, "cut", 0.0)))[None].to(dev)
            an, cl, ah = model(x, with_ahead=True)
            ps.append(torch.sigmoid(an[0]))
            cs.append(torch.softmax(cl[0], -1))
            if ah is not None:
                hs.append(torch.sigmoid(ah[0]))
        p = torch.stack(ps).mean(0).cpu().numpy()
        out[v.name] = {"p": alarm.causal_smooth(p, smooth) if smooth else p, "raw": p,
                       "cls": torch.stack(cs).mean(0).cpu().numpy(),
                       "ahead": torch.stack(hs).mean(0).cpu().numpy() if hs else None}
    return out


def frame_auc(scores, vids, ann, key="p"):
    g, s = [], []
    for v in vids:
        p = scores[v.name][key]
        g.append(ucf.frame_labels(len(p), ann.get(v.name, [])))
        s.append(np.repeat(p, ucf.SNIPPET_FRAMES))
    g, s = np.concatenate(g), np.concatenate(s)
    return (float(roc_auc(g, s)), float(average_precision(g, s))) if 0 < g.mean() < 1 else (None, None)


def within_video_anticipation(series: dict[str, np.ndarray], vids, ann, horizon_s: float, gap_s: float = 0.0):
    """Mean over anomalous videos of AUC( snippets in [onset-H, onset) vs snippets before onset-H-gap ).
    Same video, same camera: scene bias cancels. 0.5 = no anticipation."""
    h, gap = int(round(horizon_s / ucf.SNIPPET_SEC)), int(round(gap_s / ucf.SNIPPET_SEC))
    aucs = []
    for v in vids:
        segs = ann.get(v.name, [])
        if not v.anomalous or not segs:
            continue
        s0 = segs[0][0] // ucf.SNIPPET_FRAMES
        x = series[v.name]
        pos = x[max(0, s0 - h):s0]
        neg = x[:max(0, s0 - h - gap)]
        if len(pos) >= h // 2 and len(neg) >= h:
            aucs.append(roc_auc(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
    return (float(np.mean(aucs)) if aucs else None), len(aucs)


def pre_onset_vs_normal(series, vids, ann, horizon_s):
    """Global AUC: [onset-H, onset) of anomalous videos vs all snippets of normal videos (scene-biased)."""
    h = int(round(horizon_s / ucf.SNIPPET_SEC))
    pos, neg = [], []
    for v in vids:
        x = series[v.name]
        if not v.anomalous:
            neg.append(x)
        elif ann.get(v.name):
            s0 = ann[v.name][0][0] // ucf.SNIPPET_FRAMES
            if s0 >= h:
                pos.append(x[s0 - h:s0])
    if not pos:
        return None
    y = np.r_[np.ones(sum(map(len, pos))), np.zeros(sum(map(len, neg)))]
    return float(roc_auc(y, np.concatenate(pos + neg)))


def metrics(scores, vids, ann, ahead_s):
    normals = [v for v in vids if not v.anomalous]
    m = {}
    m["auc"], m["ap"] = frame_auc(scores, vids, ann)
    m["auc_anomalous_only"], _ = frame_auc(scores, [v for v in vids if v.anomalous], ann)
    m["auc_theft"], _ = frame_auc(scores, [v for v in vids if v.label in ucf.THEFT] + normals, ann)
    m["video_auc"] = float(roc_auc([v.anomalous for v in vids], [scores[v.name]["p"].max() for v in vids]))
    p = {k: s["p"] for k, s in scores.items()}
    for H in (5.0, 10.0):
        m[f"antic_within_{int(H)}s_from_p"], m["antic_videos"] = within_video_anticipation(p, vids, ann, H)
        m[f"antic_vs_normal_{int(H)}s_from_p"] = pre_onset_vs_normal(p, vids, ann, H)
    for j, H in enumerate(ahead_s):
        if scores[vids[0].name]["ahead"] is None:
            break
        hs = {k: s["ahead"][:, j] for k, s in scores.items()}
        m[f"antic_within_{H:g}s_head"], _ = within_video_anticipation(hs, vids, ann, H)
        m[f"antic_vs_normal_{H:g}s_head"] = pre_onset_vs_normal(hs, vids, ann, H)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--input-dropout", type=float, default=0.2)
    ap.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--k-div", type=int, default=16)
    ap.add_argument("--scene", type=float, nargs="*", default=[], help="EMA time constants in snippets (none = off)")
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--cut", type=float, default=0.0, help="restart the scene memory at shot cuts (cos < cut)")
    ap.add_argument("--noncausal", action="store_true")
    ap.add_argument("--teacher", nargs="*", default=[], help="lab run names (with _s{seed}) whose scores become targets")
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--nfolds", type=int, default=0)
    ap.add_argument("--monotone", action="store_true")
    ap.add_argument("--zs-anchor", action="store_true", help="start the anomaly logit at CLIP zero-shot, learn a correction")
    ap.add_argument("--wema", type=float, default=0.0)
    ap.add_argument("--kd", type=float, default=1.0, help="weight of the distillation loss")
    ap.add_argument("--ahead", type=float, nargs="*", default=[])
    ap.add_argument("--tta", type=int, nargs="+", default=[5])
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    sp = ucf.splits(seed=0)
    dv, fin = dev_final()
    ann = ucf.read_annotations()
    text = inputs.load_text() if args.text else None
    D = inputs.in_dim(args.scene, text)

    teacher = None
    if args.teacher:
        teacher = {}
        for t in args.teacher:
            tf = CACHE / f"{t}_train_scores.npz"
            if not tf.exists():
                raise SystemExit(f"missing {tf}: run that teacher with --noncausal first")
            teacher.update(np.load(tf, allow_pickle=True)["scores"].item())
        miss = [v.name for v in sp["train"] if v.name not in teacher]
        if miss:
            raise SystemExit(f"teacher scores missing for {len(miss)} training videos (e.g. {miss[0]})")

    import dss.surveillance.model as M
    M.topk_k = lambda lengths: torch.clamp(lengths // args.k_div, min=1)

    train = sp["train"]
    if args.nfolds:
        train = [v for v in train if fold_of(v, args.nfolds) != args.fold]
    tr_n = [v for v in train if not v.anomalous]
    tr_a = [v for v in train if v.anomalous]
    mk = lambda vids, s: DataLoader(Clips(vids, args, text, teacher, s), batch_size=args.batch, shuffle=True,
                                    collate_fn=collate, num_workers=4, drop_last=True, persistent_workers=True,
                                    prefetch_factor=1, timeout=300,   # less shared memory; a dead worker fails, not hangs
                                    worker_init_fn=reseed)
    dl_n, dl_a = mk(tr_n, args.seed), mk(tr_a, args.seed + 1000)
    model = make_model(args, D).to(dev)
    wema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.wema)) if args.wema else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl_a), pct_start=0.1)
    best, hist, t0 = {"key": -1}, [], time.time()
    for ep in range(args.epochs):
        model.train()
        it_n = iter(dl_n)
        tot = 0.0
        for Xa, La, Ya, Ca, TPa, AHa in dl_a:
            try:
                Xn, Ln, Yn, Cn, TPn, AHn = next(it_n)
            except StopIteration:
                it_n = iter(dl_n)
                Xn, Ln, Yn, Cn, TPn, AHn = next(it_n)
            T = max(Xa.shape[1], Xn.shape[1])
            p2 = lambda X: F.pad(X, (0, T - X.shape[1]))
            p3 = lambda X: F.pad(X, (0, 0, 0, T - X.shape[1]))
            X = torch.cat([p3(Xa), p3(Xn)]).to(dev)
            L, Y, C = torch.cat([La, Ln]).to(dev), torch.cat([Ya, Yn]).to(dev), torch.cat([Ca, Cn]).to(dev)
            TP, AH = torch.cat([p2(TPa), p2(TPn)]).to(dev), torch.cat([p3(AHa), p3(AHn)]).to(dev)
            a, c, h = model(X, with_ahead=True)
            loss = mil_losses(a, c, L, Y, C)
            total = loss["total"]
            mask = (torch.arange(T, device=dev)[None] < L[:, None]).float()
            if teacher is not None:
                kd = F.binary_cross_entropy_with_logits(a, TP, reduction="none")
                total = total + args.kd * (kd * mask).sum() / mask.sum()
            if h is not None:
                ah = F.binary_cross_entropy_with_logits(h, AH, reduction="none").mean(-1)
                total = total + (ah * mask).sum() / mask.sum()
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if wema is not None:
                wema.update_parameters(model)
            tot += float(total.detach())
        net = wema.module if wema is not None else model
        s_dev = score(net, dv, args, text, dev, args.tta)
        m = metrics(s_dev, dv, ann, args.ahead)
        key = m["auc"]
        hist.append({"epoch": ep, "loss": tot / len(dl_a), **{k: m[k] for k in ("auc", "auc_anomalous_only", "auc_theft")}})
        print(f"[{args.name} s{args.seed}] ep {ep:2d} loss {tot / len(dl_a):.4f} dev AUC {m['auc']:.4f} "
              f"ano-only {m['auc_anomalous_only']:.4f} theft {m['auc_theft']:.4f}", flush=True)
        if key > best["key"]:
            best = {"key": key, "epoch": ep, "state": {k: v.detach().clone() for k, v in net.state_dict().items()}}
    last = {k: m[k] for k in ("auc", "auc_anomalous_only", "auc_theft", "ap")}
    model.load_state_dict(best["state"])

    s_dev = score(model, dv, args, text, dev, args.tta)
    s_fin = score(model, fin, args, text, dev, args.tta)
    s_cal = score(model, sp["cal"], args, text, dev, args.tta)
    window = int(round(60 / ucf.SNIPPET_SEC))
    cal_max = alarm.window_maxima([s_cal[v.name]["p"] for v in sp["cal"]], window)
    res = {"name": args.name, "seed": args.seed, "args": vars(args), "best_epoch": best["epoch"],
           "minutes": round((time.time() - t0) / 60, 1), "history": hist, "in_dim": D, "dev_last_epoch": last,
           "dev": metrics(s_dev, dv, ann, args.ahead), "final": metrics(s_fin, fin, ann, args.ahead),
           "dev_videos": len(dv), "final_videos": len(fin)}
    for part, s, vids in (("dev", s_dev, dv), ("final", s_fin, fin)):
        normals = [s[v.name]["p"] for v in vids if not v.anomalous]
        res[part]["normal_time_in_alarm"] = {str(al): float(np.mean(np.concatenate(normals) > alarm.threshold(cal_max, al)))
                                             for al in (0.02, 0.05, 0.2)}
    OUT.mkdir(parents=True, exist_ok=True)
    CK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = f"{args.name}_s{args.seed}"
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1))
    torch.save({"state": best["state"], "args": vars(args), "in_dim": D}, CK / f"{tag}.pt")
    flat = {}
    for s in (s_dev, s_fin, s_cal):
        for k, r in s.items():
            flat[f"p__{k}"] = r["raw"]
            flat[f"c__{k}"] = r["cls"].astype(np.float16)
            if r["ahead"] is not None:
                flat[f"h__{k}"] = r["ahead"]
    np.savez_compressed(CACHE / f"{tag}.npz", **flat)
    d = res["dev"]
    print("DEV", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}))

    if args.noncausal:                   # teacher targets for every training video and every crop
        s_all = {}
        model.eval()
        with torch.no_grad():
            for v in (sp["train"] if not args.nfolds else [v for v in sp["train"] if fold_of(v, args.nfolds) == args.fold]):
                rows = []
                for c in range(len(v.files)):
                    x = torch.from_numpy(inputs.build(ucf.load(v, c), args.scene, text, args.cut))[None].to(dev)
                    rows.append(torch.sigmoid(model(x)[0][0]).cpu().numpy().astype(np.float32))
                s_all[v.name] = rows
        np.savez_compressed(CACHE / f"{tag}_train_scores.npz", scores=np.array(s_all, dtype=object))
        print("teacher scores saved", flush=True)


if __name__ == "__main__":
    main()
