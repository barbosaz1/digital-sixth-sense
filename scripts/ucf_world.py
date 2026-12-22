"""Cycle 14 (issue #13): the sixth sense on CCTV. A causal world model in CLIP space.

From the past snippets of one camera (CLIP ViT-B/16 image embeddings), predict:
  vis_H  how the scene will look H seconds ahead (the mean CLIP embedding of (t, t+H])
  txt_H  what will be happening at t+H, as a CLIP *text* embedding (trained on UCA captions)
  txt_0  what is happening now (same head family, used as a baseline and for display)
and, for free, a label-free "strange behaviour" signal:
  surprise_H(t) = 1 - cos( vis_H predicted at t-H , what really came in (t-H, t] )

Reading txt_H against any sentence gives an open-vocabulary forecast ("a man will take the bag").
Nothing here looks at the future at run time: the score at t uses snippets <= t only.

Benchmarks printed (split = tune for choices, dev for the report, final only at the end):
  what-next retrieval: at time t, rank the caption that will be active at t+H
     within the same video (which of this video's events comes next) and among all captions of the split;
     "transition" = only times where the event at t+H differs from the event at t (true forecasting).
     Baselines: zero-shot CLIP of the present frame, and our own present head txt_0 (copy the present).
  visual forecast: cos(prediction, real future) vs copying the present.
  surprise: frame AUC against the anomaly annotations, and whether it rises before the onset.

Usage: .venv/bin/python scripts/ucf_world.py --name world --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from ucf_lab import dev_final, frame_auc, within_video_anticipation  # noqa: E402

from dss import paths  # noqa: E402
from dss.eval.metrics import roc_auc  # noqa: E402
from dss.surveillance import inputs, ucf  # noqa: E402
from dss.surveillance.model import CausalBlock  # noqa: E402

OUT = paths.RESULTS / "cycle14_world"
CK = paths.DATA_ROOT / "checkpoints" / "world"
CACHE = paths.DATA_ROOT / "cache" / "world"
TEXT = paths.DATA_ROOT / "cache" / "uca_text.npz"


# ----------------------------------------------------------------------------------------------- captions
class Captions:
    """UCA captions in CLIP text space, and for every snippet of a video the caption active at that time."""

    def __init__(self):
        z = np.load(TEXT)
        self.emb = z["emb"]
        self.sent = z["sentence"]
        self.by_video: dict[str, np.ndarray] = {}
        vid, st, en = z["video"], z["start"], z["end"]
        order = np.argsort(vid, kind="stable")
        for name in np.unique(vid):
            self.by_video[str(name)] = order[np.searchsorted(vid[order], name, "left"):np.searchsorted(vid[order], name, "right")]
        self.start, self.end = st, en

    def at(self, name: str, T: int) -> np.ndarray:
        """cap[t] = id of the caption whose interval holds the centre of snippet t (latest start wins), or -1."""
        cap = np.full(T, -1, np.int64)
        ids = self.by_video.get(name)
        if ids is None:
            return cap
        tc = (np.arange(T) + 0.5) * ucf.SNIPPET_SEC
        for i in sorted(ids, key=lambda i: self.start[i]):
            cap[(tc >= self.start[i]) & (tc < self.end[i])] = i
        return cap


def norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def future_mean(xn: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """y[t] = normalised mean of xn[t+1 : t+h+1]; valid[t] = the whole window exists."""
    T = len(xn)
    c = np.concatenate([np.zeros((1, xn.shape[1]), np.float32), np.cumsum(xn, 0)])
    y = np.zeros_like(xn)
    valid = np.arange(T) + h < T
    t = np.arange(T)[valid]
    y[valid] = norm(c[t + h + 1] - c[t + 1])
    return y, valid


# ----------------------------------------------------------------------------------------------- model
def past_mean(xn: torch.Tensor, h: int) -> torch.Tensor:
    """Causal anchor: normalised mean of xn[t-h+1 .. t] (fewer at the start). xn (B, T, E)."""
    c = torch.cumsum(xn, 1)
    prev = F.pad(c, (0, 0, h, 0))[:, :-h] if h else torch.zeros_like(c)
    return F.normalize(c - prev, dim=-1)


class WorldNet(nn.Module):
    """Residual world model. CLIP embeddings of one camera barely move in 10 s (cos ~0.98 with the present),
    so every head predicts a *correction* on top of an anchor: the recent past for the visual future,
    and the present frame for the text heads (which then start exactly at zero-shot CLIP and learn from there).
    The correction layers start at zero: before training, the model is the copy-the-present baseline."""

    def __init__(self, in_dim: int, n_h: int, steps=(4, 9, 19), d: int = 384, dilations=(1, 2, 4, 8, 16, 32),
                 dropout: float = 0.2, input_dropout: float = 0.1, emb: int = 512):
        super().__init__()
        self.n_h, self.emb, self.steps = n_h, emb, tuple(steps)
        self.inp = nn.Sequential(nn.Dropout(input_dropout), nn.Linear(in_dim, d))
        self.blocks = nn.ModuleList(CausalBlock(d, 3, dl, dropout, True) for dl in dilations)
        self.norm = nn.LayerNorm(d)
        self.vis = nn.Linear(d, emb * n_h)
        self.txt = nn.Linear(d, emb * (n_h + 1))                 # index 0 = now, then each horizon
        for lin in (self.vis, self.txt):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))
        self.receptive_field = 1 + 2 * sum(dilations)

    def forward(self, x):
        xn = F.normalize(x[..., :self.emb], dim=-1)               # the present CLIP frame (first block of inputs)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        B, T, _ = h.shape
        anchors = torch.stack([past_mean(xn, s) for s in self.steps], 2)                 # (B, T, nH, E)
        vis = F.normalize(anchors + self.vis(h).view(B, T, self.n_h, self.emb), dim=-1)
        txt = F.normalize(xn[:, :, None] + self.txt(h).view(B, T, self.n_h + 1, self.emb), dim=-1)
        return vis, txt


# ----------------------------------------------------------------------------------------------- data
class Seqs(Dataset):
    def __init__(self, vids, caps: Captions, steps, scene, max_len, seed):
        self.vids, self.caps, self.steps, self.scene, self.max_len = vids, caps, steps, scene, max_len
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, i):
        v = self.vids[i]
        raw = ucf.load(v, int(self.rng.integers(len(v.files))))
        T = len(raw)
        xn = norm(raw)
        x = inputs.build(xn * 10.0, self.scene, None)          # inputs at the usual scale
        cap = self.caps.at(v.name, T)
        ys, vs, cs = [], [], [cap]
        for h in self.steps:
            y, ok = future_mean(xn, h)
            ys.append(y)
            vs.append(ok)
            c = np.full(T, -1, np.int64)
            if T > h:
                c[:T - h] = cap[h:]
            cs.append(c)
        s = 0
        if T > self.max_len:
            s = int(self.rng.integers(T - self.max_len + 1))
        sl = slice(s, s + self.max_len)
        own = self.caps.by_video.get(v.name, np.zeros(0, np.int64))
        return (torch.from_numpy(x[sl]), torch.from_numpy(np.stack(ys, 1)[sl]), torch.from_numpy(np.stack(vs, 1)[sl]),
                torch.from_numpy(np.stack(cs, 1)[sl]), torch.from_numpy(own.astype(np.int64)))


def collate(batch):
    T = max(len(b[0]) for b in batch)
    B = len(batch)
    X = torch.zeros(B, T, batch[0][0].shape[1])
    Y = torch.zeros(B, T, *batch[0][1].shape[1:])
    V = torch.zeros(B, T, batch[0][2].shape[1], dtype=torch.bool)
    C = torch.full((B, T, batch[0][3].shape[1]), -1, dtype=torch.long)
    O = torch.full((B, max(1, max(len(b[4]) for b in batch))), -1, dtype=torch.long)
    for i, (x, y, v, c, o) in enumerate(batch):
        n = len(x)
        X[i, :n], Y[i, :n], V[i, :n], C[i, :n] = x, y, v, c
        O[i, :len(o)] = o
    return X, Y, V, C, O


def reseed(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2**32)


def info_nce(pred, tgt, scale):
    """pred, tgt (P, E) normalised; the positive of row i is tgt i."""
    logits = scale * pred @ tgt.T
    return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))


# ----------------------------------------------------------------------------------------------- eval
@torch.no_grad()
def run_videos(model, vids, args, dev, crops):
    model.eval()
    out = {}
    for v in vids:
        vs, ts, xs = [], [], []
        for c in crops:
            raw = ucf.load(v, c)
            xn = norm(raw)
            x = torch.from_numpy(inputs.build(xn * 10.0, args.scene, None))[None].to(dev)
            vi, tx = model(x)
            vs.append(vi[0])
            ts.append(tx[0])
            xs.append(xn)
        vis = F.normalize(torch.stack(vs).mean(0), dim=-1).cpu().numpy()
        txt = F.normalize(torch.stack(ts).mean(0), dim=-1).cpu().numpy()
        out[v.name] = {"vis": vis, "txt": txt, "x": norm(np.mean(xs, 0))}
    return out


def surprise(vis: np.ndarray, xn: np.ndarray, steps) -> np.ndarray:
    """s[t, j] = 1 - cos(vis_j predicted at t-h, real mean of (t-h, t]); 0 before enough past exists."""
    T = len(xn)
    s = np.zeros((T, len(steps)), np.float32)
    for j, h in enumerate(steps):
        if T <= h:
            continue
        y, ok = future_mean(xn, h)                              # y[t'] = mean (t', t'+h]
        t0 = np.arange(T - h)[ok[:T - h]]
        s[t0 + h, j] = 1.0 - np.sum(vis[t0, j] * y[t0], -1)
    return s


def evaluate(res, vids, caps: Captions, steps, H, ann=None):
    m = {}
    pool = np.unique(np.concatenate([caps.by_video[v.name] for v in vids if v.name in caps.by_video]))
    E = caps.emb
    E_pool = E[pool]
    pos_in_pool = {int(c): i for i, c in enumerate(pool)}
    for j, (h, hs) in enumerate(zip(steps, H)):
        acc = {k: {"w1": [], "w1_tr": [], "g5": [], "g5_tr": [], "mrr": []} for k in ("zs_now", "head_now", "ours")}
        chance = []
        cos_ours, cos_copy = [], []
        for v in vids:
            r = res[v.name]
            T = len(r["x"])
            cap = caps.at(v.name, T)
            y, ok = future_mean(r["x"], h)
            cos_ours.append(np.sum(r["vis"][ok, j] * y[ok], -1))
            cos_copy.append(np.sum(r["x"][ok] * y[ok], -1))
            if v.name not in caps.by_video or T <= h:
                continue
            fut = np.full(T, -1)
            fut[:T - h] = cap[h:]
            t = np.where(fut >= 0)[0]
            if not len(t):
                continue
            own = caps.by_video[v.name]
            preds = {"zs_now": r["x"][t], "head_now": r["txt"][t, 0], "ours": r["txt"][t, j + 1]}
            trans = cap[t] != fut[t]
            chance.append(np.full(int(trans.sum()), 1.0 / len(own)))
            for k, p in preds.items():
                sw = p @ E[own].T                                          # (n, own)
                true_w = np.array([np.where(own == c)[0][0] for c in fut[t]])
                rank_w = (sw > sw[np.arange(len(t)), true_w][:, None]).sum(1)
                sg = p @ E_pool.T
                true_g = np.array([pos_in_pool[int(c)] for c in fut[t]])
                rank_g = (sg > sg[np.arange(len(t)), true_g][:, None]).sum(1)
                a = acc[k]
                a["w1"].append(rank_w == 0)
                a["w1_tr"].append((rank_w == 0)[trans])
                a["g5"].append(rank_g < 5)
                a["g5_tr"].append((rank_g < 5)[trans])
                a["mrr"].append(1.0 / (1 + rank_w))
        for k, a in acc.items():
            for q, lst in a.items():
                cat = np.concatenate(lst) if lst else np.array([])
                m[f"{k}_{q}_{hs:g}s"] = float(cat.mean()) if len(cat) else None
        m[f"chance_w1_tr_{hs:g}s"] = float(np.concatenate(chance).mean())
        m[f"vis_cos_ours_{hs:g}s"] = float(np.concatenate(cos_ours).mean())
        m[f"vis_cos_copy_{hs:g}s"] = float(np.concatenate(cos_copy).mean())
    if ann is not None:
        for j, hs in enumerate(H):
            s = {v.name: {"p": surprise(res[v.name]["vis"], res[v.name]["x"], steps)[:, j]} for v in vids}
            m[f"surprise_auc_{hs:g}s"], _ = frame_auc(s, vids, ann)
            m[f"surprise_auc_ano_only_{hs:g}s"], _ = frame_auc(s, [v for v in vids if v.anomalous], ann)
            m[f"surprise_pre5_{hs:g}s"], _ = within_video_anticipation({k: x["p"] for k, x in s.items()}, vids, ann, 5.0)
    return m


def key_of(m, H):
    return float(np.mean([m[f"ours_w1_tr_{h:g}s"] for h in H]))


# ----------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizons", type=float, nargs="+", default=[2.0, 5.0, 10.0])
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--input-dropout", type=float, default=0.1)
    ap.add_argument("--scene", type=float, nargs="*", default=[])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--positions", type=int, default=1024, help="positions sampled per loss term per step")
    ap.add_argument("--w-vis", type=float, default=1.0)
    ap.add_argument("--w-txt", type=float, default=1.0)
    ap.add_argument("--tta", type=int, nargs="+", default=[5, 0])
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    steps = [int(round(h / ucf.SNIPPET_SEC)) for h in a.horizons]
    caps = Captions()
    sp = ucf.splits(seed=0)
    dv, fin = dev_final()
    ann = ucf.read_annotations()
    D = inputs.in_dim(a.scene, None)
    dl = DataLoader(Seqs(sp["train"], caps, steps, a.scene, a.max_len, a.seed), batch_size=a.batch, shuffle=True,
                    collate_fn=collate, num_workers=4, drop_last=True, persistent_workers=True, worker_init_fn=reseed)
    model = WorldNet(D, len(steps), steps, a.d_model, tuple(a.dilations), a.dropout, a.input_dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    E = torch.from_numpy(caps.emb).to(dev)
    best, hist, t0 = {"key": -1}, [], time.time()
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for X, Y, V, C, O in dl:
            X, Y, V, C, O = X.to(dev), Y.to(dev), V.to(dev), C.to(dev), O.to(dev)
            vis, txt = model(X)
            scale = model.logit_scale.exp().clamp(max=100)
            loss = 0.0
            for j in range(len(steps)):
                idx = V[..., j].nonzero()
                if len(idx) > 1:
                    idx = idx[torch.randperm(len(idx), generator=g)[:a.positions].to(dev)]
                    p, y = vis[idx[:, 0], idx[:, 1], j], Y[idx[:, 0], idx[:, 1], j]
                    loss = loss + a.w_vis * 100 * (1 - (p * y).sum(-1)).mean()
            for j in range(len(steps) + 1):
                idx = (C[..., j] >= 0).nonzero()
                if len(idx) > 1:
                    idx = idx[torch.randperm(len(idx), generator=g)[:a.positions].to(dev)]
                    cid = C[idx[:, 0], idx[:, 1], j]
                    uniq, inv = torch.unique(cid, return_inverse=True)
                    pt = txt[idx[:, 0], idx[:, 1], j]
                    loss = loss + a.w_txt * F.cross_entropy(scale * pt @ E[uniq].T, inv)
                    U = torch.unique(O[O >= 0])                                     # captions of the batch's videos
                    M = (O[:, :, None] == U[None, None]).any(1)                     # (B, |U|) own-video membership
                    lw = (scale * pt @ E[U].T).masked_fill(~M[idx[:, 0]], -1e4)     # hard negatives: same camera
                    tgt = (U[None] == cid[:, None]).float().argmax(1)
                    loss = loss + a.w_txt * F.cross_entropy(lw, tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
        r_tune = run_videos(model, sp["tune"], a, dev, a.tta)
        m = evaluate(r_tune, sp["tune"], caps, steps, a.horizons)
        key = key_of(m, a.horizons)
        hist.append({"epoch": ep, "loss": tot / len(dl), "tune_key": key})
        print(f"[{a.name} s{a.seed}] ep {ep:2d} loss {tot / len(dl):.3f} tune next-event R@1 (transitions) {key:.4f} "
              f"| copy-now {np.mean([m[f'head_now_w1_tr_{h:g}s'] for h in a.horizons]):.4f}", flush=True)
        if key > best["key"]:
            best = {"key": key, "epoch": ep, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])

    r_dev = run_videos(model, dv, a, dev, a.tta)
    r_fin = run_videos(model, fin, a, dev, a.tta)
    r_cal = run_videos(model, sp["cal"], a, dev, a.tta)
    res = {"name": a.name, "seed": a.seed, "args": vars(a), "best_epoch": best["epoch"], "history": hist,
           "minutes": round((time.time() - t0) / 60, 1),
           "dev": evaluate(r_dev, dv, caps, steps, a.horizons, ann),
           "final": evaluate(r_fin, fin, caps, steps, a.horizons, ann)}
    for d in (OUT, CK, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    tag = f"{a.name}_s{a.seed}"
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1))
    torch.save({"state": best["state"], "args": vars(a), "in_dim": D, "steps": steps}, CK / f"{tag}.pt")
    flat = {}
    for r in (r_dev, r_fin, r_cal):
        for k, x in r.items():
            flat[f"s__{k}"] = surprise(x["vis"], x["x"], steps)
            flat[f"t__{k}"] = x["txt"].astype(np.float16)
    np.savez_compressed(CACHE / f"{tag}.npz", **flat)
    print("DEV", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["dev"].items()}))


if __name__ == "__main__":
    main()
