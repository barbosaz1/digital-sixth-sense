"""Cycle 10 (issue #3): causal anomaly / theft detection on UCF-Crime with a conformal alarm.

Trains CausalAnomalyNet with MIL on video-level labels, selects the epoch on the tune split
(video-level AUC), calibrates alarm thresholds on held-out normal videos and reports, on the
official test list:
  - frame-level AUC / AP (the standard UCF-Crime metric), overall, per class and for the theft family
  - false alarms on normal test videos vs the conformal budget alpha
  - early warning: when the first alarm fires relative to the annotated start
  - class identification (13 classes and theft vs other) for the anomalous test videos

Usage: .venv/bin/python scripts/train_ucf.py --seed 0
Output: results/cycle10_ucf_{tag}_seed{seed}.json, data/checkpoints/ucf_{tag}_seed{seed}.pt,
        data/cache/ucf_scores_{tag}_seed{seed}.npz (per-video test scores, for the demo)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from dss.eval.metrics import average_precision as average_precision_score, roc_auc as roc_auc_score
from torch.utils.data import DataLoader, Dataset

from dss import paths
from dss.surveillance import alarm, ucf
from dss.surveillance.model import CausalAnomalyNet, mil_losses


class Clips(Dataset):
    def __init__(self, vids, train: bool, max_len: int, seed: int):
        self.vids, self.train, self.max_len = vids, train, max_len
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, i):
        v = self.vids[i]
        crop = int(self.rng.integers(len(v.files))) if self.train else 0
        x = ucf.load(v, crop)
        if self.train and len(x) > self.max_len:
            if v.anomalous:      # keep the whole video (the abnormal part could be anywhere): subsample
                idx = np.linspace(0, len(x) - 1, self.max_len).round().astype(int)
                x = x[idx]
            else:                # any crop of a normal video is still normal: keep the native rate
                a = int(self.rng.integers(len(x) - self.max_len + 1))
                x = x[a:a + self.max_len]
        cls = ucf.CLASSES.index(v.label) if v.anomalous else -1
        return torch.from_numpy(x), float(v.anomalous), cls


def reseed(_):
    """Each loader worker gets its own crop generator (otherwise all workers draw the same crops)."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2**32)


def collate(batch):
    xs, ys, cs = zip(*batch)
    lens = torch.tensor([len(x) for x in xs])
    X = torch.zeros(len(xs), int(lens.max()), xs[0].shape[1])
    for i, x in enumerate(xs):
        X[i, :len(x)] = x
    return X, lens, torch.tensor(ys), torch.tensor(cs)


@torch.no_grad()
def score_videos(model, vids, dev, smooth: int):
    """Causal scores for whole videos (one forward = the same as streaming, since the net is causal)."""
    model.eval()
    out = {}
    for v in vids:
        x = torch.from_numpy(ucf.load(v, 0))[None].to(dev)
        a, c = model(x)
        p = torch.sigmoid(a[0]).cpu().numpy()
        out[v.name] = {"p": alarm.causal_smooth(p, smooth), "raw": p, "cls": torch.log_softmax(c[0], -1).cpu().numpy()}
    return out


def video_auc(scores, vids):
    y = [v.anomalous for v in vids]
    s = [scores[v.name]["p"].max() for v in vids]
    return float(roc_auc_score(y, s))


def frame_metrics(scores, vids, ann):
    gts, ps = [], []
    for v in vids:
        p = scores[v.name]["p"]
        gts.append(ucf.frame_labels(len(p), ann.get(v.name, [])))
        ps.append(np.repeat(p, ucf.SNIPPET_FRAMES))
    g, s = np.concatenate(gts), np.concatenate(ps)
    if g.min() == g.max():
        return None
    return {"auc": float(roc_auc_score(g, s)), "ap": float(average_precision_score(g, s)), "videos": len(vids)}


def early_warning(scores, vids, ann, q, before_sec=10.0):
    """Per anomalous test video with a single annotated start: where does the first alarm fall?"""
    w = int(round(before_sec / ucf.SNIPPET_SEC))
    rows = []
    for v in vids:
        segs = ann.get(v.name, [])
        if not v.anomalous or not segs:
            continue
        p = scores[v.name]["p"]
        s0 = segs[0][0] // ucf.SNIPPET_FRAMES
        inside = np.zeros(len(p), bool)
        for s, e in segs:
            inside[s // ucf.SNIPPET_FRAMES: min(len(p), -(-e // ucf.SNIPPET_FRAMES))] = True
        fa = alarm.first_alarm(p, q)
        hit = np.flatnonzero((p > q) & inside)
        rows.append({"video": v.name, "label": v.label, "onset_s": s0 * ucf.SNIPPET_SEC,
                     "first_alarm_s": None if fa is None else fa * ucf.SNIPPET_SEC,
                     "alarm_before_onset": bool(fa is not None and fa < s0),
                     "alarm_in_last_window_before_onset": bool((p[max(0, s0 - w):s0] > q).any()) if s0 > 0 else False,
                     "detected_in_event": bool(len(hit)),
                     "delay_s": None if not len(hit) else float((hit[0] - s0) * ucf.SNIPPET_SEC)})
    det = [r for r in rows if r["detected_in_event"]]
    delays = [r["delay_s"] for r in det]
    return {"videos": len(rows), "detected": len(det) / max(1, len(rows)),
            "median_delay_s": float(np.median(delays)) if delays else None,
            "alarm_before_onset": float(np.mean([r["alarm_before_onset"] for r in rows])) if rows else None,
            f"alarm_in_{int(before_sec)}s_before_onset": float(np.mean([r["alarm_in_last_window_before_onset"] for r in rows])) if rows else None,
            "rows": rows}


def false_alarms(scores, normal_vids, q, window):
    s = [scores[v.name]["p"] for v in normal_vids]
    m = alarm.window_maxima(s, window)
    hours = sum(len(x) for x in s) * ucf.SNIPPET_SEC / 3600
    onsets = sum(int(((x[1:] > q) & (x[:-1] <= q)).sum() + (x[0] > q)) for x in s)
    return {"windows_with_alarm": float((m > q).mean()), "alarm_onsets_per_hour": onsets / hours, "hours": hours}


def pre_onset_auc(scores, vids, ann, before_sec=10.0):
    """Do scores already rise in the seconds BEFORE the annotated start? Positives: snippets in
    [onset - before_sec, onset) of anomalous videos; negatives: every snippet of normal test videos."""
    w = int(round(before_sec / ucf.SNIPPET_SEC))
    pos, neg = [], []
    for v in vids:
        p = scores[v.name]["p"]
        if not v.anomalous:
            neg.append(p)
        elif ann.get(v.name):
            s0 = ann[v.name][0][0] // ucf.SNIPPET_FRAMES
            if s0 >= w:
                pos.append(p[s0 - w:s0])
    if not pos:
        return None
    y = np.r_[np.ones(sum(map(len, pos))), np.zeros(sum(map(len, neg)))]
    return {"auc": float(roc_auc_score(y, np.concatenate(pos + neg))), "videos": len(pos)}


def classification(scores, vids):
    """Video class from the class logits pooled over the top-k anomaly snippets (the training pooling)."""
    rows = []
    for v in vids:
        if not v.anomalous:
            continue
        p, c = scores[v.name]["raw"], scores[v.name]["cls"]
        k = max(1, len(p) // 16)
        top = np.argsort(-p)[:k]
        pred = ucf.CLASSES[int(c[top].mean(0).argmax())]
        rows.append((v.label, pred))
    acc = float(np.mean([a == b for a, b in rows]))
    theft = float(np.mean([(a in ucf.THEFT) == (b in ucf.THEFT) for a, b in rows]))
    theft_rows = [(a, b) for a, b in rows if a in ucf.THEFT]
    return {"acc13": acc, "theft_vs_other_acc": theft, "theft_videos": len(theft_rows),
            "theft_recall": float(np.mean([b in ucf.THEFT for _, b in theft_rows])) if theft_rows else None,
            "theft_predictions": theft_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="tcn")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--input-dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16, help="videos per group (normal and anomalous) per step")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--smooth", type=int, default=3, help="causal moving average of the score, in snippets")
    ap.add_argument("--window-sec", type=float, default=60.0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    sp = ucf.splits(seed=0)                                  # the split never depends on the training seed
    ann = ucf.read_annotations()
    print({k: (len(v), sum(x.anomalous for x in v)) for k, v in sp.items()}, flush=True)

    tr_n = [v for v in sp["train"] if not v.anomalous]
    tr_a = [v for v in sp["train"] if v.anomalous]
    mk = lambda vids, s: DataLoader(Clips(vids, True, args.max_len, s), batch_size=args.batch, shuffle=True,
                                    collate_fn=collate, num_workers=4, drop_last=True, persistent_workers=True,
                                    worker_init_fn=reseed)
    dl_n, dl_a = mk(tr_n, args.seed), mk(tr_a, args.seed + 1000)

    model = CausalAnomalyNet(d=args.d_model, dropout=args.dropout, input_dropout=args.input_dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * len(dl_a)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    best, hist, t0 = {"auc": -1}, [], time.time()
    for ep in range(args.epochs):
        model.train()
        it_n = iter(dl_n)
        tot = 0.0
        for Xa, La, Ya, Ca in dl_a:
            try:
                Xn, Ln, Yn, Cn = next(it_n)
            except StopIteration:
                it_n = iter(dl_n)
                Xn, Ln, Yn, Cn = next(it_n)
            T = max(Xa.shape[1], Xn.shape[1])
            pad = lambda X: torch.nn.functional.pad(X, (0, 0, 0, T - X.shape[1]))
            X = torch.cat([pad(Xa), pad(Xn)]).to(dev)
            L, Y, C = torch.cat([La, Ln]).to(dev), torch.cat([Ya, Yn]).to(dev), torch.cat([Ca, Cn]).to(dev)
            a, c = model(X)
            loss = mil_losses(a, c, L, Y, C)
            opt.zero_grad()
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss["total"].detach())
        tune = score_videos(model, sp["tune"], dev, args.smooth)
        auc = video_auc(tune, sp["tune"])
        hist.append({"epoch": ep, "loss": tot / len(dl_a), "tune_video_auc": auc})
        print(f"[{args.tag}] epoch {ep} loss {tot / len(dl_a):.4f} tune video AUC {auc:.4f}", flush=True)
        if auc > best["auc"]:
            best = {"auc": auc, "epoch": ep, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])

    window = int(round(args.window_sec / ucf.SNIPPET_SEC))
    cal = score_videos(model, sp["cal"], dev, args.smooth)
    cal_max = alarm.window_maxima([cal[v.name]["p"] for v in sp["cal"]], window)
    test = score_videos(model, sp["test"], dev, args.smooth)
    tv = sp["test"]
    normals = [v for v in tv if not v.anomalous]

    res = {"tag": args.tag, "seed": args.seed, "args": vars(args), "best_epoch": best["epoch"],
           "tune_video_auc": best["auc"], "history": hist, "minutes": round((time.time() - t0) / 60, 1),
           "receptive_field_s": model.receptive_field * ucf.SNIPPET_SEC,
           "n_params": sum(p.numel() for p in model.parameters()),
           "splits": {k: [len(v), sum(x.anomalous for x in v)] for k, v in sp.items()},
           "calibration_windows": int(len(cal_max))}
    res["frame"] = {"all": frame_metrics(test, tv, ann),
                    "anomalous_videos_only": frame_metrics(test, [v for v in tv if v.anomalous], ann),
                    "theft_family_plus_normal": frame_metrics(test, [v for v in tv if v.label in ucf.THEFT] + normals, ann),
                    "per_class_plus_normal": {c: frame_metrics(test, [v for v in tv if v.label == c] + normals, ann)
                                              for c in ucf.CLASSES if any(v.label == c for v in tv)}}
    res["pre_onset_10s"] = pre_onset_auc(test, tv, ann)
    res["pre_onset_10s_theft"] = pre_onset_auc(test, [v for v in tv if v.label in ucf.THEFT or not v.anomalous], ann)
    res["classification"] = classification(test, tv)
    res["alarm"] = {}
    for a in (0.01, 0.02, 0.05, 0.1, 0.2):
        q = alarm.threshold(cal_max, a)
        ew = early_warning(test, tv, ann, q)
        ew_theft = early_warning(test, [v for v in tv if v.label in ucf.THEFT], ann, q)
        res["alarm"][str(a)] = {"threshold": q, "false_alarms_normal_test": false_alarms(test, normals, q, window),
                                "early_warning": {k: v for k, v in ew.items() if k != "rows"},
                                "early_warning_theft": {k: v for k, v in ew_theft.items() if k != "rows"},
                                "theft_rows": ew_theft["rows"]}
    out = paths.RESULTS / f"cycle10_ucf_{args.tag}_seed{args.seed}.json"
    out.write_text(json.dumps(res, indent=2))
    ck = paths.DATA_ROOT / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best["state"], "args": vars(args)}, ck / f"ucf_{args.tag}_seed{args.seed}.pt")
    cache = paths.DATA_ROOT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache / f"ucf_scores_{args.tag}_seed{args.seed}.npz", cal_maxima=cal_max,
                        **{f"p__{k}": v["p"] for k, v in test.items()}, **{f"c__{k}": v["cls"] for k, v in test.items()})
    f = res["frame"]
    print(json.dumps({"frame_auc": f["all"]["auc"], "ano_only_auc": f["anomalous_videos_only"]["auc"],
                      "theft_auc": f["theft_family_plus_normal"]["auc"], "pre_onset": res["pre_onset_10s"],
                      "cls": {k: v for k, v in res["classification"].items() if k != "theft_predictions"},
                      "alarm_0.05": {k: v for k, v in res["alarm"]["0.05"].items() if k != "theft_rows"}}, indent=1))


if __name__ == "__main__":
    main()
