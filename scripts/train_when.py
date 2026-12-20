"""Cycle 6: joint "what + when" at arbitrary times, with conformalised time-to-event intervals.

Train on the training videos minus the tune videos; select the epoch on the tune videos (time NLL);
calibrate intervals on halves of the official validation (20 video-level splits, exchangeable);
also run the online validation loop (ACI) from the tune split over the validation stream.

Usage: .venv/bin/python scripts/train_when.py --modalities rgb flow obj --tag rgb_flow_obj
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dss import paths
from dss.data import epic100
from dss.data.grid import HISTORY, build_when_samples
from dss.eval.metrics import mean_class_topk_recall
from dss.models.when import HORIZON, N_BINS, WhenWhatModel, bin_quantiles, delta_to_bin
from dss.uncertainty.conformal import adaptive_conformal, conformal_quantile

WINDOW = torch.arange(-(HISTORY - 1), 1)            # rows k-13 .. k


def add_elapsed(samples: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """Seconds since the latest segment start <= t (oracle context for the renewal baseline)."""
    el = np.full(len(samples), HORIZON)
    for video, idx in samples.groupby("video_id").indices.items():
        starts = np.sort(segments.loc[segments.video_id == video, "start"].to_numpy())
        t = samples["t"].to_numpy()[idx]
        pos = np.searchsorted(starts, t, side="right") - 1
        ok = pos >= 0
        e = np.full(len(t), HORIZON)
        e[ok] = np.minimum(t[ok] - starts[pos[ok]], HORIZON)
        el[idx] = e
    return samples.assign(elapsed=el)


def cqr_eval(lo, hi, y, cens, cal, test, alpha):
    """CQR: scores on `cal`, intervals on `test`. hi >= HORIZON means an open upper end (">= 8 s")."""
    hi_open = np.where(hi >= HORIZON - 1e-6, np.inf, hi)
    E = np.maximum(lo - y, y - hi_open)
    q = conformal_quantile(E[cal], alpha)
    L, U = lo[test] - q, hi_open[test] + q
    covered = (y[test] >= L - 1e-9) & (y[test] <= U + 1e-9)
    width = np.clip(U, 0, HORIZON) - np.clip(L, 0, HORIZON)
    return {"coverage": float(covered.mean()), "width": float(width.mean()),
            "coverage_censored": float(covered[cens[test]].mean()) if cens[test].any() else None,
            "width_imminent_lt1s": float(width[y[test] < 1].mean()),
            "width_far_gt4s": float(width[(y[test] > 4)].mean())}, E


def empirical_quantiles(values: np.ndarray, qs) -> np.ndarray:
    return np.quantile(values, qs) if len(values) else np.array([0.0, HORIZON])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modalities", nargs="+", default=["rgb", "flow", "obj"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or "_".join(args.modalities)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda")
    t0 = time.time()

    vocab = epic100.load_action_vocab()
    seg_tr, seg_va = epic100.load_segments("train"), epic100.load_segments("validation")
    meta = json.loads((paths.DATA_ROOT / "features" / "grid_obj.json").read_text())
    grid = {}
    for m in args.modalities:
        arr = np.load(paths.DATA_ROOT / "features" / f"grid_{m}.npy", mmap_mode="r")
        t = torch.empty(arr.shape, dtype=torch.float16, device=dev)
        for s in range(0, len(arr), 65536):
            t[s:s + 65536] = torch.from_numpy(np.ascontiguousarray(arr[s:s + 65536])).to(dev)
        grid[m] = t

    s_tr = add_elapsed(build_when_samples(seg_tr, meta["n_steps"], meta["offset"]), seg_tr)
    s_va = add_elapsed(build_when_samples(seg_va, meta["n_steps"], meta["offset"]), seg_va)
    _, tune_seg = epic100.split_by_video(seg_tr, tune_fraction=0.1, seed=0)
    is_tune = s_tr.video_id.isin(set(tune_seg.video_id)).to_numpy()
    s_sub, s_tune = s_tr[~is_tune].reset_index(drop=True), s_tr[is_tune].reset_index(drop=True)

    def tensors(df):
        return (torch.as_tensor(df.row.to_numpy(), device=dev),
                torch.as_tensor(delta_to_bin(df.delta.to_numpy(), df.censored.to_numpy()), device=dev),
                torch.as_tensor(df.next_action.to_numpy(), device=dev))
    R_sub, B_sub, A_sub = tensors(s_sub)
    R_tune, B_tune, A_tune = tensors(s_tune)
    R_va, B_va, A_va = tensors(s_va)

    def feats(rows):
        idx = rows[:, None] + WINDOW.to(dev)[None, :]
        return {m: g[idx] for m, g in grid.items()}

    dims = {m: g.shape[-1] for m, g in grid.items()}
    model = WhenWhatModel(dims, vocab.n_actions).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * math.ceil(len(R_sub) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    @torch.no_grad()
    def predict(R):
        model.eval()
        pt, pa = [], []
        for s in range(0, len(R), 4096):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(feats(R[s:s + 4096]))
            pt.append(torch.softmax(o["time"].float(), -1))
            pa.append(o["action"].float().half().cpu())
        return torch.cat(pt), torch.cat(pa)

    best, history = {"nll": float("inf")}, []
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(R_sub), device=dev)
        tot = 0.0
        for s in range(0, len(perm), args.batch):
            b = perm[s:s + args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(feats(R_sub[b]))
                loss = F.cross_entropy(o["time"].float(), B_sub[b]) + 0.5 * F.cross_entropy(
                    o["action"].float(), A_sub[b], ignore_index=-1, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        pt, _ = predict(R_tune)
        nll = float(-torch.log(pt.gather(1, B_tune[:, None]).clamp(min=1e-9)).mean())
        history.append({"epoch": epoch, "train_loss": tot / len(perm), "tune_time_nll": nll})
        print(f"[when {tag}] epoch {epoch:02d} loss {tot / len(perm):.3f} tune time-NLL {nll:.4f}", flush=True)
        if nll < best["nll"]:
            best = {"nll": nll, "epoch": epoch, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    ck = paths.DATA_ROOT / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best["state"], "dims": dims, "args": vars(args)}, ck / f"when_{tag}_seed{args.seed}.pt")

    pt_va, pa_va = predict(R_va)
    pt_tu, _ = predict(R_tune)
    results = {}
    y_va = s_va.delta.to_numpy()
    c_va = s_va.censored.to_numpy()
    y_tu, c_tu = s_tune.delta.to_numpy(), s_tune.censored.to_numpy()

    for alpha in (0.1, 0.2):
        qs = [alpha / 2, 0.5, 1 - alpha / 2]
        Q_va = bin_quantiles(pt_va, qs).cpu().numpy()
        Q_tu = bin_quantiles(pt_tu, qs).cpu().numpy()
        # baselines: marginal and elapsed-conditional quantiles estimated on the training-sub samples
        marg = empirical_quantiles(s_sub.delta.to_numpy(), qs)
        el_bins = np.minimum((s_sub.elapsed.to_numpy() / 0.25).astype(int), 32)
        el_q = np.stack([empirical_quantiles(s_sub.delta.to_numpy()[el_bins == b], qs) for b in range(33)])
        el_va = el_q[np.minimum((s_va.elapsed.to_numpy() / 0.25).astype(int), 32)]
        models = {"marginal": np.tile(marg, (len(s_va), 1)), "elapsed_oracle": el_va, "video_model": Q_va}

        videos = np.array(sorted(s_va.video_id.unique()))
        per = {k: [] for k in models}
        for _ in range(args.splits):
            cal_v = set(rng.choice(videos, size=len(videos) // 2, replace=False))
            cal = s_va.video_id.isin(cal_v).to_numpy()
            for name, Q in models.items():
                r, _ = cqr_eval(Q[:, 0], Q[:, 2], y_va, c_va, cal, ~cal, alpha)
                per[name].append(r)
        agg = {name: {k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in rows[0]}
               for name, rows in per.items()}
        for name, Q in models.items():
            agg[name]["mae_median_uncensored"] = float(np.abs(Q[~c_va, 1] - y_va[~c_va]).mean())

        # online validation loop: calibrate on tune (training participants), stream validation in time order
        order = np.lexsort((s_va.t.to_numpy(), s_va.video_id.to_numpy()))
        hi_open_tu = np.where(Q_tu[:, 2] >= HORIZON - 1e-6, np.inf, Q_tu[:, 2])
        E_tu = np.maximum(Q_tu[:, 0] - y_tu, y_tu - hi_open_tu)
        hi_open_va = np.where(Q_va[:, 2] >= HORIZON - 1e-6, np.inf, Q_va[:, 2])
        E_va = np.maximum(Q_va[:, 0] - y_va, y_va - hi_open_va)[order]
        static_q = conformal_quantile(E_tu, alpha)
        aci = adaptive_conformal(E_va, E_tu, alpha, gamma=0.005, update_calibration=False)
        qa = np.where(np.isfinite(aci["q"]), aci["q"], HORIZON)
        def width(q):
            return float((np.clip(hi_open_va[order] + q, 0, HORIZON) - np.clip(Q_va[order, 0] - q, 0, HORIZON)).mean())
        agg["online"] = {"static_coverage": float((E_va <= static_q).mean()), "static_width": width(static_q),
                         "aci_coverage": float(1 - aci["err"].mean()), "aci_width": width(qa)}
        results[str(alpha)] = agg
        print(f"alpha={alpha}", json.dumps(agg), flush=True)

    # imminence: "will an action start within thr seconds?" — AUROC of P(delta <= thr)
    def auroc(score, label):
        order_ = np.argsort(score, kind="stable")
        ranks = np.empty(len(score))
        ranks[order_] = np.arange(1, len(score) + 1)
        n_pos, n_neg = label.sum(), (~label).sum()
        return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    imminence = {}
    el_bin_sub = np.minimum((s_sub.elapsed.to_numpy() / 0.25).astype(int), 32)
    el_bin_va = np.minimum((s_va.elapsed.to_numpy() / 0.25).astype(int), 32)
    pt_np = pt_va.cpu().numpy()
    for thr in (1.0, 2.0):
        label = (y_va <= thr) & ~c_va
        hit_sub = (s_sub.delta.to_numpy() <= thr) & ~s_sub.censored.to_numpy()
        p_el = np.array([hit_sub[el_bin_sub == b].mean() if (el_bin_sub == b).any() else hit_sub.mean()
                         for b in range(33)])[el_bin_va]
        p_model = pt_np[:, :int(thr / 0.25)].sum(1)
        imminence[str(thr)] = {"positive_rate": float(label.mean()), "auroc_video_model": auroc(p_model, label),
                               "auroc_elapsed_oracle": auroc(p_el, label),
                               "brier_video_model": float(((p_model - label) ** 2).mean()),
                               "brier_elapsed_oracle": float(((p_el - label) ** 2).mean()),
                               "brier_marginal": float(((hit_sub.mean() - label) ** 2).mean())}
    print("imminence", json.dumps(imminence), flush=True)

    # "what" at an arbitrary time (non-censored samples), next-action MCR@5
    has = A_va.cpu().numpy() >= 0
    what = 100 * mean_class_topk_recall(pa_va.float().numpy()[has], A_va.cpu().numpy()[has], 5)

    # timeline of one validation video for the figure
    v0 = s_va.video_id.iloc[0]
    m0 = (s_va.video_id == v0).to_numpy()
    Q90 = bin_quantiles(pt_va[torch.as_tensor(m0, device=dev)], [0.05, 0.5, 0.95]).cpu().numpy()
    out = {"tag": tag, "args": vars(args), "best_epoch": best["epoch"], "tune_time_nll": best["nll"],
           "n_samples": {"train_sub": len(s_sub), "tune": len(s_tune), "val": len(s_va)},
           "val_censored_pct": 100 * float(c_va.mean()), "results": results,
           "next_action_mcr@5_any_time": what, "imminence": imminence, "history": history,
           "runtime_min": round((time.time() - t0) / 60, 1),
           "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    (paths.RESULTS / f"cycle6_when_{tag}_seed{args.seed}.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(paths.RESULTS / f"cycle6_timeline_{tag}_seed{args.seed}.npz", video=v0,
                        t=s_va.t.to_numpy()[m0], delta=y_va[m0], censored=c_va[m0], q05=Q90[:, 0], q50=Q90[:, 1],
                        q95=Q90[:, 2])
    print(json.dumps({k: v for k, v in out.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
