"""Cycle 3: train the causal multi-horizon anticipation transformer on cached features.

- model selection (best epoch) and the logit-adjustment strength are tuned on the held-out 10%
  of *training videos* (same split as cycle 1); the official validation is only used to report.
- all features live on the GPU in float16 (train ~4.5 GB for rgb+flow+obj), so there is no
  data loader bottleneck.

Usage: .venv/bin/python scripts/train_anticipation.py --modalities rgb flow obj --tag rgb_flow_obj
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from dss import paths
from dss.data import epic100
from dss.data.features import N_STEPS, load_anchored
from dss.eval.metrics import mean_class_topk_recall, topk_recall
from dss.models.anticipation import AnticipationTransformer

TAU_STEP = {round((N_STEPS - j) * 0.25, 2): j for j in range(N_STEPS)}   # tau_a -> step index
OFFICIAL_STEP = TAU_STEP[1.0]                                            # = 10


def load_split(split: str, modalities: list[str], device) -> tuple:
    seg = epic100.load_segments(split)
    feats = {}
    for m in modalities:
        arr = load_anchored(paths.DATA_ROOT / "features" / f"{split}_{m}", seg)
        # copy to GPU in chunks so host RAM never holds a second full copy
        t = torch.empty(arr.shape, dtype=torch.float16, device=device)
        for s in range(0, len(arr), 8192):
            t[s:s + 8192] = torch.from_numpy(np.ascontiguousarray(arr[s:s + 8192])).to(device)
        feats[m] = t
    return seg, feats


def labels_of(seg, device):
    y = {k: torch.as_tensor(seg[k].to_numpy(), device=device) for k in ("action", "verb", "noun")}
    # previous action at t_obs = start - 1 s (cycle 1 definition); -1 when there is none
    prev = epic100.build_anticipation_samples(seg, 1.0)["prev_action"].to_numpy()
    y["context"] = torch.as_tensor(prev, device=device)
    return y


@torch.no_grad()
def predict(model, feats, idx, batch=1024, step: int | None = None) -> dict[str, torch.Tensor]:
    """Logits on the CPU in float16: (n, T, C), or (n, C) if ``step`` is given (saves GPU memory)."""
    model.eval()
    outs = {"action": [], "verb": [], "noun": [], "context": []}
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model({m: f[b] for m, f in feats.items()})
        for k in outs:
            z = o[k] if step is None else o[k][:, step]
            outs[k].append(z.float().half().cpu())
    return {k: torch.cat(v) for k, v in outs.items()}


def mcr(logits_step: torch.Tensor, y: torch.Tensor, k=5) -> float:
    return 100 * mean_class_topk_recall(logits_step.float().cpu().numpy(), y.cpu().numpy(), k)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modalities", nargs="+", default=["rgb", "flow", "obj"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--input-dropout", type=float, default=0.5)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--context-weight", type=float, default=0.5,
                   help="weight of the auxiliary 'recognise the previous action' loss (0 disables it)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    tag = args.tag or "_".join(args.modalities)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    t0 = time.time()

    vocab = epic100.load_action_vocab()
    seg_tr, f_tr = load_split("train", args.modalities, dev)
    seg_va, f_va = load_split("validation", args.modalities, dev)
    y_tr, y_va = labels_of(seg_tr, dev), labels_of(seg_va, dev)

    # same video-level split as cycle 1 (seed 0), expressed as row indices
    sub, tune = epic100.split_by_video(seg_tr, tune_fraction=0.1, seed=0)
    pos = {nid: i for i, nid in enumerate(seg_tr.narration_id)}
    idx_sub = torch.as_tensor([pos[n] for n in sub.narration_id], device=dev)
    idx_tune = torch.as_tensor([pos[n] for n in tune.narration_id], device=dev)
    idx_va = torch.arange(len(seg_va), device=dev)

    dims = {m: f.shape[-1] for m, f in f_tr.items()}
    model = AnticipationTransformer(dims, vocab.n_actions, vocab.n_verbs, vocab.n_nouns, n_steps=N_STEPS,
                                    d_model=args.d_model, n_layers=args.layers, dropout=args.dropout,
                                    input_dropout=args.input_dropout).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = (len(idx_sub) + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1)

    history, best = [], {"mcr": -1.0}
    for epoch in range(args.epochs):
        model.train()
        perm = idx_sub[torch.randperm(len(idx_sub), device=dev)]
        total = 0.0
        for s in range(0, len(perm), args.batch):
            b = perm[s:s + args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model({m: f[b] for m, f in f_tr.items()})
                loss = 0.0
                for key, w in (("action", 1.0), ("verb", 0.5), ("noun", 0.5)):
                    logits = out[key].float()                                    # (B, T, C)
                    target = y_tr[key][b][:, None].expand(-1, logits.shape[1])    # same label at every step
                    loss = loss + w * F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                                      label_smoothing=args.label_smoothing)
                if args.context_weight > 0:
                    # only at the official step: the last visible frame is exactly at t_obs
                    loss = loss + args.context_weight * F.cross_entropy(
                        out["context"][:, OFFICIAL_STEP].float(), y_tr["context"][b], ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        pred = predict(model, f_tr, idx_tune, step=OFFICIAL_STEP)
        tune_mcr = mcr(pred["action"], y_tr["action"][idx_tune])
        history.append({"epoch": epoch, "train_loss": total / len(perm), "tune_action_mcr@5": tune_mcr})
        print(f"[{tag}] epoch {epoch:02d} loss {total / len(perm):.3f} tune A-MCR@5 {tune_mcr:.2f}", flush=True)
        if tune_mcr > best["mcr"]:
            best = {"mcr": tune_mcr, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    pred_tune = predict(model, f_tr, idx_tune)
    pred_va = predict(model, f_va, idx_va)
    # evaluation happens on the CPU from here on
    y_tr = {k: v.cpu() for k, v in y_tr.items()}
    y_va = {k: v.cpu() for k, v in y_va.items()}
    idx_sub, idx_tune = idx_sub.cpu(), idx_tune.cpu()

    # logit adjustment strength, tuned on the tune split (lesson 03, section 6)
    log_prior = {}
    for key, n in (("action", vocab.n_actions), ("verb", vocab.n_verbs), ("noun", vocab.n_nouns)):
        counts = torch.bincount(y_tr[key][idx_sub], minlength=n).float() + 1.0
        log_prior[key] = (counts / counts.sum()).log()
    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    la_scores = {t: mcr(pred_tune["action"][:, OFFICIAL_STEP].float() - t * log_prior["action"], y_tr["action"][idx_tune])
                 for t in grid}
    tau_la = max(la_scores, key=la_scores.get)

    def report(pred, y, mask, adjust):
        r = {}
        for key in ("verb", "noun", "action"):
            z = pred[key][mask][:, OFFICIAL_STEP].float() - (tau_la * log_prior[key] if adjust else 0)
            r[f"{key}_mcr@5"] = mcr(z, y[key][mask])
            r[f"{key}_top5"] = 100 * topk_recall(z.cpu().numpy(), y[key][mask].cpu().numpy(), 5)
        return r

    ids = seg_va.narration_id
    masks = {"overall": torch.ones(len(seg_va), dtype=torch.bool)}
    for name in ("unseen", "tail_verbs", "tail_nouns", "tail_actions"):
        masks[name] = torch.as_tensor(ids.isin(epic100.load_id_subset(name)).to_numpy())
    results = {}
    for adjust in (False, True):
        key = "logit_adjusted" if adjust else "plain"
        res = {"overall": report(pred_va, y_va, masks["overall"], adjust),
               "unseen": report(pred_va, y_va, masks["unseen"], adjust)}
        res["tail"] = {f"{k}_mcr@5": report(pred_va, y_va, masks[f"tail_{k}s"], adjust)[f"{k}_mcr@5"]
                       for k in ("verb", "noun", "action")}
        results[key] = res
    # multi-horizon curve (RQ2), action MCR@5 on the official validation, with logit adjustment
    horizon = {str(tau): mcr(pred_va["action"][:, j].float() - tau_la * log_prior["action"], y_va["action"])
               for tau, j in sorted(TAU_STEP.items())}

    out = {"tag": tag, "args": vars(args), "n_params": n_params, "best_epoch": best["epoch"],
           "tune_best_action_mcr@5": best["mcr"], "logit_adjustment": {"grid": la_scores, "tau": tau_la},
           "results_tau1": results, "horizon_action_mcr@5": horizon, "history": history,
           "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "runtime_min": round((time.time() - t0) / 60, 1)}
    paths.RESULTS.mkdir(exist_ok=True)
    (paths.RESULTS / f"cycle3_{tag}_seed{args.seed}.json").write_text(json.dumps(out, indent=2))
    ck = paths.DATA_ROOT / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best["state"], "args": vars(args), "dims": dims}, ck / f"{tag}_seed{args.seed}.pt")
    # logits at tau_a = 1 s for later cycles (fusion with the Markov prior, conformal calibration)
    pr = paths.DATA_ROOT / "preds"
    pr.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pr / f"{tag}_seed{args.seed}.npz",
                        tune_ids=tune.narration_id.to_numpy().astype(str), val_ids=ids.to_numpy().astype(str),
                        **{f"tune_{k}": pred_tune[k][:, OFFICIAL_STEP].numpy() for k in pred_tune},
                        **{f"val_{k}": pred_va[k][:, OFFICIAL_STEP].numpy() for k in pred_va})
    print(json.dumps({k: v for k, v in out.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
