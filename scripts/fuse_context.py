"""Cycle 4: recognise-then-transition fusion (lesson 04).

p_fact = p_ctx @ T, where p_ctx = softmax(context head) and T = Markov transition matrix counted
on the training videos that are NOT in the tune split (so tuning never sees its own transitions).
Fused with the direct anticipation head by a mixture or a product of experts; lambda and the
logit-adjustment strength are tuned on the tune split, then reported once on the official validation.

Usage: .venv/bin/python scripts/fuse_context.py --tag rgb_flow_obj
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import torch

from dss import paths
from dss.baselines.frequency import MarkovBaseline
from dss.data import epic100
from dss.eval.metrics import mean_class_topk_recall, topk_recall


def mcr(scores: torch.Tensor, y: np.ndarray) -> float:
    return 100 * mean_class_topk_recall(scores.float().cpu().numpy(), y, 5)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    dev = torch.device("cuda")

    vocab = epic100.load_action_vocab()
    A = vocab.n_actions
    train = epic100.build_anticipation_samples(epic100.load_segments("train"), 1.0)
    val = epic100.build_anticipation_samples(epic100.load_segments("validation"), 1.0)
    sub, tune = epic100.split_by_video(train, tune_fraction=0.1, seed=0)
    preds = np.load(paths.DATA_ROOT / "preds" / f"{args.tag}_seed{args.seed}.npz", allow_pickle=True)
    assert (preds["tune_ids"] == tune.narration_id.to_numpy()).all()
    assert (preds["val_ids"] == val.narration_id.to_numpy()).all()

    markov = MarkovBaseline(A, alpha=0.01, smoothing="laplace").fit(sub.prev_action.to_numpy(), sub.action.to_numpy())
    T = torch.as_tensor(markov.predict_proba(np.arange(A)), device=dev)                   # (A, A), rows sum to 1
    log_prior = {}
    for key, n in (("action", A), ("verb", vocab.n_verbs), ("noun", vocab.n_nouns)):
        c = np.bincount(sub[key].to_numpy(), minlength=n) + 1.0
        log_prior[key] = torch.as_tensor(np.log(c / c.sum()), device=dev, dtype=torch.float32)
    av = torch.as_tensor(vocab.action_verb, device=dev)
    an = torch.as_tensor(vocab.action_noun, device=dev)

    def probs(split):
        direct = torch.softmax(torch.as_tensor(preds[f"{split}_action"], device=dev).float(), -1)
        ctx = torch.softmax(torch.as_tensor(preds[f"{split}_context"], device=dev).float(), -1)
        return direct, ctx, ctx @ T

    def oracle(df):   # ground-truth previous action through the same Markov matrix (cycle-1 style ceiling)
        return torch.as_tensor(markov.predict_proba(df.prev_action.to_numpy()), device=dev)

    def fuse(direct, fact, lam, kind):
        if kind == "mixture":
            return torch.log((1 - lam) * direct + lam * fact + 1e-12)
        return (1 - lam) * torch.log(direct + 1e-12) + lam * torch.log(fact + 1e-12)   # product of experts

    def scores(logp_action, key, tau):
        if key == "action":
            return logp_action - tau * log_prior["action"]
        group = av if key == "verb" else an
        n = vocab.n_verbs if key == "verb" else vocab.n_nouns
        pa = torch.softmax(logp_action, -1)
        pg = torch.zeros(pa.shape[0], n, device=dev).index_add_(1, group, pa)
        return torch.log(pg + 1e-12) - tau * log_prior[key]

    d_tu, c_tu, f_tu = probs("tune")
    y_tu = tune.action.to_numpy()
    lambdas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    taus = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    grid = []
    for kind, lam, tau in itertools.product(("mixture", "poe"), lambdas, taus):
        grid.append({"kind": kind, "lambda": lam, "tau": tau,
                     "tune_action_mcr@5": mcr(scores(fuse(d_tu, f_tu, lam, kind), "action", tau), y_tu)})
    best = max(grid, key=lambda r: r["tune_action_mcr@5"])
    best_direct = max((r for r in grid if r["lambda"] == 0.0), key=lambda r: r["tune_action_mcr@5"])

    d_va, c_va, f_va = probs("val")
    subsets = {"overall": np.ones(len(val), bool)}
    for name in ("unseen", "tail_verbs", "tail_nouns", "tail_actions"):
        subsets[name] = val.narration_id.isin(epic100.load_id_subset(name)).to_numpy()

    def report(logp, tau):
        r = {}
        for key in ("verb", "noun", "action"):
            s = scores(logp, key, tau)
            y = val[key].to_numpy()
            r[key] = {"overall": mcr(s, y), "unseen": mcr(s[torch.as_tensor(subsets["unseen"])],
                                                          y[subsets["unseen"]]),
                      "tail": mcr(s[torch.as_tensor(subsets[f"tail_{key}s"])], y[subsets[f"tail_{key}s"]]),
                      "top5": 100 * topk_recall(s.cpu().numpy(), y, 5)}
        return r

    has_prev = val.prev_action.to_numpy() >= 0
    ctx_logits = torch.as_tensor(preds["val_context"]).float().numpy()[has_prev]
    results = {
        "direct": report(fuse(d_va, f_va, 0.0, "mixture"), best_direct["tau"]),
        "factorised_only": report(fuse(d_va, f_va, 1.0, "mixture"), best_direct["tau"]),
        "oracle_context_markov": report(torch.log(oracle(val) + 1e-12), 0.0),
        "fused_best": report(fuse(d_va, f_va, best["lambda"], best["kind"]), best["tau"]),
    }
    out = {"tag": args.tag, "best": best, "best_direct": best_direct,
           "context_recognition_val": {
               "top1": 100 * topk_recall(ctx_logits, val.prev_action.to_numpy()[has_prev], 1),
               "top5": 100 * topk_recall(ctx_logits, val.prev_action.to_numpy()[has_prev], 5)},
           "results": results, "grid": grid}
    (paths.RESULTS / f"cycle4_fusion_{args.tag}_seed{args.seed}.json").write_text(json.dumps(out, indent=2))
    # fused log-probabilities (best kind / lambda, no logit adjustment) for the conformal cycle
    np.savez_compressed(paths.DATA_ROOT / "preds" / f"{args.tag}_seed{args.seed}_fused.npz",
                        tune_ids=preds["tune_ids"], val_ids=preds["val_ids"],
                        tune_logp=fuse(d_tu, f_tu, best["lambda"], best["kind"]).half().cpu().numpy(),
                        val_logp=fuse(d_va, f_va, best["lambda"], best["kind"]).half().cpu().numpy())
    print(json.dumps({k: v for k, v in out.items() if k != "grid"}, indent=2))


if __name__ == "__main__":
    main()
