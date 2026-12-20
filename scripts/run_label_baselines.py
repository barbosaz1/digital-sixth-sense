"""Cycle 1 experiment: vision-free baselines on the EPIC-KITCHENS-100 anticipation protocol.

1. dataset statistics (what the data looks like)
2. tune the Markov smoothing on a held-out set of *training videos*
3. refit on all training data and report on the official validation split
   (overall / unseen participants / tail classes), as in the EK-100 anticipation table.

Usage: .venv/bin/python scripts/run_label_baselines.py [--tau-a 1.0]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from dss import paths
from dss.baselines.frequency import MarkovBaseline, PriorBaseline
from dss.data import epic100
from dss.eval.metrics import anticipation_report, mean_class_topk_recall


def dataset_stats(train, val, samples_val) -> dict:
    gaps = epic100.inter_start_gaps(train)
    return {
        "train_segments": len(train), "val_segments": len(val),
        "train_videos": int(train.video_id.nunique()), "val_videos": int(val.video_id.nunique()),
        "train_participants": int(train.participant_id.nunique()),
        "train_unique_actions": int(train.action.nunique()),
        "val_actions_never_seen_in_train_pct": 100 * float((~val.action.isin(train.action)).mean()),
        "train_overlap_pct": 100 * epic100.overlap_fraction(train),
        "inter_start_gap_s": {q: float(np.percentile(gaps, p)) for q, p in
                              (("p10", 10), ("median", 50), ("p90", 90), ("p99", 99))},
        "val_without_previous_action_pct": 100 * float((samples_val.prev_action < 0).mean()),
        "val_prev_age_median_s": float(np.nanmedian(samples_val.prev_age)),
        "top10_train_actions_share_pct": 100 * float(train.action.value_counts().iloc[:10].sum() / len(train)),
    }


def tune_markov(train_samples, vocab, seed: int) -> tuple[dict, list[dict]]:
    sub, tune = epic100.split_by_video(train_samples, tune_fraction=0.1, seed=seed)
    grid = [("laplace", a) for a in (1e-3, 1e-2, 1e-1, 1.0)] + [("prior", a) for a in (0.3, 1, 3, 10, 30, 100)]
    rows = []
    for smoothing, alpha in grid:
        m = MarkovBaseline(vocab.n_actions, alpha=alpha, smoothing=smoothing).fit(
            sub.prev_action.to_numpy(), sub.action.to_numpy())
        probs = m.predict_proba(tune.prev_action.to_numpy())
        y = tune.action.to_numpy()
        # NLL = mean -log P(true action): sensitive to the *values* of the probabilities, while top-k
        # only depends on their *ranking* (Laplace alpha never changes the ranking within a row).
        nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None))))
        rows.append({"smoothing": smoothing, "alpha": alpha,
                     "tune_action_mcr@5": 100 * mean_class_topk_recall(probs, y, 5), "tune_nll": nll})
    # Laplace alpha never changes the ranking, so many configs tie on MCR: break ties by lower NLL.
    best = max(rows, key=lambda r: (round(r["tune_action_mcr@5"], 6), -r["tune_nll"]))
    return best, rows


def evaluate(probs, samples, vocab, subsets) -> dict:
    def rep(mask):
        s = samples[mask]
        return anticipation_report(probs[mask], s.action.to_numpy(), s.verb.to_numpy(), s.noun.to_numpy(),
                                   vocab.action_verb, vocab.action_noun, vocab.n_verbs, vocab.n_nouns)
    ids = samples.narration_id
    out = {"overall": rep(np.ones(len(samples), bool)),
           "unseen": rep(ids.isin(subsets["unseen"]).to_numpy())}
    tail = {}
    for name in ("verb", "noun", "action"):
        r = rep(ids.isin(subsets[f"tail_{name}s"]).to_numpy())
        tail[f"{name}_mcr@5"] = r[f"{name}_mcr@5"]
    out["tail"] = tail
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau-a", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    t0 = time.time()

    vocab = epic100.load_action_vocab()
    train = epic100.load_segments("train")
    val = epic100.load_segments("validation")
    s_train = epic100.build_anticipation_samples(train, args.tau_a)
    s_val = epic100.build_anticipation_samples(val, args.tau_a)
    subsets = {k: epic100.load_id_subset(k) for k in ("unseen", "tail_actions", "tail_verbs", "tail_nouns")}

    stats = dataset_stats(train, val, s_val)
    best, grid = tune_markov(s_train, vocab, args.seed)

    prior = PriorBaseline(vocab.n_actions, alpha=1.0).fit(s_train.action.to_numpy())
    markov = MarkovBaseline(vocab.n_actions, alpha=best["alpha"], smoothing=best["smoothing"]).fit(
        s_train.prev_action.to_numpy(), s_train.action.to_numpy())
    # Control: same model, but each sample gets the previous action of a *random other* sample.
    # If the Markov gain were a bug (leakage), it would survive the shuffle; real context signal won't.
    shuffled_prev = np.random.default_rng(args.seed).permutation(s_val.prev_action.to_numpy())
    results = {
        "prior": evaluate(np.ascontiguousarray(prior.predict_proba(len(s_val))), s_val, vocab, subsets),
        "markov": evaluate(markov.predict_proba(s_val.prev_action.to_numpy()), s_val, vocab, subsets),
        "markov_shuffled_context": evaluate(markov.predict_proba(shuffled_prev), s_val, vocab, subsets),
    }
    out = {"tau_a": args.tau_a, "seed": args.seed, "n_actions": vocab.n_actions, "stats": stats,
           "markov_tuning": {"best": best, "grid": grid}, "results": results,
           "runtime_s": round(time.time() - t0, 1)}
    paths.RESULTS.mkdir(exist_ok=True)
    tag = f"cycle1_label_baselines_tau{args.tau_a:g}"
    (paths.RESULTS / f"{tag}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
