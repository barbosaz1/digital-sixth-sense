"""Cycle 5: conformal prediction sets for "what happens next" (lesson 05).

A) Exchangeable setting: 20 random *video-level* splits of the official validation into
   calibration / test halves. Validation was never used for any model choice, so this is clean.
B) Shift + online validation loop: calibrate on the tune split (training participants), then stream
   the validation in temporal order (video by video, by start time). Compare static conformal with
   adaptive conformal inference (ACI), with and without adding validated scores to the pool.

Usage: .venv/bin/python scripts/conformal_what.py --tag rgb_flow_obj
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from dss import paths
from dss.data import epic100
from dss.uncertainty import conformal as cp


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def group_probs(p_action: np.ndarray, action_to_group: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((len(p_action), n), dtype=np.float64)
    np.add.at(out.T, action_to_group, p_action.T)    # out[:, g] += p[:, a] for every action a in g
    return out


def scores_and_sets(method, p_cal, y_cal, p_test, alpha, rng):
    if method == "lac":
        q = cp.conformal_quantile(cp.lac_scores(p_cal, y_cal), alpha)
        return cp.lac_sets(p_test, q)
    q = cp.conformal_quantile(cp.aps_scores(p_cal, y_cal, rng), alpha)
    return cp.aps_sets(p_test, q, rng)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", type=int, default=20)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    vocab = epic100.load_action_vocab()
    val = epic100.load_segments("validation")
    train = epic100.load_segments("train")
    _, tune = epic100.split_by_video(train, tune_fraction=0.1, seed=0)
    fused = np.load(paths.DATA_ROOT / "preds" / f"{args.tag}_seed{args.seed}_fused.npz", allow_pickle=True)
    assert (fused["val_ids"] == val.narration_id.to_numpy()).all()
    assert (fused["tune_ids"] == tune.narration_id.to_numpy()).all()

    P = {}
    for split, df in (("val", val), ("tune", tune)):
        pa = softmax(fused[f"{split}_logp"].astype(np.float64))
        P[split] = {"action": pa, "verb": group_probs(pa, vocab.action_verb, vocab.n_verbs),
                    "noun": group_probs(pa, vocab.action_noun, vocab.n_nouns)}
    Y = {s: {k: df[k].to_numpy() for k in ("action", "verb", "noun")} for s, df in (("val", val), ("tune", tune))}
    unseen = val.narration_id.isin(epic100.load_id_subset("unseen")).to_numpy()
    tail = {k: val.narration_id.isin(epic100.load_id_subset(f"tail_{k}s")).to_numpy() for k in ("verb", "noun", "action")}

    # ---------- A) exchangeable calibration on validation halves ----------
    videos = np.array(sorted(val.video_id.unique()))
    exp_a = []
    for level in ("verb", "noun", "action"):
        for method in ("lac", "aps"):
            for alpha in (0.1, 0.2):
                rows = []
                for _ in range(args.splits):
                    cal_v = set(rng.choice(videos, size=len(videos) // 2, replace=False))
                    is_cal = val.video_id.isin(cal_v).to_numpy()
                    sets = scores_and_sets(method, P["val"][level][is_cal], Y["val"][level][is_cal],
                                           P["val"][level][~is_cal], alpha, rng)
                    y_t = Y["val"][level][~is_cal]
                    rows.append({"coverage": cp.coverage(sets, y_t), "size": cp.mean_size(sets),
                                 "median_size": float(np.median(sets.sum(1))),
                                 "cov_unseen": cp.coverage(sets[unseen[~is_cal]], y_t[unseen[~is_cal]]),
                                 "cov_tail": cp.coverage(sets[tail[level][~is_cal]], y_t[tail[level][~is_cal]])})
                agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
                exp_a.append({"level": level, "method": method, "alpha": alpha, **agg})
                print(f"A {level:6s} {method} a={alpha}: cov {agg['coverage'][0]:.3f}±{agg['coverage'][1]:.3f} "
                      f"size {agg['size'][0]:.1f} (median {agg['median_size'][0]:.0f}) "
                      f"cov_unseen {agg['cov_unseen'][0]:.3f} cov_tail {agg['cov_tail'][0]:.3f}", flush=True)

    # ---------- B) calibration on training participants, online stream over validation ----------
    order = np.lexsort((val.start.to_numpy(), val.video_id.to_numpy()))
    exp_b, curves = [], {}
    for level in ("verb", "noun", "action"):
        for alpha in (0.1, 0.2):
            cal_s = cp.lac_scores(P["tune"][level], Y["tune"][level])
            test_s = cp.lac_scores(P["val"][level][order], Y["val"][level][order])
            static_q = cp.conformal_quantile(cal_s, alpha)
            static_err = test_s > static_q
            row = {"level": level, "alpha": alpha, "method": "lac",
                   "static_coverage": float(1 - static_err.mean()),
                   "static_coverage_unseen": float(1 - static_err[unseen[order]].mean())}
            p_sorted = P["val"][level][order]
            for gamma in (0.005, 0.02):
                for upd in (False, True):
                    res = cp.adaptive_conformal(test_s, cal_s, alpha, gamma, update_calibration=upd)
                    q = np.where(np.isfinite(res["q"]), res["q"], 1.0)
                    sizes = (p_sorted >= 1.0 - q[:, None]).sum(1)
                    name = f"aci_g{gamma}_{'update' if upd else 'fixed'}"
                    row[f"{name}_coverage"] = float(1 - res["err"].mean())
                    row[f"{name}_coverage_unseen"] = float(1 - res["err"][unseen[order]].mean())
                    row[f"{name}_mean_size"] = float(sizes.mean())
                    if level == "noun" and alpha == 0.1:
                        curves[name] = {"err": res["err"], "size": sizes}
            row["static_mean_size"] = float((p_sorted >= 1.0 - static_q).sum(1).mean())
            if level == "noun" and alpha == 0.1:
                curves["static"] = {"err": static_err.astype(float), "size": (p_sorted >= 1.0 - static_q).sum(1)}
            exp_b.append(row)
            print("B", json.dumps(row), flush=True)

    out = {"tag": args.tag, "splits": args.splits, "exchangeable": exp_a, "shift_online": exp_b}
    (paths.RESULTS / f"cycle5_conformal_{args.tag}_seed{args.seed}.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(paths.RESULTS / f"cycle5_curves_{args.tag}_seed{args.seed}.npz",
                        unseen_sorted=unseen[order],
                        **{f"{k}_{m}": v[m] for k, v in curves.items() for m in v})


if __name__ == "__main__":
    main()
