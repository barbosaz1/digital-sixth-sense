"""Cycle 7: export everything the demo page needs for one validation video (lesson 07).

Every 0.25 s of the video (grid step k >= 14) the "what + when" model (cycle 6) sees only the last
3.5 s and outputs: the next-action distribution and the time-to-next-action distribution. On top:
  - imminence P(next start <= 1 s), and a CQR 80 % interval for the time (calibrated on tune videos)
  - 90 % conformal sets for the next verb and noun (LAC, calibrated on tune videos), adapted online
    with ACI using DELAYED feedback: the prediction made at t is checked only when the next action
    actually starts (t + delta); censored predictions (> 8 s) never get feedback
  - protocol markers: for each real action, the official anticipation model's top-5 at 1 s before
    the start (fused predictions from cycle 4) and whether it was a hit

Usage: .venv/bin/python scripts/export_demo.py --video P08_14 --tag rgb_flow_obj
Output: demo/media/{video}.json (git-ignored: derived from CC BY-NC annotations)
"""

from __future__ import annotations

import argparse
import heapq
import json

import numpy as np
import pandas as pd
import torch

from dss import paths
from dss.data import epic100
from dss.data.grid import HISTORY, build_when_samples
from dss.models.when import HORIZON, WhenWhatModel, bin_quantiles
from dss.uncertainty.conformal import conformal_quantile as quantile_at

WINDOW = torch.arange(-(HISTORY - 1), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="P08_14")
    ap.add_argument("--tag", default="rgb_flow_obj")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha-what", type=float, default=0.1)
    ap.add_argument("--alpha-time", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.05, help="ACI step per revealed action")
    args = ap.parse_args()
    dev = torch.device("cuda")

    vocab = epic100.load_action_vocab()
    verbs = pd.read_csv(paths.EPIC_ANNOTATIONS / "EPIC_100_verb_classes.csv").sort_values("id")["key"].tolist()
    nouns = pd.read_csv(paths.EPIC_ANNOTATIONS / "EPIC_100_noun_classes.csv").sort_values("id")["key"].tolist()
    seg_tr, seg_va = epic100.load_segments("train"), epic100.load_segments("validation")
    if args.video not in set(seg_va.video_id):
        raise SystemExit(f"{args.video} is not a validation video")
    meta = json.loads((paths.DATA_ROOT / "features" / "grid_obj.json").read_text())

    ck = torch.load(paths.DATA_ROOT / "checkpoints" / f"when_{args.tag}_seed{args.seed}.pt", map_location=dev)
    model = WhenWhatModel(ck["dims"], vocab.n_actions).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    grid = {}
    for m in ck["dims"]:
        arr = np.load(paths.DATA_ROOT / "features" / f"grid_{m}.npy", mmap_mode="r")
        t = torch.empty(arr.shape, dtype=torch.float16, device=dev)
        for s in range(0, len(arr), 65536):
            t[s:s + 65536] = torch.from_numpy(np.ascontiguousarray(arr[s:s + 65536])).to(dev)
        grid[m] = t

    @torch.no_grad()
    def predict(rows: np.ndarray):
        R = torch.as_tensor(rows, device=dev)
        pt, pa = [], []
        for s in range(0, len(R), 4096):
            idx = R[s:s + 4096, None] + WINDOW.to(dev)[None, :]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model({m: g[idx] for m, g in grid.items()})
            pt.append(torch.softmax(o["time"].float(), -1))
            pa.append(torch.softmax(o["action"].float(), -1))
        return torch.cat(pt), torch.cat(pa)

    av = torch.as_tensor(vocab.action_verb, device=dev)
    an = torch.as_tensor(vocab.action_noun, device=dev)

    def marginals(pa):
        pv = torch.zeros(len(pa), vocab.n_verbs, device=dev).index_add_(1, av, pa)
        pn = torch.zeros(len(pa), vocab.n_nouns, device=dev).index_add_(1, an, pa)
        return pv, pn

    # ---- calibration on the tune videos (training participants, never used for training) ----
    _, tune_seg = epic100.split_by_video(seg_tr, tune_fraction=0.1, seed=0)
    s_tu = build_when_samples(tune_seg, meta["n_steps"], meta["offset"])
    pt_tu, pa_tu = predict(s_tu.row.to_numpy())
    qs = [args.alpha_time / 2, 0.5, 1 - args.alpha_time / 2]
    Q_tu = bin_quantiles(pt_tu, qs).cpu().numpy()
    y_tu = s_tu.delta.to_numpy()
    hi_open = np.where(Q_tu[:, 2] >= HORIZON - 1e-6, np.inf, Q_tu[:, 2])
    q_time = quantile_at(np.sort(np.maximum(Q_tu[:, 0] - y_tu, y_tu - hi_open)), args.alpha_time)

    has = s_tu.next_action.to_numpy() >= 0
    pv_tu, pn_tu = marginals(pa_tu[torch.as_tensor(has, device=dev)])
    nxt = s_tu.next_action.to_numpy()[has]
    yv = torch.as_tensor(vocab.action_verb[nxt], device=dev)
    yn = torch.as_tensor(vocab.action_noun[nxt], device=dev)
    cal_v = np.sort((1 - pv_tu.gather(1, yv[:, None])[:, 0]).cpu().numpy())
    cal_n = np.sort((1 - pn_tu.gather(1, yn[:, None])[:, 0]).cpu().numpy())
    del pt_tu, pa_tu, pv_tu, pn_tu

    # ---- the demo video, every grid step (4 Hz) ----
    seg_v = seg_va[seg_va.video_id == args.video].sort_values("start")
    s_v = build_when_samples(seg_v, meta["n_steps"], meta["offset"], stride=1)
    pt_v, pa_v = predict(s_v.row.to_numpy())
    Q_v = bin_quantiles(pt_v, qs).cpu().numpy()
    pv_v, pn_v = marginals(pa_v)
    pv_v, pn_v, pt_np = pv_v.cpu().numpy(), pn_v.cpu().numpy(), pt_v.cpu().numpy()
    top_p, top_i = torch.topk(pa_v, 5, dim=1)
    top_p, top_i = top_p.cpu().numpy(), top_i.cpu().numpy()

    steps, alpha = [], {"v": args.alpha_what, "n": args.alpha_what}
    pending: list[tuple[float, int, str, bool]] = []      # (reveal time, step, level, error)
    revealed = {"v": [0, 0], "n": [0, 0]}                  # covered, checked
    time_cov = [0, 0]
    t_arr, d_arr, c_arr = s_v.t.to_numpy(), s_v.delta.to_numpy(), s_v.censored.to_numpy()
    na = s_v.next_action.to_numpy()
    for i in range(len(s_v)):
        t = float(t_arr[i])
        # feedback that has become known by now. All predictions about the same next action are
        # revealed together when it starts; at 4 Hz they are strongly correlated, so ACI takes ONE
        # step per revealed action with the mean error (per-prediction steps made alpha swing wildly).
        batch: dict[tuple[float, str], list[bool]] = {}
        while pending and pending[0][0] <= t + 1e-9:
            rt, j, lvl, err = heapq.heappop(pending)
            batch.setdefault((rt, lvl), []).append(err)
            revealed[lvl][0] += int(not err)
            revealed[lvl][1] += 1
            steps[j]["ok" + lvl] = int(not err)
        for (_, lvl), errs in sorted(batch.items()):
            alpha[lvl] += args.gamma * (args.alpha_what - float(np.mean(errs)))
        thr_v = 1 - quantile_at(cal_v, alpha["v"])
        thr_n = 1 - quantile_at(cal_n, alpha["n"])
        vset = np.flatnonzero(pv_v[i] >= thr_v)
        nset = np.flatnonzero(pn_v[i] >= thr_n)
        vset = vset[np.argsort(-pv_v[i][vset])]
        nset = nset[np.argsort(-pn_v[i][nset])]
        lo = max(0.0, float(Q_v[i, 0]) - q_time)
        hi_raw = float(Q_v[i, 2])
        # same rule as cycle 6: an upper end at/after 8 s is open ("8 s or more")
        hi = None if (hi_raw >= HORIZON - 1e-6 or hi_raw + q_time >= HORIZON) else hi_raw + q_time
        rec = {"t": round(t, 2), "p1": round(float(pt_np[i, :4].sum()), 3), "p2": round(float(pt_np[i, :8].sum()), 3),
               "lo": round(lo, 2), "med": round(float(Q_v[i, 1]), 2), "hi": None if hi is None else round(hi, 2),
               "top": [[int(a), round(float(p), 3)] for a, p in zip(top_i[i], top_p[i])],
               "vs": vset.tolist(), "ns": nset.tolist(),
               "pv": [round(float(pv_v[i, v]), 3) for v in vset[:6]],
               "pn": [round(float(pn_v[i, n]), 3) for n in nset[:6]],
               "av": round(alpha["v"], 4), "an": round(alpha["n"], 4),
               "cv": revealed["v"][:], "cn": revealed["n"][:]}
        if na[i] >= 0:                                          # a next action exists within 8 s
            reveal = t + float(d_arr[i])
            heapq.heappush(pending, (reveal, i, "v", bool(vocab.action_verb[na[i]] not in set(vset))))
            heapq.heappush(pending, (reveal, i, "n", bool(vocab.action_noun[na[i]] not in set(nset))))
        y = float(d_arr[i])                                     # censored samples have y = 8
        covered = y >= lo - 1e-9 and (hi is None or y <= hi + 1e-9)
        time_cov[0] += int(covered)
        time_cov[1] += 1
        steps.append(rec)

    # reference: the same sets with the static (tune-calibrated) threshold, no ACI
    sv = pv_v >= 1 - quantile_at(cal_v, args.alpha_what)
    sn = pn_v >= 1 - quantile_at(cal_n, args.alpha_what)
    hv = na >= 0
    static_ref = {"static_mean_verb_set": float(sv.sum(1).mean()), "static_mean_noun_set": float(sn.sum(1).mean()),
                  "static_verb_coverage": float(sv[hv, vocab.action_verb[na[hv]]].mean()),
                  "static_noun_coverage": float(sn[hv, vocab.action_noun[na[hv]]].mean())}

    # ---- official protocol markers (cycle 4 fused model, 1 s before each start) ----
    val = epic100.build_anticipation_samples(seg_va, 1.0)
    fused = np.load(paths.DATA_ROOT / "preds" / f"{args.tag}_seed{args.seed}_fused.npz", allow_pickle=True)
    assert (fused["val_ids"] == val.narration_id.to_numpy()).all()
    mv = (val.video_id == args.video).to_numpy()
    lp = fused["val_logp"][mv]
    top5 = np.argsort(-lp, axis=1)[:, :5]
    marks = []
    for (_, r), t5 in zip(val[mv].iterrows(), top5):
        marks.append({"t": round(float(r.start) - 1.0, 2), "start": round(float(r.start), 2), "action": int(r.action),
                      "top5": [int(a) for a in t5], "hit": bool(r.action in set(t5.tolist()))})

    # ---- honest per-video numbers ----
    lab = (d_arr <= 1.0) & ~c_arr
    p1 = pt_np[:, :4].sum(1)
    order = np.argsort(p1, kind="stable")
    ranks = np.empty(len(p1))
    ranks[order] = np.arange(1, len(p1) + 1)
    auroc = float((ranks[lab].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (~lab).sum()))

    used = sorted({a for s in steps for a, _ in s["top"]} | {m["action"] for m in marks} |
                  {a for m in marks for a in m["top5"]})
    segments = [{"start": round(float(r.start), 2), "stop": round(float(r.stop), 2), "narration": r.narration,
                 "verb": int(r.verb), "noun": int(r.noun), "action": int(r.action)} for _, r in seg_v.iterrows()]
    out = {
        "video": args.video, "participant": seg_v.participant_id.iloc[0], "tag": args.tag,
        "duration": float(pd.read_csv(paths.EPIC_ANNOTATIONS / "EPIC_100_video_info.csv").set_index("video_id").loc[args.video, "duration"]),
        "step_s": 0.25, "alpha_what": args.alpha_what, "alpha_time": args.alpha_time, "gamma": args.gamma,
        "q_time": round(q_time, 3), "n_cal": {"what": int(has.sum()), "time": len(s_tu)},
        "verbs": verbs, "nouns": nouns, "actions": {str(a): str(vocab.names[a]) for a in used},
        "segments": segments, "marks": marks, "steps": steps,
        "summary": {"protocol_top5_hit": float(np.mean([m["hit"] for m in marks])), "n_actions": len(marks),
                    "imminence_auroc_1s": auroc, "time_interval_coverage": time_cov[0] / time_cov[1],
                    "verb_set_coverage": revealed["v"][0] / max(1, revealed["v"][1]),
                    "noun_set_coverage": revealed["n"][0] / max(1, revealed["n"][1]),
                    "mean_verb_set": float(np.mean([len(s["vs"]) for s in steps])),
                    "mean_noun_set": float(np.mean([len(s["ns"]) for s in steps])),
                    **static_ref},
    }
    dst = paths.REPO_ROOT / "demo" / "media" / f"{args.video}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print(json.dumps({"file": str(dst), "kb": round(dst.stat().st_size / 1024), "steps": len(steps),
                      "q_time": q_time, **out["summary"]}, indent=2))


if __name__ == "__main__":
    main()
