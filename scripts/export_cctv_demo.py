"""Cycle 11 (issue #4): export the CCTV demo (scores, alarms, classes) for real UCF-Crime test videos.

Model: the 3 seeds of cycle 10 averaged (mean of the snippet probabilities and class softmax), with
the same causal smoothing. The alarm thresholds are calibrated for this ensemble on the held-out
normal training videos, one per period of configs/store_hours.json.

Timing is causal and honest: snippet i covers frames [16 i, 16 i + 16), so its score only exists from
the END of the snippet, t = 16 (i + 1) / fps. The page shows the last complete snippet.

Usage: .venv/bin/python scripts/export_cctv_demo.py --video-dir data/raw/ucf_crime/test_videos [--normal 6]
Output: demo/media/cctv/index.json, demo/media/cctv/{video}.json, demo/media/cctv/{video}.mp4 (git-ignored)
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from dss import paths
from dss.surveillance import alarm, ucf
from dss.surveillance.model import CausalAnomalyNet


def load_models(tag: str, seeds: list[int], dev) -> list[CausalAnomalyNet]:
    models = []
    for s in seeds:
        ck = torch.load(paths.DATA_ROOT / "checkpoints" / f"ucf_{tag}_seed{s}.pt", map_location=dev)
        a = ck["args"]
        m = CausalAnomalyNet(d=a["d_model"], dropout=a["dropout"], input_dropout=a["input_dropout"]).to(dev).eval()
        m.load_state_dict(ck["state"])
        models.append(m)
    return models


@torch.no_grad()
def ensemble_scores(models, v: ucf.Video, dev, smooth: int):
    x = torch.from_numpy(ucf.load(v, 0))[None].to(dev)
    ps, cs = [], []
    for m in models:
        a, c = m(x)
        ps.append(torch.sigmoid(a[0]))
        cs.append(torch.softmax(c[0], -1))
    p = torch.stack(ps).mean(0).cpu().numpy()
    return alarm.causal_smooth(p, smooth), torch.stack(cs).mean(0).cpu().numpy()


def probe(path: Path) -> tuple[float, float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=avg_frame_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)
    num, den = map(float, d["streams"][0]["avg_frame_rate"].split("/"))
    return num / den, float(d["format"]["duration"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", required=True, help="folder with the extracted test videos (searched recursively)")
    ap.add_argument("--tag", default="tcn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--normal", type=int, default=6, help="how many normal test videos to include")
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--window-sec", type=float, default=60.0)
    ap.add_argument("--schedule", default=str(paths.REPO_ROOT / "configs" / "store_hours.json"))
    ap.add_argument("--no-video", action="store_true", help="skip transcoding")
    args = ap.parse_args()
    dev = torch.device("cuda")
    models = load_models(args.tag, args.seeds, dev)
    sp, ann = ucf.splits(), ucf.read_annotations()

    # calibration of the ensemble (held-out normal training videos), then one threshold per period
    window = int(round(args.window_sec / ucf.SNIPPET_SEC))
    cal_max = alarm.window_maxima([ensemble_scores(models, v, dev, args.smooth)[0] for v in sp["cal"]], window)
    sched = alarm.Schedule.from_json(Path(args.schedule))
    thr = sched.thresholds(cal_max)

    files = {p.stem: p for p in Path(args.video_dir).rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mkv")}
    test = {v.name: v for v in sp["test"]}
    theft = [n for n, v in test.items() if v.label in ucf.THEFT and n in files]
    rng = np.random.default_rng(0)
    normals = sorted(n for n, v in test.items() if not v.anomalous and n in files)
    normals = sorted(rng.choice(normals, size=min(args.normal, len(normals)), replace=False).tolist())
    missing = [n for n, v in test.items() if v.label in ucf.THEFT and n not in files]
    print(f"{len(theft)} theft videos, {len(normals)} normal, missing theft videos: {missing}")

    out_dir = paths.REPO_ROOT / "demo" / "media" / "cctv"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for name in sorted(theft) + normals:
        v = test[name]
        fps, duration = probe(files[name])
        p, cls = ensemble_scores(models, v, dev, args.smooth)
        snip = ucf.SNIPPET_FRAMES / fps
        segs = [[s / fps, e / fps] for s, e in ann.get(name, [])]
        alarms = {k: float((p > q).mean()) for k, q in thr.items()}
        rec = {"video": name, "label": v.label, "theft": v.label in ucf.THEFT, "fps": fps, "duration": duration,
               "snippet_s": snip, "p": [round(float(x), 4) for x in p],
               "cls": [[round(float(x), 3) for x in row] for row in cls], "segments": segs}
        (out_dir / f"{name}.json").write_text(json.dumps(rec, separators=(",", ":")))
        if not args.no_video and not (out_dir / f"{name}.mp4").exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(files[name]), "-an", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "23", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                            "-movflags", "+faststart", str(out_dir / f"{name}.mp4")], check=True)
        index.append({"video": name, "label": v.label, "theft": v.label in ucf.THEFT, "duration": round(duration, 1),
                      "segments": segs, "time_in_alarm": alarms})
        print(f"{name:28s} {v.label:12s} {duration:7.1f} s  in alarm (open/closing/closed): "
              + " ".join(f"{alarms[k]:.2f}" for k in thr))
    (out_dir / "index.json").write_text(json.dumps({
        "model": f"causal TCN, mean of seeds {args.seeds}", "classes": ucf.CLASSES, "theft_classes": ucf.THEFT,
        "schedule": [vars(pp) for pp in sched.periods], "thresholds": thr, "window_s": args.window_sec,
        "calibration_windows": int(len(cal_max)), "videos": index}, indent=1))
    print("thresholds:", {k: round(q, 3) for k, q in thr.items()})


if __name__ == "__main__":
    main()
