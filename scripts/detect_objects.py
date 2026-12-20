"""Cycle 9 (issue #2): open-vocabulary object detection on a demo video with OWLv2.

The detector is prompted with the EPIC-KITCHENS noun vocabulary ("a photo of a chopping board", ...),
minus nouns that have no meaningful box (water, heat, floor, ...). Text embeddings are computed
once; each frame only goes through the image tower. Frames are decoded with ffmpeg at --fps.

OWLv2 pads every image to a square (bottom/right), so predicted boxes are relative to the padded
square; we convert them back to the real frame and normalise to [0, 1].

Usage: .venv/bin/python scripts/detect_objects.py --video P08_14 [--fps 10 --threshold 0.25]
       .venv/bin/python scripts/detect_objects.py --video Shoplifting001_x264 --source <file> \
           --vocab configs/cctv_vocab.txt --out demo/media/cctv/Shoplifting001_x264_objects.json
Output: demo/media/{video}_objects.json (git-ignored), or --out
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dss import paths


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou: float) -> torch.Tensor:
    """Greedy non-maximum suppression; returns kept indices sorted by score (a few hundred boxes at most)."""
    order = scores.argsort(descending=True)
    boxes = boxes[order]
    ious = box_iou(boxes, boxes)
    keep = torch.ones(len(order), dtype=torch.bool, device=boxes.device)
    for i in range(len(order)):
        if keep[i]:
            keep[i + 1:] &= ious[i, i + 1:] <= iou
    return order[keep]


def batched_nms(boxes, scores, classes, iou):
    """NMS within each class (offset trick: boxes of different classes never overlap)."""
    if len(boxes) == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    offset = classes.to(boxes.dtype)[:, None] * (boxes.max() + 1)
    return nms(boxes + offset, scores, iou)

MODEL_ID = "google/owlv2-base-patch16-ensemble"
NOT_BOXABLE = {"water", "food", "top", "skin", "heat", "mixture", "stock", "light", "rest", "alarm", "kitchen",
               "floor", "power", "air", "wall", "face", "recipe", "liquid", "pith", "button", "handle", "knob",
               "label", "seed", "powder", "paste", "sauce", "spice", "spreads", "drink", "vegetable", "fruit",
               "utensil", "holder", "cover", "wrap", "rubbish", "stand", "sheets", "stalk", "wire", "cap"}


def pretty(noun: str) -> str:
    """EPIC nouns are 'head:modifier[:modifier]' ('board:chopping', 'machine:sous:vide')."""
    if noun == "scotch:egg":
        return "scotch egg"
    head, *mods = noun.split(":")
    return " ".join(mods + [head])


def temporal_filter(frames_: list[dict], iou: float = 0.3) -> list[dict]:
    """Keep a box only if the same label overlaps it in the previous or next sampled frame.

    Removes one-frame flashes (most false positives). It looks 1 frame (0.1 s) ahead, which is fine
    for an offline visualisation; it is never used as model input.
    """
    out = []
    for i, f in enumerate(frames_):
        kept = []
        for b in f["b"]:
            ok = False
            for j in (i - 1, i + 1):
                if 0 <= j < len(frames_):
                    for c in frames_[j]["b"]:
                        if c[4] == b[4] and float(box_iou(torch.tensor([b[:4]]), torch.tensor([c[:4]]))[0, 0]) >= iou:
                            ok = True
                            break
                if ok:
                    break
            if ok:
                kept.append(b)
        out.append({"t": f["t"], "b": kept})
    return out


def frames(path: str, fps: float, width: int):
    """Yield (t, HxWx3 uint8) decoded by ffmpeg at a fixed rate, scaled to `width`."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    w0, h0 = map(int, probe.stdout.strip().split(","))
    h = int(round(h0 * width / w0 / 2) * 2)
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={fps},scale={width}:{h}",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n, size = 0, width * h * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield n / fps, np.frombuffer(buf, np.uint8).reshape(h, width, 3)
        n += 1
    proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="P08_14")
    ap.add_argument("--source", default=None, help="video file (default data/raw/videos/{video}.MP4)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--threshold", type=float, default=0.30)
    ap.add_argument("--max-boxes", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--hand-threshold", type=float, default=0.35, help="hands are frequent: stricter threshold")
    ap.add_argument("--vocab", default=None, help="text file, one label per line (default: the EPIC nouns)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=960, help="frames are scaled to this width before detection")
    args = ap.parse_args()
    os.environ.setdefault("HF_HOME", str(paths.DATA_ROOT / "models" / "hf"))
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    dev = torch.device("cuda")
    proc = Owlv2Processor.from_pretrained(MODEL_ID)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()

    if args.vocab:
        labels = [l.strip() for l in open(args.vocab) if l.strip() and not l.startswith("#")]
        noun_ids = [-1] * len(labels)
    else:
        nouns = pd.read_csv(paths.EPIC_ANNOTATIONS / "EPIC_100_noun_classes.csv").sort_values("id")
        keep = nouns[~nouns.key.isin(NOT_BOXABLE)]
        labels = [pretty(k) for k in keep.key]
        noun_ids = keep.id.tolist()

    # text embeddings once (via the full forward on a dummy image, so they match exactly what forward uses)
    dummy = np.zeros((64, 64, 3), np.uint8)
    enc = proc(text=[[f"a photo of a {l}" for l in labels]], images=dummy, return_tensors="pt").to(dev)
    with torch.no_grad():
        q_embeds, _, _ = model.image_text_embedder(input_ids=enc["input_ids"], pixel_values=enc["pixel_values"].half(),
                                                   attention_mask=enc["attention_mask"])
    q_embeds = q_embeds.reshape(1, len(labels), -1)
    q_mask = torch.ones(1, len(labels), dtype=torch.bool, device=dev)
    hand = labels.index("hand") if "hand" in labels else -1

    src = args.source or str(paths.DATA_ROOT / "raw" / "videos" / f"{args.video}.MP4")
    out_frames, t0, batch = [], time.time(), []

    @torch.no_grad()
    def flush(batch):
        imgs = [im for _, im in batch]
        h, w = imgs[0].shape[:2]
        side = max(h, w)
        pv = proc.image_processor(images=imgs, return_tensors="pt")["pixel_values"].to(dev).half()
        feature_map, _ = model.image_embedder(pixel_values=pv)[:2]
        B, ph, pw, D = feature_map.shape
        feats = feature_map.reshape(B, ph * pw, D)
        logits, _ = model.class_predictor(feats, q_embeds.expand(B, -1, -1), q_mask.expand(B, -1))
        boxes = model.box_predictor(feats, feature_map)                      # (B, P, 4) cx, cy, w, h in padded square
        scores = torch.sigmoid(logits.float())                               # (B, P, Q)
        for (t, _), sc, bx in zip(batch, scores, boxes.float()):
            s, lab = sc.max(-1)
            thr = torch.where(lab == hand, args.hand_threshold, args.threshold)
            ok = s >= thr
            s, lab, bx = s[ok], lab[ok], bx[ok]
            xyxy = torch.stack([bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2,
                                bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2], -1) * side
            keep_i = batched_nms(xyxy, s, lab, 0.3)                          # duplicates of the same class
            keep_i = keep_i[nms(xyxy[keep_i], s[keep_i], 0.7)]               # the same object under two names
            keep_i = keep_i[: args.max_boxes]
            xyxy = xyxy[keep_i].clamp(min=0)
            xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] / w).clamp(0, 1)
            xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] / h).clamp(0, 1)
            out_frames.append({"t": round(t, 3), "b": [[round(float(v), 4) for v in xy] + [int(l), round(float(c), 3)]
                                                        for xy, l, c in zip(xyxy, lab[keep_i], s[keep_i])]})

    for t, im in frames(src, args.fps, args.width):
        batch.append((t, im))
        if len(batch) == args.batch:
            flush(batch)
            batch = []
    if batch:
        flush(batch)
    secs = time.time() - t0
    raw_boxes = float(np.mean([len(f["b"]) for f in out_frames]))
    out_frames = temporal_filter(out_frames)
    n_boxes = [len(f["b"]) for f in out_frames]
    out = {"video": args.video, "model": MODEL_ID, "fps": args.fps, "threshold": args.threshold,
           "hand_threshold": args.hand_threshold, "labels": labels, "noun_ids": noun_ids, "frames": out_frames,
           "stats": {"frames": len(out_frames), "seconds": round(secs, 1), "fps_processed": round(len(out_frames) / secs, 1),
                     "mean_boxes_before_filter": raw_boxes, "mean_boxes": float(np.mean(n_boxes)), "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}}
    dst = Path(args.out) if args.out else paths.REPO_ROOT / "demo" / "media" / f"{args.video}_objects.json"
    dst.write_text(json.dumps(out, separators=(",", ":")))
    counts = pd.Series([labels[b[4]] for f in out_frames for b in f["b"]]).value_counts()
    print(json.dumps(out["stats"]), "\nmost frequent:", counts.head(15).to_dict())


if __name__ == "__main__":
    main()
