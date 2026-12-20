"""UCF-Crime with the CLIP ViT-B/16 features released by VadCLIP (Wu et al., AAAI 2024).

One feature row = one snippet of 16 frames at 30 fps (0.533 s). Training videos come with 10
spatial crops (`name__0.npy` ... `name__9.npy`) and only a video-level label (weak supervision).
Test videos have one crop and frame-level annotations (start/end of up to two anomalous segments).

Splits (video level, seed 0, drawn from the official TRAIN list only):
  train : the rest
  tune  : 10% of the normal and 10% of the anomalous videos -> early stopping (video-level AUC)
  cal   : 15% of the normal videos -> conformal alarm threshold (never seen in training)
The official test list is used only for reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dss import paths

SNIPPET_FRAMES = 16
FPS = 30.0
SNIPPET_SEC = SNIPPET_FRAMES / FPS
CLASSES = ["Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion", "Fighting", "RoadAccidents",
           "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism"]          # 13 anomaly classes
THEFT = ["Burglary", "Robbery", "Shoplifting", "Stealing"]                          # the family issue #3 is about


@dataclass
class Video:
    name: str            # e.g. "Shoplifting001_x264"
    label: str           # "Normal" or one of CLASSES
    files: list[Path]    # one per crop

    @property
    def anomalous(self) -> bool:
        return self.label != "Normal"


def feature_root() -> Path:
    return paths.UCF_CRIME / "UCFClipFeatures"


def _local(p: str, root: Path) -> Path:
    """The released lists hold the authors' absolute paths; keep only <Class>/<file>."""
    parts = Path(p).parts
    return root / parts[-2] / parts[-1]


def read_list(csv: Path, root: Path | None = None) -> list[Video]:
    root = root or feature_root()
    df = pd.read_csv(csv)
    vids: dict[str, Video] = {}
    for p, lab in zip(df["path"], df["label"]):
        name = Path(p).name.rsplit("__", 1)[0]
        vids.setdefault(name, Video(name, lab, [])).files.append(_local(p, root))
    return list(vids.values())


def lists_dir() -> Path:
    return paths.UCF_CRIME / "vadclip_repo" / "list"


def splits(seed: int = 0, tune_frac: float = 0.1, cal_frac: float = 0.15) -> dict[str, list[Video]]:
    train = read_list(lists_dir() / "ucf_CLIP_rgb.csv")
    test = read_list(lists_dir() / "ucf_CLIP_rgbtest.csv")
    rng = np.random.default_rng(seed)
    out = {"train": [], "tune": [], "cal": [], "test": test}
    for group in ([v for v in train if not v.anomalous], [v for v in train if v.anomalous]):
        idx = rng.permutation(len(group))
        n_tune = int(round(tune_frac * len(group)))
        n_cal = int(round(cal_frac * len(group))) if not group[0].anomalous else 0
        for k, i in enumerate(idx):
            part = "tune" if k < n_tune else "cal" if k < n_tune + n_cal else "train"
            out[part].append(group[i])
    return out


def read_annotations(path: Path | None = None) -> dict[str, list[tuple[int, int]]]:
    """Temporal_Anomaly_Annotation.txt: name class s1 e1 s2 e2 (frames, -1 = no segment)."""
    path = path or lists_dir() / "Temporal_Anomaly_Annotation.txt"
    ann = {}
    for line in path.read_text().splitlines():
        f = line.split()
        if not f:
            continue
        segs = [(int(f[i]), int(f[i + 1])) for i in (2, 4) if int(f[i]) != -1 and int(f[i + 1]) != -1]
        ann[f[0]] = segs
    return ann


def snippet_labels(n_snippets: int, segments: list[tuple[int, int]]) -> np.ndarray:
    """Frame-level truth (as in the official evaluation) folded to snippets: a snippet is anomalous if
    any of its 16 frames is. Kept for the early-warning analysis; AUC is computed on frames."""
    frames = frame_labels(n_snippets, segments)
    return frames.reshape(n_snippets, SNIPPET_FRAMES).max(1)


def frame_labels(n_snippets: int, segments: list[tuple[int, int]]) -> np.ndarray:
    """Same convention as VadCLIP's make_gt_ucf.py: n_snippets * 16 frames, gt[s:e] = 1."""
    gt = np.zeros(n_snippets * SNIPPET_FRAMES, np.float32)
    for s, e in segments:
        gt[s:e] = 1.0
    return gt


def load(v: Video, crop: int = 0) -> np.ndarray:
    return np.load(v.files[min(crop, len(v.files) - 1)], allow_pickle=False).astype(np.float32)
