"""Regular 4-fps feature grid over whole videos, and the joint "what + when" samples built on it.

Grid: for every video, step k = 1..floor(4 * duration) at t_k = 0.25 k s, frame = floor(30 t_k).
All videos are concatenated into one (S, D) float16 array; ``offset[video]`` gives the first row.

When-samples (cycle 6): an observation time t = t_k (k >= 14, so 3.5 s of history exist). Targets:
  delta  = (first segment start strictly after t) - t, capped at ``horizon`` (censored if larger / none)
  next_action = action of that segment (-1 if censored)
The model sees grid rows k-13..k (frames up to and including t), never anything later.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dss import paths
from dss.data.features import read_frame_table

STEP_S = 0.25
FPS = 30
HISTORY = 14


def video_durations(video_ids) -> pd.Series:
    info = pd.read_csv(paths.EPIC_ANNOTATIONS / "EPIC_100_video_info.csv").set_index("video_id")
    return info.loc[sorted(set(video_ids)), "duration"]


def grid_layout(durations: pd.Series) -> tuple[pd.DataFrame, dict[str, int]]:
    """Rows (video, k, frame) of the grid and the row offset of each video."""
    rows, offset, pos = [], {}, 0
    for video, dur in durations.items():
        k = np.arange(1, int(np.floor(dur / STEP_S)) + 1)
        frames = np.floor(k * STEP_S * FPS + 1e-9).astype(np.int64)
        rows.append(pd.DataFrame({"video": video, "k": k, "frame": np.maximum(frames, 1)}))
        offset[video] = pos
        pos += len(k)
    return pd.concat(rows, ignore_index=True), offset


def extract_grid(lmdb_path: Path, video_ids, out_path: Path, dtype=np.float16) -> dict:
    durations = video_durations(video_ids)
    layout, offset = grid_layout(durations)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    first_dim = {"obj": 352}.get(lmdb_path.name, 1024)
    mm = np.lib.format.open_memmap(out_path.with_suffix(".npy"), mode="w+", dtype=dtype,
                                   shape=(len(layout), first_dim))
    _, dim, missing, fallback = read_frame_table(lmdb_path, layout[["video", "frame"]], dtype=dtype, out=mm)
    if dim != first_dim:
        raise ValueError(f"unexpected feature size {dim} for {lmdb_path.name}")
    mm.flush()
    meta = {"rows": len(layout), "dim": dim, "offset": offset, "n_steps": {v: int(n) for v, n in
            layout.groupby("video").size().items()}, "missing_frames": missing, "fallback_frames": fallback,
            "step_s": STEP_S, "source": str(lmdb_path)}
    out_path.with_suffix(".json").write_text(json.dumps(meta))
    return {k: v for k, v in meta.items() if k not in ("offset", "n_steps")}


def build_when_samples(segments: pd.DataFrame, n_steps: dict[str, int], offset: dict[str, int],
                       stride: int = 4, horizon: float = 8.0) -> pd.DataFrame:
    """One sample every ``stride`` grid steps (stride 4 = 1 Hz) from k = HISTORY on, in every video."""
    out = []
    for video, seg in segments.groupby("video_id", sort=True):
        starts = np.sort(seg["start"].to_numpy())
        actions = seg.sort_values("start")["action"].to_numpy()
        k = np.arange(HISTORY, n_steps[video] + 1, stride)
        t = k * STEP_S
        nxt = np.searchsorted(starts, t, side="right")          # first start strictly after t
        has_next = nxt < len(starts)
        delta = np.full(len(t), np.inf)
        delta[has_next] = starts[nxt[has_next]] - t[has_next]
        censored = delta > horizon
        next_action = np.where(has_next & ~censored, actions[np.minimum(nxt, len(starts) - 1)], -1)
        out.append(pd.DataFrame({"video_id": video, "k": k, "t": t, "row": offset[video] + k - 1,
                                 "delta": np.minimum(delta, horizon), "censored": censored,
                                 "next_action": next_action}))
    return pd.concat(out, ignore_index=True)
