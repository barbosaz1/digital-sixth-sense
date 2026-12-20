"""Compact per-segment feature cache built from the RU-LSTM per-frame LMDB features.

For each segment starting at 30-fps frame s, we keep the features at
    t_k = s/30 - 0.25*k,  k = 14..1   ->   frame_k = floor(30 * t_k)   (never a frame after t_k)
so the cache has shape (N, 14, D), float16. Step j (0-based) corresponds to k = 14 - j, i.e. the
last step (j = 13) is 0.25 s before the action and step j is (14 - j) * 0.25 s before it.

For anticipation time tau_a, a model may only use steps with (14 - j) * 0.25 >= tau_a.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

N_STEPS = 14
STEP_S = 0.25
FPS = 30
KEY_TEMPLATE = "{video}_frame_{frame:010d}.jpg"


def anchored_frames(start_frame_30: np.ndarray, n_steps: int = N_STEPS, step_s: float = STEP_S,
                    fps: int = FPS) -> np.ndarray:
    """(N,) start frames -> (N, n_steps) frame indices, oldest first. Clamped to >= 1 (first frame).

    Uses integer arithmetic where possible to avoid float rounding (e.g. 0.25 s = 7.5 frames).
    """
    start_s = np.asarray(start_frame_30, dtype=np.float64)[:, None] / fps
    offsets = step_s * np.arange(n_steps, 0, -1, dtype=np.float64)[None, :]     # 3.5 ... 0.25
    frames = np.floor((start_s - offsets) * fps + 1e-9).astype(np.int64)
    return np.maximum(frames, 1)


def usable_steps(tau_a: float, n_steps: int = N_STEPS, step_s: float = STEP_S) -> np.ndarray:
    """Boolean (n_steps,) mask of the steps a model may see for anticipation time tau_a."""
    seconds_before = step_s * np.arange(n_steps, 0, -1)
    return seconds_before >= tau_a - 1e-9


def read_frame_table(lmdb_path: Path, unique: pd.DataFrame, dtype=np.float16, out: np.ndarray | None = None,
                     log_every: int = 200_000) -> tuple[np.ndarray, int, int, int]:
    """Read the features of every (video, frame) row of ``unique`` (sorted for sequential access).

    Missing keys fall back to the nearest *earlier* frame of the same video (at most 1 s back), never
    a later one. ``out`` may be a pre-allocated array/memmap of shape (len(unique), D).
    Returns (table, dim, n_missing, n_fallback).
    """
    import lmdb  # optional dependency (train extra)

    env = lmdb.open(str(lmdb_path), readonly=True, lock=False, readahead=False, max_readers=1)
    with env.begin(buffers=True) as txn:
        first = txn.get(KEY_TEMPLATE.format(video=unique.video.iloc[0], frame=int(unique.frame.iloc[0])).encode())
        dim = len(np.frombuffer(first, np.float32))
        table = np.zeros((len(unique), dim), dtype=dtype) if out is None else out
        missing, fallback = 0, 0
        for i, (video, frame) in enumerate(zip(unique.video.to_numpy(), unique.frame.to_numpy())):
            value = None
            f = int(frame)
            while value is None and f >= 1 and int(frame) - f <= 30:     # look back at most 1 s
                value = txn.get(KEY_TEMPLATE.format(video=video, frame=f).encode())
                f -= 1
            if value is None:
                missing += 1
            else:
                fallback += int(f + 1 != frame)
                table[i] = np.frombuffer(value, np.float32)
            if log_every and i % log_every == 0:
                print(f"  {lmdb_path.name}: {i}/{len(unique)} frames", flush=True)
    env.close()
    return table, dim, missing, fallback


def extract_anchored(lmdb_path: Path, segments: pd.DataFrame, out_path: Path, dim: int | None = None,
                     dtype=np.float16, log_every: int = 200_000) -> dict:
    """Read every needed frame once (sorted by key, i.e. by video then frame) and write a memmap.

    Writes <out_path>.npy (N, 14, D) and <out_path>.json (metadata). Missing keys are reported
    and filled with the nearest earlier available frame of the same video (never a later one).
    """
    frames = anchored_frames(segments["start_frame_30"].to_numpy())
    videos = segments["video_id"].to_numpy()
    n = len(segments)

    # unique (video, frame) pairs, sorted -> mostly sequential reads
    pairs = pd.DataFrame({"video": np.repeat(videos, N_STEPS), "frame": frames.ravel()})
    unique = pairs.drop_duplicates().sort_values(["video", "frame"]).reset_index(drop=True)
    table, dim, missing, fallback = read_frame_table(lmdb_path, unique, dtype=dtype, log_every=log_every)

    # scatter the unique table back to (N, 14, D)
    index = pd.MultiIndex.from_frame(unique[["video", "frame"]])
    pos = index.get_indexer(pd.MultiIndex.from_frame(pairs))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = np.lib.format.open_memmap(out_path.with_suffix(".npy"), mode="w+", dtype=dtype, shape=(n, N_STEPS, dim))
    pos = pos.reshape(n, N_STEPS)
    for s in range(0, n, 4096):                      # chunked: never a second full copy in RAM
        cache[s:s + 4096] = table[pos[s:s + 4096]]
    cache.flush()
    meta = {"n_segments": n, "n_steps": N_STEPS, "step_s": STEP_S, "dim": int(dim), "dtype": np.dtype(dtype).name,
            "unique_frames": int(len(unique)), "missing_frames": int(missing), "fallback_frames": int(fallback),
            "narration_ids_sha": _ids_digest(segments["narration_id"]), "source": str(lmdb_path)}
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def load_anchored(path: Path, segments: pd.DataFrame | None = None) -> np.ndarray:
    """Memory-map a cache; if ``segments`` is given, check it was built for exactly those rows."""
    meta = json.loads(path.with_suffix(".json").read_text())
    if segments is not None and meta["narration_ids_sha"] != _ids_digest(segments["narration_id"]):
        raise ValueError(f"{path} was built for a different set/order of segments")
    return np.load(path.with_suffix(".npy"), mmap_mode="r")


def _ids_digest(ids: pd.Series) -> str:
    import hashlib
    return hashlib.sha1("\n".join(ids.astype(str)).encode()).hexdigest()
