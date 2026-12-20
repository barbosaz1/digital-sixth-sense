"""EPIC-KITCHENS-100 annotations and the action-anticipation protocol.

Sources (CC BY-NC 4.0):
- official annotations: github.com/epic-kitchens/epic-kitchens-100-annotations
- action vocabulary and per-segment action ids: github.com/fpv-iplab/rulstm (RULSTM/data/ek100)

A *segment* is one annotated action: [start, stop] seconds, verb, noun, action = (verb, noun).
The anticipation protocol observes the video up to ``t_obs = start - tau_a`` and must predict the
segment's verb, noun and action (official tau_a = 1 s).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dss import paths

SPLIT_FILES = {
    "train": ("EPIC_100_train.csv", "training.csv"),
    "validation": ("EPIC_100_validation.csv", "validation.csv"),
}
RULSTM_COLUMNS = ["narration_id", "video_id", "start_frame_30", "stop_frame_30", "verb", "noun", "action"]


def parse_timestamp(ts: str) -> float:
    """'HH:MM:SS.ff' -> seconds as float. Example: '00:01:02.50' -> 62.5."""
    hours, minutes, seconds = ts.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


@dataclass(frozen=True)
class ActionVocab:
    """The 3806 (verb, noun) pairs used as action classes, plus the maps action -> verb / noun."""

    names: np.ndarray        # (A,) str, e.g. "take tap"
    action_verb: np.ndarray  # (A,) int, verb id of each action
    action_noun: np.ndarray  # (A,) int, noun id of each action
    n_verbs: int
    n_nouns: int

    @property
    def n_actions(self) -> int:
        return len(self.names)


def load_action_vocab(root: Path = paths.RULSTM_EK100) -> ActionVocab:
    df = pd.read_csv(root / "actions.csv").sort_values("id")
    if not np.array_equal(df["id"].to_numpy(), np.arange(len(df))):
        raise ValueError("actions.csv ids are not contiguous 0..A-1")
    verbs = pd.read_csv(paths.EPIC_ANNOTATIONS / "EPIC_100_verb_classes.csv")
    nouns = pd.read_csv(paths.EPIC_ANNOTATIONS / "EPIC_100_noun_classes.csv")
    return ActionVocab(
        names=df["action"].to_numpy(),
        action_verb=df["verb"].to_numpy(),
        action_noun=df["noun"].to_numpy(),
        n_verbs=len(verbs),
        n_nouns=len(nouns),
    )


def load_segments(split: str) -> pd.DataFrame:
    """One row per annotated segment, with times in seconds and the RU-LSTM action id.

    Columns: narration_id, participant_id, video_id, start, stop, narration, verb, noun, action.
    """
    official_name, rulstm_name = SPLIT_FILES[split]
    official = pd.read_csv(paths.EPIC_ANNOTATIONS / official_name)
    rulstm = pd.read_csv(paths.RULSTM_EK100 / rulstm_name, header=None, names=RULSTM_COLUMNS)

    df = official.merge(rulstm[["narration_id", "action", "start_frame_30"]], on="narration_id", how="inner",
                        validate="one_to_one")
    if len(df) != len(official):
        raise ValueError(f"{split}: {len(official) - len(df)} segments have no RU-LSTM action id")

    df = df.assign(
        start=df["start_timestamp"].map(parse_timestamp),
        stop=df["stop_timestamp"].map(parse_timestamp),
    ).rename(columns={"verb_class": "verb", "noun_class": "noun", "verb": "verb_name", "noun": "noun_name"})
    columns = ["narration_id", "participant_id", "video_id", "start", "stop", "narration", "verb", "noun", "action",
               "start_frame_30"]
    # Stable order: by video, then start time, then the narration index (ties exist).
    df["_idx"] = df["narration_id"].str.rsplit("_", n=1).str[1].astype(int)
    df = df.sort_values(["video_id", "start", "_idx"], kind="stable").reset_index(drop=True)
    return df[columns]


def build_anticipation_samples(segments: pd.DataFrame, tau_a: float = 1.0) -> pd.DataFrame:
    """Add the observation time and the context available at that time to every segment.

    For segment i in a video:
      t_obs       = start_i - tau_a          (the model sees nothing after this instant)
      prev_action = action of the latest segment j with start_j <= t_obs  (-1 if none)
      prev_age    = t_obs - start_j          (how long ago the previous action started; NaN if none)

    Segments may overlap in EPIC-KITCHENS, so "previous" is defined by start time only.
    Because start_i > t_obs, a segment can never be its own context (no label leakage).
    """
    if tau_a <= 0:
        # tau_a = 0 would make t_obs == start, so a segment would be found as its own context.
        raise ValueError("tau_a must be > 0 (anticipation, not recognition)")
    out = segments.copy()
    out["t_obs"] = out["start"] - tau_a
    prev_action = np.full(len(out), -1, dtype=np.int64)
    prev_age = np.full(len(out), np.nan)

    for _, idx in out.groupby("video_id", sort=False).indices.items():
        starts = out["start"].to_numpy()[idx]
        order = np.argsort(starts, kind="stable")
        sorted_idx, sorted_starts = idx[order], starts[order]
        actions = out["action"].to_numpy()[sorted_idx]
        t_obs = out["t_obs"].to_numpy()[sorted_idx]
        # position of the last start <= t_obs
        pos = np.searchsorted(sorted_starts, t_obs, side="right") - 1
        has_prev = pos >= 0
        prev_action[sorted_idx[has_prev]] = actions[pos[has_prev]]
        prev_age[sorted_idx[has_prev]] = t_obs[has_prev] - sorted_starts[pos[has_prev]]

    out["prev_action"] = prev_action
    out["prev_age"] = prev_age
    return out


def inter_start_gaps(segments: pd.DataFrame) -> np.ndarray:
    """Seconds between consecutive segment starts within each video (the raw material of "when")."""
    gaps = segments.sort_values(["video_id", "start"]).groupby("video_id")["start"].diff()
    return gaps.dropna().to_numpy()


def overlap_fraction(segments: pd.DataFrame) -> float:
    """Fraction of segments that start before the previous segment (by start) has stopped."""
    df = segments.sort_values(["video_id", "start"])
    prev_stop = df.groupby("video_id")["stop"].shift()
    return float((df["start"] < prev_stop).mean())


def split_by_video(segments: pd.DataFrame, tune_fraction: float = 0.1, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole videos for hyper-parameter tuning, so no scene appears on both sides."""
    videos = np.array(sorted(segments["video_id"].unique()))
    rng = np.random.default_rng(seed)
    n_tune = max(1, int(round(tune_fraction * len(videos))))
    tune_videos = set(rng.choice(videos, size=n_tune, replace=False))
    is_tune = segments["video_id"].isin(tune_videos)
    return segments[~is_tune].reset_index(drop=True), segments[is_tune].reset_index(drop=True)


def load_id_subset(name: str) -> set[str]:
    """RU-LSTM evaluation subsets of the validation split: 'tail_actions', 'tail_verbs', 'tail_nouns', 'unseen'."""
    files = {
        "tail_actions": "validation_tail_actions_ids.csv",
        "tail_verbs": "validation_tail_verbs_ids.csv",
        "tail_nouns": "validation_tail_nouns_ids.csv",
        "unseen": "validation_unseen_participants_ids.csv",
    }
    ids = pd.read_csv(paths.RULSTM_EK100 / files[name], header=None)[0]
    return set(ids.astype(str))
