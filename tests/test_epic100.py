import numpy as np
import pandas as pd
import pytest

from dss.data.epic100 import build_anticipation_samples, inter_start_gaps, overlap_fraction, parse_timestamp, split_by_video


def test_parse_timestamp():
    assert parse_timestamp("00:00:00.14") == pytest.approx(0.14)
    assert parse_timestamp("00:01:02.50") == pytest.approx(62.5)
    assert parse_timestamp("01:00:00.00") == pytest.approx(3600.0)


def _toy():
    # video V1: overlapping segments; video V2: a single segment
    return pd.DataFrame({
        "narration_id": ["V1_0", "V1_1", "V1_2", "V1_3", "V2_0"],
        "video_id": ["V1", "V1", "V1", "V1", "V2"],
        "start": [0.0, 1.5, 2.0, 5.0, 3.0],
        "stop": [3.0, 2.5, 4.0, 6.0, 4.0],
        "action": [10, 11, 12, 13, 20],
    })


def test_previous_action_uses_only_segments_started_before_t_obs():
    s = build_anticipation_samples(_toy(), tau_a=1.0)
    # V1_0: t_obs=-1 -> nothing before
    # V1_1: t_obs=0.5 -> V1_0 (start 0.0)
    # V1_2: t_obs=1.0 -> V1_0 (V1_1 starts at 1.5 > 1.0)
    # V1_3: t_obs=4.0 -> V1_2 (latest start <= 4.0), although V1_0/V1_2 overlap
    # V2_0: t_obs=2.0 -> nothing in V2 (other videos never leak in)
    assert s["prev_action"].tolist() == [-1, 10, 10, 12, -1]
    assert s.loc[3, "prev_age"] == pytest.approx(2.0)
    assert np.isnan(s.loc[0, "prev_age"])


def test_tau_zero_is_rejected_because_it_would_leak_the_label():
    # with tau_a = 0, t_obs == start and the segment would be its own "previous action"
    with pytest.raises(ValueError):
        build_anticipation_samples(_toy(), tau_a=0.0)


def test_gaps_and_overlap():
    toy = _toy()
    assert sorted(inter_start_gaps(toy).tolist()) == [0.5, 1.5, 3.0]
    assert overlap_fraction(toy) == pytest.approx(2 / 5)  # V1_1 and V1_2 start before the previous stops


def test_split_by_video_is_disjoint_and_complete():
    toy = pd.concat([_toy().assign(video_id=f"V{i}") for i in range(20)], ignore_index=True)
    train, tune = split_by_video(toy, tune_fraction=0.2, seed=0)
    assert set(train.video_id).isdisjoint(set(tune.video_id))
    assert len(train) + len(tune) == len(toy)
    assert tune.video_id.nunique() == 4
