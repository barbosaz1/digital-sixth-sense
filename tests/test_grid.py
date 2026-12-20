import numpy as np
import pandas as pd
import pytest

from dss.data.grid import HISTORY, build_when_samples, grid_layout


def test_grid_layout_frames_and_offsets():
    layout, offset = grid_layout(pd.Series({"A": 1.0, "B": 0.6}))
    assert layout[layout.video == "A"].frame.tolist() == [7, 15, 22, 30]   # floor(7.5 k)
    assert offset == {"A": 0, "B": 4}
    assert len(layout) == 6


def test_when_targets_are_first_start_strictly_after_t():
    seg = pd.DataFrame({"video_id": "V", "start": [3.6, 5.0, 20.0], "action": [7, 8, 9]})
    s = build_when_samples(seg, n_steps={"V": 40}, offset={"V": 100}, stride=4, horizon=8.0)
    first = s.iloc[0]                                  # k = 14 -> t = 3.5
    assert first.k == HISTORY and first.t == 3.5
    assert first.delta == pytest.approx(0.1) and first.next_action == 7
    assert first.row == 100 + 14 - 1                   # grid row of the observation frame
    later = s[s.t == 5.5].iloc[0]                       # next start 20.0 -> 14.5 s > horizon
    assert later.censored and later.delta == 8.0 and later.next_action == -1
    at_start = s[s.t == 5.0]
    assert at_start.empty or at_start.iloc[0].next_action == 9   # a start exactly at t is not "future"
