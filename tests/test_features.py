import numpy as np

from dss.data.features import anchored_frames, usable_steps


def test_anchored_frames_never_after_requested_time():
    start = np.array([300])                 # 10.0 s at 30 fps
    f = anchored_frames(start)[0]
    assert len(f) == 14
    assert f[-1] == 292                     # floor(30 * 9.75) = 292
    assert f[0] == 195                      # floor(30 * 6.5) = 195
    times = (300 / 30) - 0.25 * np.arange(14, 0, -1)
    assert np.all(f / 30 <= times + 1e-9)   # no frame is later than its time stamp
    assert np.all(np.diff(f) > 0)


def test_anchored_frames_clamped_at_video_start():
    f = anchored_frames(np.array([10]))[0]
    assert f.min() == 1


def test_usable_steps_for_tau_one_second():
    m = usable_steps(1.0)
    assert m.sum() == 11                    # 3.5 s ... 1.0 s before the action
    assert m[:11].all() and not m[11:].any()
    assert usable_steps(0.25).all()
