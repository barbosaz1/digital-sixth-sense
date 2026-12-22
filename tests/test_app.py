"""Cycle 12: the CCTV app's pure parts (no CLIP download needed)."""

import shutil
import subprocess

import numpy as np
import pytest
import torch

from dss.app import engine as eng_mod
from dss.app.engine import Stream, crop_224
from dss.app.live import input_args
from dss.app.store import Store
from dss.app.video import redact, sample_file
from dss.surveillance import alarm
from dss.surveillance.model import CausalAnomalyNet


def test_redact_hides_passwords():
    assert redact("rtsp://admin:s3cr3t@10.0.0.2:554/x") == "rtsp://admin:***@10.0.0.2:554/x"
    assert redact("error opening rtsp://u:p%40ss@cam/stream: timeout") == "error opening rtsp://u:***@cam/stream: timeout"
    assert redact("http://192.168.1.20:8080/video") == "http://192.168.1.20:8080/video"


def test_input_args_only_known_sources(tmp_path):
    assert input_args("rtsp://a:b@h/s", False)[:2] == ["-rtsp_transport", "tcp"]
    assert input_args("http://h/video", False)[-2:] == ["-i", "http://h/video"]
    assert input_args("/dev/video0", False) == ["-f", "v4l2", "-i", "/dev/video0"]
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    assert input_args(str(f), True)[-1] == str(f)
    for bad in ["concat:/etc/passwd", "file:/etc/passwd", "subfile,,start,0,end,1,,:/etc/passwd", "/etc/passwd", "; rm -rf ~"]:
        with pytest.raises(ValueError):
            input_args(bad, False)
    with pytest.raises(ValueError):                      # files are refused in LAN mode
        input_args(str(f), False)


def test_crop_is_vadclip_centre_crop():
    x = np.zeros((256, 340, 3), np.uint8)
    x[16:240, 58:282] = 255
    c = crop_224(x)
    assert c.shape == (224, 224, 3) and c.min() == 255


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("fps,seconds,expected", [(30, 3, [0, 16, 32, 48, 64, 80]), (25, 2, [0, 13, 26, 40])])
def test_sample_file_picks_frame_floor_k_step(tmp_path, fps, seconds, expected):
    # each frame's brightness encodes its index, so we can read back which frames were picked
    n = fps * seconds
    path = tmp_path / "t.mkv"
    frames = np.stack([np.full((64, 64, 3), 2 * i, np.uint8) for i in range(n)])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", str(fps),
                    "-i", "-", "-c:v", "ffv1", "-pix_fmt", "rgb24", str(path)], input=frames.tobytes(), check=True)
    got = [int(round(f.mean() / 2)) for f in sample_file(path, fps)]
    assert got == expected


class FakeEngine:
    """The real Engine's scoring path without CLIP: features are given directly."""

    def __init__(self, text=None):
        torch.manual_seed(0)
        self.text = text
        zs = {} if text is None else {"zs_text": torch.from_numpy(text), "zs_normal": torch.tensor([True, False, False])}
        d = 8 if text is None else text.shape[1] + len(text)
        self.models = [CausalAnomalyNet(in_dim=d, d=16, **zs).eval() for _ in range(2)]
        self.smooth = 3
        self.classes = [str(i) for i in range(13)]
        self.raw_scores = eng_mod.Engine.raw_scores.__get__(self)
        self.scores = eng_mod.Engine.scores.__get__(self)
        self.device = torch.device("cpu")
        import threading
        self.lock = threading.Lock()

    def encode(self, frames):
        return np.asarray(frames, np.float32)


@pytest.mark.parametrize("with_text", [False, True])
def test_streaming_equals_whole_video(with_text):
    """Pushing frames one by one gives exactly the scores of the whole-file analysis (causal model)."""
    rng = np.random.default_rng(0)
    text = rng.normal(size=(3, 512)).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    e = FakeEngine(text if with_text else None)
    feats = rng.normal(size=(200, 512 if with_text else 8)).astype(np.float32)   # longer than the 128 buffer
    whole, _ = e.scores(feats)
    s = Stream(e)
    live = [s.push(f, float(i))[0] for i, f in enumerate(feats)]
    np.testing.assert_allclose(live, whole, atol=1e-5)


def test_store_validates_schedule(tmp_path, monkeypatch):
    st = Store(tmp_path)
    ok = [{"name": "day", "start": 8, "end": 20, "alpha": 0.02}, {"name": "night", "start": 20, "end": 8, "alpha": 0.2}]
    assert st.update_settings({"schedule": ok})["schedule"][1]["name"] == "night"
    with pytest.raises(ValueError):                      # hours 8-9 not covered
        st.update_settings({"schedule": [{"name": "a", "start": 9, "end": 20, "alpha": 0.02}, {"name": "b", "start": 20, "end": 8, "alpha": 0.2}]})
    with pytest.raises(ValueError):
        st.update_settings({"override": "nope"})
    assert st.update_settings({"override": "night"})["override"] == "night"
    assert st.period_now().name == "night"
    cam = st.add_camera("x", "rtsp://u:p@h/s")
    assert (tmp_path / "cameras.json").stat().st_mode & 0o777 == 0o600
    st.remove_camera(cam["id"])
    assert st.cameras == []


def test_threshold_matches_alarm_module():
    cal = np.random.default_rng(1).random(500)
    assert alarm.threshold(cal, 0.05) == pytest.approx(np.sort(cal)[int(np.ceil(501 * 0.95)) - 1])
