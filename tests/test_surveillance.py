import json

import numpy as np
import pytest
import torch

from dss.surveillance import alarm, ucf
from dss.surveillance.model import CausalAnomalyNet, mil_losses


def test_model_is_causal():
    """Changing the future must not change any past score: the net can run live on a camera."""
    torch.manual_seed(0)
    m = CausalAnomalyNet(d=32, dilations=(1, 2, 4)).eval()
    x = torch.randn(1, 50, 512)
    a1, c1 = m(x)
    x2 = x.clone()
    x2[:, 30:] = torch.randn(1, 20, 512)
    a2, c2 = m(x2)
    assert torch.allclose(a1[:, :30], a2[:, :30], atol=1e-6)
    assert torch.allclose(c1[:, :30], c2[:, :30], atol=1e-6)
    assert not torch.allclose(a1[:, 30:], a2[:, 30:])


def test_receptive_field():
    m = CausalAnomalyNet(d=16, kernel=3, dilations=(1, 2, 4, 8, 16))
    assert m.receptive_field == 63


def test_mil_ignores_padding():
    """Padded snippets (beyond a video's length) must not change the loss."""
    torch.manual_seed(0)
    a = torch.randn(2, 40)
    c = torch.randn(2, 40, 13)
    L = torch.tensor([40, 20])
    y = torch.tensor([1.0, 0.0])
    cls = torch.tensor([3, -1])
    base = mil_losses(a, c, L, y, cls)["total"]
    a2 = a.clone()
    a2[1, 20:] = 50.0                       # huge scores in the padding of the normal video
    assert torch.isclose(mil_losses(a2, c, L, y, cls)["total"], base)


def test_frame_labels_match_official_convention():
    gt = ucf.frame_labels(10, [(20, 40)])
    assert len(gt) == 160 and gt[20:40].all() and gt.sum() == 20
    assert ucf.snippet_labels(10, [(20, 40)]).tolist() == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    assert ucf.frame_labels(2, [(20, 400)]).sum() == 12        # segments past the end are cut


def test_causal_smooth_uses_only_the_past():
    p = np.array([0, 0, 1, 0, 0], float)
    s = alarm.causal_smooth(p, 2)
    assert s.tolist() == [0, 0, 0.5, 0.5, 0]
    p2 = p.copy()
    p2[4] = 9
    assert np.allclose(alarm.causal_smooth(p2, 2)[:4], s[:4])


def test_window_maxima():
    m = alarm.window_maxima([np.arange(10.0), np.array([5.0, 1.0])], 4)
    assert m.tolist() == [3, 7, 9, 5]             # 0-3, 4-7, 8-9 (half a window), [5, 1]


def test_conformal_alarm_rate():
    """On exchangeable normal windows, the fraction of windows above the threshold is <= alpha."""
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(200):
        cal, new = rng.random(500), rng.random(2000)
        rates.append((new > alarm.threshold(cal, 0.1)).mean())
    assert np.mean(rates) <= 0.1 + 0.005


def test_schedule(tmp_path):
    cfg = {"periods": [{"name": "open", "start": 9, "end": 20, "alpha": 0.02},
                       {"name": "closed", "start": 20, "end": 9, "alpha": 0.2}]}
    p = tmp_path / "s.json"
    p.write_text(json.dumps(cfg))
    s = alarm.Schedule.from_json(p)
    assert s.period(10).name == "open" and s.period(23).name == "closed" and s.period(3).name == "closed"
    q = s.thresholds(np.linspace(0, 1, 101))
    assert q["closed"] < q["open"]                 # a bigger budget means a lower (more sensitive) threshold
    with pytest.raises(ValueError):
        alarm.Schedule([alarm.Period("a", 9, 20, 0.1)])       # hours left uncovered


def test_list_paths_are_made_local(tmp_path):
    csv = tmp_path / "l.csv"
    csv.write_text("path,label\n/x/y/Abuse/Abuse001_x264__0.npy,Abuse\n/x/y/Abuse/Abuse001_x264__1.npy,Abuse\n"
                   "/x/y/Normal/Normal_Videos001_x264__0.npy,Normal\n")
    v = ucf.read_list(csv, root=tmp_path)
    assert [x.name for x in v] == ["Abuse001_x264", "Normal_Videos001_x264"]
    assert v[0].files == [tmp_path / "Abuse" / "Abuse001_x264__0.npy", tmp_path / "Abuse" / "Abuse001_x264__1.npy"]
    assert v[0].anomalous and not v[1].anomalous


def test_auc_and_ap_known_values():
    from dss.eval.metrics import average_precision, roc_auc

    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    assert roc_auc(y, s) == pytest.approx(0.75)            # sklearn docs example
    assert average_precision(y, s) == pytest.approx(0.8333333)
    assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)   # a tie counts 1/2


def test_zero_shot_anchor_starts_at_clip_and_scene_memory_streams():
    """Untrained, the anchored model IS the zero-shot score; the scene memory is the same live and in batch."""
    import torch

    from dss.surveillance import inputs
    from dss.surveillance.model import CausalAnomalyNet
    rng = np.random.default_rng(0)
    text = rng.normal(size=(4, 512)).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    x = rng.normal(size=(20, 512)).astype(np.float32)
    f = torch.from_numpy(inputs.build(x, None, text))[None]
    net = CausalAnomalyNet(in_dim=516, zs_text=torch.from_numpy(text), zs_normal=torch.tensor([True, False, True, False])).eval()
    with torch.no_grad():
        assert torch.allclose(net(f)[0], net.zs_logit(f))
    ema = inputs.EMA(5.0)
    np.testing.assert_allclose(np.stack([ema.step(v) for v in x]), inputs.ema_delta(x, 5.0), atol=1e-5)
