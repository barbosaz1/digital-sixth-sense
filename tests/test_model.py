import torch

from dss.models.anticipation import AnticipationTransformer


def _model():
    torch.manual_seed(0)
    return AnticipationTransformer({"rgb": 16, "obj": 8}, n_actions=10, n_verbs=4, n_nouns=5, n_steps=6, d_model=32,
                                   n_layers=2, n_heads=4, dropout=0.0, input_dropout=0.0, modality_dropout=0.0)


def test_output_shapes():
    m = _model().eval()
    out = m({"rgb": torch.randn(3, 6, 16), "obj": torch.randn(3, 6, 8)})
    assert out["action"].shape == (3, 6, 10)
    assert out["verb"].shape == (3, 6, 4) and out["noun"].shape == (3, 6, 5)


def test_causality_future_steps_do_not_change_past_outputs():
    m = _model().eval()
    x = {"rgb": torch.randn(2, 6, 16), "obj": torch.randn(2, 6, 8)}
    y = {k: v.clone() for k, v in x.items()}
    y["rgb"][:, 4:] += 10.0                          # change only steps 4 and 5
    with torch.no_grad():
        a, b = m(x)["action"], m(y)["action"]
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-5)   # steps 0..3 must be identical
    assert not torch.allclose(a[:, 4:], b[:, 4:])


def test_modality_dropout_keeps_at_least_one_modality():
    m = AnticipationTransformer({"rgb": 4, "obj": 4}, 5, 2, 2, n_steps=3, d_model=8, n_heads=2, modality_dropout=0.99)
    m.train()
    out = m({"rgb": torch.randn(64, 3, 4), "obj": torch.randn(64, 3, 4)})
    assert torch.isfinite(out["action"]).all()
