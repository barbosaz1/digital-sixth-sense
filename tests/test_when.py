import numpy as np
import torch

from dss.models.when import HORIZON, N_BINS, WhenWhatModel, bin_quantiles, delta_to_bin


def test_delta_to_bin():
    b = delta_to_bin(np.array([0.1, 0.25, 7.99, 8.0]), np.array([False, False, False, True]))
    assert b.tolist() == [0, 1, 31, 32]
    assert N_BINS == 33


def test_bin_quantiles_uniform_mass_in_one_bin():
    p = torch.zeros(1, N_BINS)
    p[0, 4] = 1.0                                    # all mass in [1.0, 1.25)
    q = bin_quantiles(p, [0.0001, 0.5, 0.9999])[0]
    assert torch.allclose(q, torch.tensor([1.0, 1.125, 1.25]), atol=1e-3)


def test_bin_quantiles_censored_bin_maps_to_horizon():
    p = torch.zeros(1, N_BINS)
    p[0, 0], p[0, -1] = 0.5, 0.5
    q = bin_quantiles(p, [0.25, 0.95])[0]
    assert q[0] < 0.25 and q[1] == HORIZON


def test_model_shapes():
    m = WhenWhatModel({"obj": 8}, n_actions=11, d_model=16, n_layers=1).eval()
    out = m({"obj": torch.randn(4, 14, 8)})
    assert out["time"].shape == (4, N_BINS) and out["action"].shape == (4, 11)
