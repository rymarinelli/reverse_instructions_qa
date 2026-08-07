import pytest
import torch

from vgrag_benchmark.mech_interp import mean_layer_norms


def test_mean_layer_norms_averages_over_tokens_and_batch():
    # layer 0: all unit vectors along one axis -> norm 1 everywhere
    layer0 = torch.zeros(1, 3, 4)
    layer0[..., 0] = 1.0
    # layer 1: a 3-4-5 triangle in the first two dims -> norm 5 everywhere
    layer1 = torch.zeros(1, 3, 4)
    layer1[..., 0] = 3.0
    layer1[..., 1] = 4.0

    norms = mean_layer_norms((layer0, layer1))

    assert len(norms) == 2
    assert norms[0] == pytest.approx(1.0)
    assert norms[1] == pytest.approx(5.0)


def test_mean_layer_norms_returns_plain_floats_not_tensors():
    layer0 = torch.ones(2, 5, 8)

    norms = mean_layer_norms((layer0,))

    assert isinstance(norms[0], float)
