from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def test_corrs_transformer_uses_batch_norm_and_all_parameters_receive_gradients(
    monkeypatch,
) -> None:
    import euclid_multiprobe_deeplss_training.networks.transformer_corrs as module

    calls = {}

    class FakeCorrelator(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            calls["correlator_args"] = kwargs
            self.num_output_bins = 3

        def forward(self, maps, weights):
            calls["maps"] = maps.detach().clone()
            calls["weights"] = weights.detach().clone()
            batch_size, num_channels, _ = maps.shape
            correlations = maps.new_empty(batch_size, num_channels, num_channels, self.num_output_bins)
            for row in range(num_channels):
                for column in range(num_channels):
                    correlations[:, row, column] = maps[:, row, :3] + column
            return correlations

    monkeypatch.setattr(module, "NestcorrFastFootprint", FakeCorrelator)
    monkeypatch.setattr(
        module, "get_footprint_indices", lambda indices, level, down: [0]
    )
    network = module.ShiftedWindowTransformerCorrNetwork(
        batch_size=2,
        indices=[0, 1, 2],
        nside=2,
        nside_down=2,
        num_channels=2,
        spins=[0, 0],
        embed_dim=3,
        inner_embed_dim=4,
        depth=1,
        num_heads=1,
        window_size=2,
        dropout=0.0,
    )

    maps = [torch.randn(2, 3), torch.randn(2, 3)]
    weights = [torch.tensor([[0.0, 1.0, 5.0], [2.0, 0.0, 3.0]]), torch.ones(2, 3, dtype=torch.int64)]
    output = network(maps, weights)
    output.sum().backward()

    torch.testing.assert_close(calls["maps"], torch.stack(maps, dim=1))
    torch.testing.assert_close(calls["weights"], torch.stack(weights, dim=1).float())
    assert output.shape == (2, 3)
    assert network.correlation_batch_norm.bn.num_features == 9
    assert calls["correlator_args"]["pairs_filename"] == "pairs_L01_nd1.h5"
    assert calls["correlator_args"]["symmetrize"] is True
    assert calls["correlator_args"]["execution"] == "fused"
    missing_gradients = [
        name
        for name, parameter in network.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    assert missing_gradients == []


def test_corrs_transformer_builder_forwards_device_and_pair_cache(monkeypatch) -> None:
    from types import SimpleNamespace

    import euclid_multiprobe_deeplss_training.networks.transformer_corrs as module
    from euclid_multiprobe_deeplss_training.networks.builder import build_encoder

    calls = {}

    class FakeNetwork(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            calls.update(kwargs)

    monkeypatch.setattr(module, "ShiftedWindowTransformerCorrNetwork", FakeNetwork)
    physics = SimpleNamespace(
        channel_spins=[0],
    )
    model = build_encoder(
        "corrs_transformer", num_channels=1, embed_dim=3, nside=2, nside_down=1,
        num_pixels=4, indices=[0, 1, 2, 3], physics_model=physics,
        device="cpu", encoder_args={"pairs_filename": "angular_pairs.h5"},
    )

    assert isinstance(model, FakeNetwork)
    assert calls["device"] == "cpu"
    assert calls["pairs_filename"] == "angular_pairs.h5"
    assert calls["spins"] == [0]
    assert "weight_function" not in calls
    assert "preprocess_function" not in calls
    assert "normalizations" not in calls
    assert "scalers" not in calls


@pytest.mark.parametrize("weighted", [True, False])
def test_corrs_transformer_uses_supplied_weights_before_optional_preprocessing(monkeypatch, weighted):
    import euclid_multiprobe_deeplss_training.networks.transformer_corrs as module

    calls = {}

    class FakeCorrelator(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.num_output_bins = 2

        def forward(self, maps, weights):
            calls["maps"] = maps.clone()
            calls["weights"] = weights.clone()
            return maps.real.new_zeros(maps.shape[0], 2, 2, self.num_output_bins)

    monkeypatch.setattr(module, "NestcorrFastFootprint", FakeCorrelator)
    network = module.ShiftedWindowTransformerCorrNetwork(
        batch_size=2, indices=[0, 1, 2, 3], nside=2, nside_down=1,
        num_channels=2, spins=[2, 0], embed_dim=2, weighted_correlations=weighted,
        preprocess_function=lambda maps: [channel + 10 for channel in maps],
        inner_embed_dim=4, depth=1, num_heads=1, window_size=2,
    )
    maps = [torch.ones(2, 4, dtype=torch.complex64) * (1 + 2j), torch.arange(8.0).reshape(2, 4)]
    weights = [torch.arange(8.0).reshape(2, 4), torch.tensor([[0, 1, 1, 0], [1, 0, 0, 1]])]
    original_weights = [channel.clone() for channel in weights]
    network(maps, weights)

    torch.testing.assert_close(calls["maps"], torch.stack([channel + 10 for channel in maps], dim=1))
    expected_weights = torch.stack(weights, dim=1).float() if weighted else torch.ones(2, 2, 4)
    torch.testing.assert_close(calls["weights"], expected_weights)
    for actual, expected in zip(weights, original_weights, strict=True):
        torch.testing.assert_close(actual, expected)
