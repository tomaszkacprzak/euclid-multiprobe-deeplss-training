from __future__ import annotations

import sys
import types

import pytest


def test_build_encoder_supports_corrs_transformer(monkeypatch) -> None:
    pytest.importorskip("torch")

    from euclid_multiprobe_deeplss_training.networks.builder import build_encoder

    captured = {}
    fake_module = types.ModuleType(
        "euclid_multiprobe_deeplss_training.networks.corrs_transformer"
    )

    class FakeCorrTransformer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_module.ShiftedWindowTransformerCorrNetwork = FakeCorrTransformer
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)
    physics_model = types.SimpleNamespace(maps_spins=[0, 2])

    model = build_encoder(
        "corrs_transformer",
        num_input_maps=2,
        embed_dim=7,
        nside=8,
        nside_down=2,
        num_pixels=12,
        indices=[1, 2],
        encoder_args={"inner_channels": 16, "residual_layers": 4},
        physics_model=physics_model,
        device="cpu",
    )

    assert isinstance(model, FakeCorrTransformer)
    assert captured == {
        "batch_size": None,
        "indices": [1, 2],
        "nside": 8,
        "nside_down": 2,
        "num_channels": 2,
        "spins": [0, 2],
        "embed_dim": 7,
        "device": "cpu",
        "inner_channels": 16,
        "residual_layers": 4,
    }


def test_build_encoder_supports_corrs_pca(monkeypatch) -> None:
    pytest.importorskip("torch")

    from euclid_multiprobe_deeplss_training.networks.builder import build_encoder

    captured = {}
    fake_module = types.ModuleType(
        "euclid_multiprobe_deeplss_training.networks.corrs_pca"
    )

    class FakeCorrPCA:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_module.CorrsPCA = FakeCorrPCA
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)
    physics_model = types.SimpleNamespace(maps_spins=[0, 2])

    model = build_encoder(
        "corrs_pca",
        num_input_maps=2,
        embed_dim=7,
        nside=8,
        nside_down=2,
        num_pixels=12,
        indices=[1, 2],
        encoder_args={"pca_whiten": True, "execution": "pytorch"},
        physics_model=physics_model,
        device="cpu",
    )

    assert isinstance(model, FakeCorrPCA)
    assert captured == {
        "batch_size": None,
        "indices": [1, 2],
        "nside": 8,
        "nside_down": 2,
        "num_channels": 2,
        "spins": [0, 2],
        "embed_dim": 7,
        "device": "cpu",
        "pca_whiten": True,
        "execution": "pytorch",
    }


def test_build_encoder_supports_nested_transformer_hierarchical(monkeypatch) -> None:
    pytest.importorskip("torch")

    from euclid_multiprobe_deeplss_training.networks.builder import build_encoder

    captured = {}
    fake_module = types.ModuleType(
        "euclid_multiprobe_deeplss_training.networks.healpix_transformer_hierarchical"
    )

    class FakeTransformer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_module.HealpixNestedHierarchicalLocalWindowTransformer = FakeTransformer
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)
    physics_model = types.SimpleNamespace(maps_spins=[0, 2])

    model = build_encoder(
        "nested_transformer_hierarchical",
        num_input_maps=3,
        embed_dim=64,
        nside=512,
        nside_down=64,
        num_pixels=1024,
        batch_size=4,
        indices=[1, 2],
        encoder_args={"base_embed_dim": 512, "growth": "256", "num_heads": 8},
        physics_model=physics_model,
        device="cpu",
    )

    assert isinstance(model, FakeTransformer)
    assert captured == {
        "batch_size": 4,
        "nside": 512,
        "nside_down": 64,
        "num_pixels": 1024,
        "num_input_maps": 3,
        "embed_dim": 64,
        "spins": [0, 2],
        "base_embed_dim": 512,
        "growth": "256",
        "num_heads": 8,
        "window_levels": 3,
        "local_blocks_per_level": 1,
        "global_blocks": 1,
        "mlp_ratio": 4,
    }


def test_build_encoder_rejects_unknown_encoder() -> None:
    pytest.importorskip("torch")

    from euclid_multiprobe_deeplss_training.networks.builder import build_encoder

    with pytest.raises(ValueError, match="not supported"):
        build_encoder(
            "unsupported_encoder",
            num_input_maps=1,
            embed_dim=1,
            nside=8,
            nside_down=2,
            num_pixels=12,
        )
