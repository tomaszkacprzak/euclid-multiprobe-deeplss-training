from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("healpy")
pytest.importorskip("incremental_pca_torch")

from euclid_multiprobe_deeplss_training.networks.corrs_pca import (  # noqa: E402
    CorrsPCA,
    RunningIncrementalPCA,
)


def test_running_incremental_pca_has_no_trainable_parameters() -> None:
    pca = RunningIncrementalPCA(num_features=10, embed_dim=3, batch_size=4)
    assert list(pca.parameters()) == []
    assert all(not parameter.requires_grad for parameter in pca.parameters())


def test_running_incremental_pca_warmup_then_online_fit() -> None:
    pca = RunningIncrementalPCA(num_features=10, embed_dim=3, batch_size=4)
    pca.train()

    # Fewer samples than embed_dim: warm-up returns zero embeddings.
    first = pca(torch.randn(2, 10))
    assert first.shape == (2, 3)
    assert not pca.is_fitted
    assert torch.count_nonzero(first) == 0

    # Once enough samples are buffered the decomposition is fitted.
    second = pca(torch.randn(2, 10))
    assert second.shape == (2, 3)
    assert pca.is_fitted
    assert int(pca.pca_n_samples_seen) == 4

    for _ in range(3):
        embeddings = pca(torch.randn(4, 10))
        assert embeddings.shape == (4, 3)
    assert int(pca.pca_n_samples_seen) == 16


def test_running_incremental_pca_blocks_gradients() -> None:
    pca = RunningIncrementalPCA(num_features=10, embed_dim=3, batch_size=4)
    pca.train()
    head = torch.nn.Linear(3, 1)

    x = torch.randn(4, 10, requires_grad=True)
    loss = head(pca(x)).pow(2).mean()
    loss.backward()

    assert x.grad is None
    assert pca.pca_components.grad is None
    assert head.weight.grad is not None


def test_running_incremental_pca_eval_is_deterministic() -> None:
    pca = RunningIncrementalPCA(num_features=10, embed_dim=3, batch_size=4)
    pca.train()
    for _ in range(4):
        pca(torch.randn(4, 10))

    pca.eval()
    x = torch.randn(4, 10)
    with torch.no_grad():
        first = pca(x)
        second = pca(x)
    assert torch.allclose(first, second)


def test_running_incremental_pca_state_dict_round_trip() -> None:
    pca = RunningIncrementalPCA(num_features=10, embed_dim=3, batch_size=4)
    pca.train()
    for _ in range(4):
        pca(torch.randn(4, 10))
    pca.eval()

    x = torch.randn(4, 10)
    with torch.no_grad():
        reference = pca(x)

    restored = RunningIncrementalPCA(num_features=10, embed_dim=3, batch_size=4)
    restored.load_state_dict(pca.state_dict())
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(restored(x), reference)


def test_corr_pca_is_parameter_free() -> None:
    pytest.importorskip("nestcorr")
    model = _build_small_corr_pca()
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert list(model.parameters()) == []
    assert hasattr(model, "trainable_sequence")


def test_corr_pca_end_to_end_training_and_eval() -> None:
    pytest.importorskip("nestcorr")
    from euclid_multiprobe_deeplss_training.networks.losses import MSEModel

    torch.manual_seed(0)
    model = _build_small_corr_pca()
    model.train()
    num_targets = 2
    wrapped = MSEModel(model, model.embed_dim, num_targets)
    wrapped.train()

    batch_size = model.batch_size
    num_pixels = model.num_pixels
    targets = torch.randn(batch_size, num_targets)

    # A separate probe verifies the embedding contract without touching the
    # running PCA of the model that MSEModel trains below.
    probe = _build_small_corr_pca()
    probe.train()
    probe_maps = [torch.randn(batch_size, num_pixels) for _ in range(probe.num_channels)]
    probe_weights = [torch.rand(batch_size, num_pixels) + 0.5 for _ in range(probe.num_channels)]
    probe_embeddings = probe(probe_maps, probe_weights)
    assert probe_embeddings.shape == (batch_size, probe.embed_dim)
    assert not probe_embeddings.requires_grad

    for _ in range(6):
        maps = [torch.randn(batch_size, num_pixels) for _ in range(model.num_channels)]
        weights = [torch.rand(batch_size, num_pixels) + 0.5 for _ in range(model.num_channels)]
        loss = wrapped(maps, weights, targets)
        loss.backward()
        assert wrapped.loss.linear.weight.grad is not None

    assert model.pca.is_fitted
    assert int(model.pca.pca_n_samples_seen) == 6 * batch_size

    model.eval()
    maps = [torch.randn(batch_size, num_pixels) for _ in range(model.num_channels)]
    weights = [torch.rand(batch_size, num_pixels) + 0.5 for _ in range(model.num_channels)]
    with torch.no_grad():
        first = model(maps, weights)
        second = model(maps, weights)
    assert torch.allclose(first, second)

    restored = _build_small_corr_pca()
    restored.load_state_dict(model.state_dict())
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(restored(maps, weights), first)


def _build_small_corr_pca(batch_size: int = 4, embed_dim: int = 3) -> CorrsPCA:
    from nestcorr.generate_pairs import generate_pairs

    indices = np.arange(12)
    pairs_filename = generate_pairs(1, _tmp_pairs_path(), nd=1)
    return CorrsPCA(
        batch_size=batch_size,
        indices=indices,
        nside=2,
        nside_down=1,
        num_channels=2,
        spins=[0, 2],
        embed_dim=embed_dim,
        pairs_filename=str(pairs_filename),
        device="cpu",
        execution="pytorch",
    )


def _tmp_pairs_path():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp()) / "pairs.h5"
