from __future__ import annotations

from itertools import islice
from unittest.mock import MagicMock

import numpy as np
import torch
from torch.utils.data import IterableDataset

from euclid_multiprobe_deeplss_training.loaders import dataloaders
from euclid_multiprobe_deeplss_training.loaders.dataloaders import DEFAULT_SEED, OntheflyPipeline


def _pipeline(batch, physics_model):
    # Exercise batch processing without creating a WebDataset or worker processes.
    pipeline = object.__new__(OntheflyPipeline)
    pipeline.loader = [batch]
    pipeline.device = "cpu"
    pipeline.physics_model = physics_model
    return pipeline


def test_unsmoothed_pipeline_preserves_physics_weights() -> None:
    maps = torch.arange(8.0).reshape(1, 8, 1, 1)
    indices = torch.tensor([[7]])
    targets = torch.tensor([[2.0]])
    weights = torch.arange(8.0).reshape(1, 8, 1)

    class PhysicsModel:
        def __call__(self, batch):
            return batch[0][..., 0] + 10, weights, batch[2]

    pipeline = _pipeline((maps, indices, targets), PhysicsModel())

    actual_inputs, actual_weights, actual_targets, actual_indices = next(iter(pipeline))

    torch.testing.assert_close(actual_inputs, maps[..., 0] + 10)
    assert actual_weights is weights
    torch.testing.assert_close(actual_targets, targets)
    torch.testing.assert_close(actual_indices, indices)


def test_pipeline_passes_mixed_real_and_complex_channel_lists_through() -> None:
    channels = [
        torch.complex(torch.arange(8.0), torch.arange(8.0) + 1)[None],
        torch.ones(1, 8),
    ]
    targets = torch.ones(1, 2)
    indices = torch.tensor([[7]])
    weights = [torch.ones_like(channel.real) for channel in channels]

    class PhysicsModel:
        def __call__(self, batch):
            return channels, weights, targets

    pipeline = _pipeline((torch.zeros(1, 8, 1, 1), indices, targets), PhysicsModel())
    actual, actual_weights, actual_targets, actual_indices = next(iter(pipeline))

    # Smoothing happens in the physics model, so its channel list is the output.
    assert actual is channels
    assert [channel.dtype for channel in actual] == [torch.complex64, torch.float32]
    assert actual_weights is weights
    torch.testing.assert_close(actual_targets, targets)
    torch.testing.assert_close(actual_indices, indices)


def test_pipeline_metadata_uses_targets_not_indices(monkeypatch) -> None:
    monkeypatch.setattr(dataloaders.webdataset, "WebDataset", MagicMock())
    monkeypatch.setattr(dataloaders.webdataset, "WebLoader", MagicMock())
    monkeypatch.setattr(OntheflyPipeline, "__iter__", lambda _self: iter([
        (
            [torch.zeros(2, 8), torch.zeros(2, 8, dtype=torch.complex64)],
            [torch.ones(2, 8), torch.ones(2, 8)],
            torch.zeros(2, 3), torch.zeros(2, 7),
        ),
    ]))
    pipeline = OntheflyPipeline("unused-*.tar", 2, object(), device="cpu")
    assert (pipeline.num_maps, pipeline.num_pixels, pipeline.num_targets) == (2, 8, 3)


def test_single_batch_pipeline_disables_worker_prefetch_and_shape_inference(monkeypatch) -> None:
    monkeypatch.setattr(dataloaders.webdataset, "WebDataset", MagicMock())
    loader = MagicMock()
    monkeypatch.setattr(dataloaders.webdataset, "WebLoader", loader)

    def unexpected_iteration(_self):
        raise AssertionError("Initialization should not consume a diagnostic batch")

    monkeypatch.setattr(OntheflyPipeline, "__iter__", unexpected_iteration)
    OntheflyPipeline("unused-*.tar", 1, object(), device="cpu", num_workers=0, infer_shapes=False)
    options = loader.call_args.kwargs
    assert options["batch_size"] == 1
    assert options["num_workers"] == 0
    assert options["pin_memory"] is False
    assert "prefetch_factor" not in options
    assert "persistent_workers" not in options


def _split_files(monkeypatch, pattern, seed):
    """Return the shard lists the training and validation loaders read."""
    datasets = MagicMock()
    monkeypatch.setattr(dataloaders.webdataset, "WebDataset", datasets)
    monkeypatch.setattr(dataloaders.webdataset, "WebLoader", MagicMock())
    split = {}
    for validation in (False, True):
        pipeline = OntheflyPipeline(
            pattern, 1, object(), device="cpu", validation=validation, seed=seed, infer_shapes=False,
        )
        files, = datasets.call_args.args
        split["validation" if validation else "training"] = list(files)
        assert pipeline.seed == datasets.call_args.kwargs["seed"]
    return split, pipeline.seed


def test_seeded_split_is_disjoint_reproducible_and_leaves_numpy_state(monkeypatch, tmp_path) -> None:
    for index in range(10):
        (tmp_path / f"shard-{index:03d}.tar").touch()
    pattern = str(tmp_path / "shard-*.tar")
    np.random.seed(5)
    numpy_state = np.random.get_state()[1].copy()

    split, seed = _split_files(monkeypatch, pattern, seed=3)

    assert seed == 3
    assert len(split["validation"]) == 2
    assert not set(split["training"]) & set(split["validation"])
    assert sorted(split["training"] + split["validation"]) == sorted(str(path) for path in tmp_path.iterdir())
    # Every rank and every restart builds the same split from the same seed.
    assert _split_files(monkeypatch, pattern, seed=3)[0] == split
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_state)


def test_unseeded_loaders_use_the_default_seed(monkeypatch, tmp_path) -> None:
    for index in range(10):
        (tmp_path / f"shard-{index:03d}.tar").touch()
    pattern = str(tmp_path / "shard-*.tar")

    split, seed = _split_files(monkeypatch, pattern, seed=None)

    assert seed == DEFAULT_SEED
    assert split == _split_files(monkeypatch, pattern, seed=DEFAULT_SEED)[0]


class _NumberedSamples(IterableDataset):
    """Samples 0, 1, 2, ... in the (maps, indices, targets) layout of the shards.

    Defined at module level so that DataLoader workers can unpickle it.
    """

    def __iter__(self):
        for index in range(100):
            yield torch.zeros(4, 1), torch.tensor([index]), torch.zeros(1)


class _Shards:
    """Stands in for ``webdataset.WebDataset`` and serves numbered samples."""

    def __init__(self, *_args, **_kwargs):
        pass

    def decode(self):
        return self

    def to_tuple(self, *_keys):
        return _NumberedSamples()


def _physics(batch):
    return batch[0][..., 0], torch.ones_like(batch[0][..., 0]), batch[2]


def _take(stream, count):
    return [int(indices) for _inputs, _weights, _targets, indices in islice(stream, count)]


def test_a_new_pass_restarts_a_running_pass_of_the_same_persistent_loader(monkeypatch) -> None:
    """Why the trainers read training-set diagnostics from a loader of their own.

    With workers, OntheflyPipeline keeps them between passes. A DataLoader with
    persistent workers has one iterator, and starting a new pass resets it, so a
    pass that is still running continues from the restarted stream. This is how
    evaluating on the training loader at every validation fed the training loop
    the start of the stream again. A second loader leaves the running pass alone.
    """
    monkeypatch.setattr(dataloaders.webdataset, "WebDataset", _Shards)

    def loader(**kwargs):
        return OntheflyPipeline("unused-*.tar", 1, _physics, device="cpu", num_workers=1, **kwargs)

    training = loader()
    stream = iter(training)
    assert _take(stream, 3) == [0, 1, 2]

    diagnostics = loader(infer_shapes=False)
    assert _take(iter(diagnostics), 2) == [0, 1]
    assert _take(stream, 3) == [3, 4, 5]

    assert _take(iter(training), 2) == [0, 1]
    assert _take(stream, 2) == [2, 3]
