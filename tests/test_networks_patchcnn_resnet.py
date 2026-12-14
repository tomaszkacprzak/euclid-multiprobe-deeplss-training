from __future__ import annotations

import types

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
hp = pytest.importorskip("healpy")

from euclid_multiprobe_deeplss_training.networks.builder import build_encoder  # noqa: E402
from euclid_multiprobe_deeplss_training.networks.losses import MSEIdentityHead, MSEModel  # noqa: E402
from euclid_multiprobe_deeplss_training.networks.patchcnn_resnet import (  # noqa: E402
    PatchCnnResnet,
    build_patch_image_index,
)

NSIDE = 8
NSIDE_DOWN = 2
PATCH_SIZE = NSIDE // NSIDE_DOWN  # 4
NUM_PATCHES = 3
FIRST_PARENT = 3
SPINS = torch.tensor([2, 0])  # one complex and one scalar map: 3 channels
NUM_TARGETS = 3
BATCH_SIZE = 2


def make_indices(
    num_patches: int = NUM_PATCHES,
    first_parent: int = FIRST_PARENT,
) -> np.ndarray:
    """Complete nside_down patches, listed patch by patch in ascending order."""
    parents = np.arange(first_parent, first_parent + num_patches)
    return np.concatenate(
        [p * PATCH_SIZE * PATCH_SIZE + np.arange(PATCH_SIZE * PATCH_SIZE) for p in parents]
    ).astype(np.int64)


INDICES = make_indices()


def make_model(**kwargs) -> PatchCnnResnet:
    args = dict(
        batch_size=BATCH_SIZE,
        indices=INDICES,
        nside=NSIDE,
        nside_down=NSIDE_DOWN,
        num_targets=NUM_TARGETS,
        spins=SPINS,
        width=8,
        num_stages=2,
        blocks_per_stage=1,
    )
    args.update(kwargs)
    return PatchCnnResnet(**args)


def make_inputs(batch_size: int = BATCH_SIZE) -> list:
    return [
        torch.randn(batch_size, len(INDICES), dtype=torch.complex64),
        torch.randn(batch_size, len(INDICES)),
    ]


def test_build_patch_image_index_lays_out_the_face_grid() -> None:
    pixel_index, num_patches, patch_size = build_patch_image_index(INDICES, NSIDE, NSIDE_DOWN)
    assert num_patches == NUM_PATCHES
    assert patch_size == PATCH_SIZE
    assert pixel_index.shape == (NUM_PATCHES * PATCH_SIZE * PATCH_SIZE,)

    # The mapping is a permutation of the flat pixel positions.
    assert torch.equal(torch.sort(pixel_index).values, torch.arange(len(INDICES)))

    # Every pixel must land in the cell given by its local ``pix2xyf`` coordinates.
    x, y, _ = hp.pix2xyf(NSIDE, INDICES, nest=True)
    parent = INDICES // (PATCH_SIZE * PATCH_SIZE)
    patches = np.unique(parent)
    local_x = x - (x // PATCH_SIZE) * PATCH_SIZE
    local_y = y - (y // PATCH_SIZE) * PATCH_SIZE

    for position, p in enumerate(parent):
        patch = int(np.searchsorted(patches, p))
        cell = patch * PATCH_SIZE * PATCH_SIZE + local_y[position] * PATCH_SIZE + local_x[position]
        assert int(pixel_index[cell]) == position


def test_patchcnn_resnet_forward_shape_and_identity_head() -> None:
    model = make_model()
    assert model.predicts_targets
    assert model.num_patches == NUM_PATCHES
    assert model.patch_size == PATCH_SIZE
    assert model.embed_dim == NUM_TARGETS
    assert model.num_channels == 3
    assert model.trainable_input_shape == (BATCH_SIZE, len(INDICES), 3)

    loss_model = MSEModel(model, model.embed_dim, NUM_TARGETS, identity_head=True)
    assert isinstance(loss_model.loss, MSEIdentityHead)

    model.eval()
    with torch.no_grad():
        embeddings = model(make_inputs())
    assert embeddings.shape == (BATCH_SIZE, NUM_TARGETS)


def test_patchcnn_resnet_trains_with_the_identity_mse_head() -> None:
    torch.manual_seed(0)
    model = make_model()
    loss_model = MSEModel(model, model.embed_dim, NUM_TARGETS, identity_head=True)
    loss_model.train()

    targets = torch.rand(BATCH_SIZE, NUM_TARGETS)
    loss = loss_model(make_inputs(), None, targets)
    loss.backward()
    assert torch.isfinite(loss)
    for name, parameter in loss_model.named_parameters():
        if name.startswith("encoder."):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

    loss_model.eval()
    predictions, embeddings = loss_model.predict_with_embeddings(make_inputs(), None)
    assert predictions.shape == (BATCH_SIZE, NUM_TARGETS)
    assert torch.equal(predictions, embeddings)


def test_patchcnn_resnet_trainable_sequence_takes_stacked_channels() -> None:
    model = make_model().eval()
    inputs = make_inputs()
    stacked = torch.stack([inputs[0].real, inputs[0].imag, inputs[1]], dim=-1)
    assert stacked.shape[1:] == model.trainable_input_shape[1:]
    with torch.no_grad():
        torch.testing.assert_close(model.trainable_sequence(stacked), model(inputs))


def test_patcher_returns_the_designed_patch_tensor() -> None:
    model = make_model().eval()
    stacked = torch.randn(BATCH_SIZE, len(INDICES), model.num_channels)
    with torch.no_grad():
        images = model.patcher(stacked)
    assert images.shape == (BATCH_SIZE, NUM_PATCHES, PATCH_SIZE, PATCH_SIZE, model.num_channels)
    # The patcher only reorders pixels; cell (m, i, j) must hold the matching input pixel.
    flat = images.reshape(BATCH_SIZE, NUM_PATCHES * PATCH_SIZE * PATCH_SIZE, model.num_channels)
    torch.testing.assert_close(flat, stacked[:, model.patcher.pixel_index, :])


def test_patches_are_encoded_independently() -> None:
    torch.manual_seed(0)
    model = make_model().eval()
    patches = torch.randn(
        BATCH_SIZE, NUM_PATCHES, PATCH_SIZE, PATCH_SIZE, model.num_channels
    )
    with torch.no_grad():
        together = model.backbone(patches)
        alone = model.backbone(patches[:, :1])
    # The CNN folds patches into the batch axis, so a patch sees no other patch.
    torch.testing.assert_close(together[:, :1], alone)


@pytest.mark.parametrize(
    "indices",
    [INDICES[:-1], INDICES + 1],
    ids=["incomplete patch", "shifted ids"],
)
def test_patchcnn_resnet_rejects_indices_that_are_not_complete_patches(indices) -> None:
    with pytest.raises(ValueError):
        make_model(indices=indices)


def test_build_patch_image_index_is_order_independent() -> None:
    reference, _, _ = build_patch_image_index(INDICES, NSIDE, NSIDE_DOWN)
    shuffled = INDICES.copy()
    np.random.default_rng(0).shuffle(shuffled)
    permuted, _, _ = build_patch_image_index(shuffled, NSIDE, NSIDE_DOWN)

    # Both orderings fill the same cell -> pixel-id assignment. ``permuted``
    # simply points at the (different) position of each pixel in ``shuffled``.
    shuffled_position = {int(pixel): position for position, pixel in enumerate(shuffled)}
    position_in_shuffled = torch.tensor([shuffled_position[int(pixel)] for pixel in INDICES])
    assert torch.equal(permuted, position_in_shuffled[reference])


def test_build_encoder_supports_patchcnn_resnet() -> None:
    physics_model = types.SimpleNamespace(maps_spins=SPINS, num_targets=NUM_TARGETS)
    model = build_encoder(
        "patchcnn_resnet",
        num_input_maps=2,
        embed_dim=64,
        nside=NSIDE,
        nside_down=NSIDE_DOWN,
        num_pixels=len(INDICES),
        batch_size=BATCH_SIZE,
        indices=INDICES,
        encoder_args={"width": 8, "num_stages": 2, "blocks_per_stage": 1},
        physics_model=physics_model,
    )
    assert isinstance(model, PatchCnnResnet)
    assert model.trainable_input_shape == (BATCH_SIZE, len(INDICES), 3)

    model.eval()
    with torch.no_grad():
        assert model(make_inputs()).shape == (BATCH_SIZE, NUM_TARGETS)
