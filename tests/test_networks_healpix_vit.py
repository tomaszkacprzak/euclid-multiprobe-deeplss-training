from __future__ import annotations

import types

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
hp = pytest.importorskip("healpy")

from euclid_multiprobe_deeplss_training.networks.builder import build_encoder, build_loss  # noqa: E402
from euclid_multiprobe_deeplss_training.networks.healpix_transformer_plain import (  # noqa: E402
    HealpixPlainVisionTransformer,
    nested_windows_to_patches,
)
from euclid_multiprobe_deeplss_training.networks.losses import MSEHead, MSEIdentityHead  # noqa: E402

NSIDE = 32
NUM_TOKENS = 24
INDICES = np.arange(NUM_TOKENS * 64)  # the first 24 pixels at nside 4, i.e. one and a half base faces
SPINS = torch.tensor([2, 0])  # one complex and one scalar map: 3 channels
NUM_TARGETS = 3


def make_model(**kwargs) -> HealpixPlainVisionTransformer:
    args = dict(
        batch_size=2,
        spins=SPINS,
        num_pixels=len(INDICES),
        nside=NSIDE,
        indices=INDICES,
        num_targets=NUM_TARGETS,
        dim=16,
        depth=2,
        num_heads=2,
        stem_channels=4,
    )
    args.update(kwargs)
    return HealpixPlainVisionTransformer(**args)


def make_inputs(batch_size: int = 2) -> list:
    return [
        torch.randn(batch_size, len(INDICES), dtype=torch.complex64),
        torch.randn(batch_size, len(INDICES)),
    ]


def test_nested_windows_to_patches_follows_the_face_grid() -> None:
    # two samples with two 64-pixel windows each, at nside 512
    windows = np.array([[0, 1], [4000, 49151]])
    ids = windows[..., None] * 64 + np.arange(64)
    x, y, _ = hp.pix2xyf(512, ids.reshape(2, -1), nest=True)
    coords = torch.from_numpy(np.stack([x, y], axis=-1)).float()  # (2, 128, 2)

    patches = nested_windows_to_patches(coords)  # (4, 2, 8, 8), samples first
    assert patches.shape == (4, 2, 8, 8)
    for patch, window in zip(patches, windows.ravel()):
        x_window, y_window, _ = hp.pix2xyf(512, window * 64 + np.arange(64), nest=True)
        expected_x = x_window.min() + np.broadcast_to(np.arange(8)[None, :], (8, 8))
        expected_y = y_window.min() + np.broadcast_to(np.arange(8)[:, None], (8, 8))
        np.testing.assert_array_equal(patch[0].numpy(), expected_x)
        np.testing.assert_array_equal(patch[1].numpy(), expected_y)


def test_healpix_vit_trains_with_the_identity_mse_head() -> None:
    model = make_model()
    assert model.num_tokens == NUM_TOKENS
    loss_model = build_loss("mse", encoder=model, embed_dim=64, num_targets=NUM_TARGETS, batch_size=2)
    assert isinstance(loss_model.loss, MSEIdentityHead)

    inputs = make_inputs()
    targets = torch.rand(2, NUM_TARGETS)
    loss = loss_model(inputs, None, targets)
    loss.backward()
    assert torch.isfinite(loss)
    for name, parameter in loss_model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

    loss_model.eval()
    predictions, embeddings = loss_model.predict_with_embeddings(inputs, None)
    assert predictions.shape == (2, NUM_TARGETS)
    assert torch.equal(predictions, embeddings)
    torch.testing.assert_close(loss_model(inputs, None, targets), torch.nn.functional.mse_loss(predictions, targets))


def test_healpix_vit_trainable_sequence_takes_stacked_channels() -> None:
    model = make_model().eval()
    inputs = make_inputs()
    stacked = torch.stack([inputs[0].real, inputs[0].imag, inputs[1]], dim=-1)
    assert stacked.shape[1:] == model.trainable_input_shape[1:]
    torch.testing.assert_close(model.trainable_sequence(stacked), model(inputs))


def test_angular_bias_is_symmetric_and_most_local_in_the_first_head() -> None:
    model = make_model(dim=16, num_heads=4, length_scales_deg=(2.0, 40.0))
    bias = model.transformer.attention_bias()
    assert bias.shape == (1, 4, NUM_TOKENS, NUM_TOKENS)
    assert torch.all(bias <= 0)
    assert torch.all(torch.diagonal(bias, dim1=-2, dim2=-1) == 0)
    torch.testing.assert_close(bias, bias.transpose(-1, -2))
    assert torch.all(bias[:, :-1] <= bias[:, 1:])
    # the bias is not part of the checkpoint: it follows from the indices and the arguments
    assert not any("separation" in key or "length_scales" in key for key in model.state_dict())


@pytest.mark.parametrize(
    "indices",
    [INDICES + 1, INDICES[::-1].copy(), INDICES[:-64]],
    ids=["not aligned", "descending", "wrong length"],
)
def test_healpix_vit_rejects_indices_that_are_not_complete_windows(indices) -> None:
    with pytest.raises(ValueError):
        make_model(indices=indices)


def test_build_encoder_supports_healpix_vit() -> None:
    physics_model = types.SimpleNamespace(maps_spins=SPINS, num_targets=NUM_TARGETS)
    model = build_encoder(
        "nested_transformer_plain",
        num_input_maps=2,
        embed_dim=64,
        nside=NSIDE,
        nside_down=4,
        num_pixels=len(INDICES),
        batch_size=2,
        indices=INDICES,
        encoder_args={"dim": 16, "depth": 1, "num_heads": 2},
        physics_model=physics_model,
    )
    assert isinstance(model, HealpixPlainVisionTransformer)
    assert model.trainable_input_shape == (2, len(INDICES), 3)
    assert model(make_inputs()).shape == (2, NUM_TARGETS)


def test_build_loss_keeps_the_linear_head_for_embedding_encoders() -> None:
    loss_model = build_loss("mse", encoder=torch.nn.Identity(), embed_dim=5, num_targets=NUM_TARGETS, batch_size=2)
    assert isinstance(loss_model.loss, MSEHead)
