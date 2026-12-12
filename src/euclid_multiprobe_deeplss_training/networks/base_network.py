"""Shared base class for the main encoder networks.

Every class returned by
:func:`euclid_multiprobe_deeplss_training.networks.builder.build_encoder` is a
"main network". The single-model (:mod:`...training`) and multi-model
(:mod:`...training_multi`) trainers, together with the prediction and profiling
entry points, only rely on the small interface described here, so a new encoder
can be added by subclassing :class:`BaseNetwork` and implementing ``forward``.

Required class attributes
-------------------------
predicts_targets : bool
    ``False`` (default) when ``forward`` returns an embedding that a linear
    regression head maps to the targets. ``True`` when ``forward`` already
    returns the targets themselves; ``build_loss`` then wraps the encoder with
    the parameter-free identity MSE head (see
    :class:`...networks.losses.MSEIdentityHead`).

Required instance attributes
----------------------------
trainable_sequence : nn.Module
    The submodule that receives one batch in the trainers' model summary,
    ``torchinfo.summary(encoder.trainable_sequence, input_size=...)``. In the
    current networks this is the ``nn.Sequential`` pipeline that ``forward``
    also calls, so it contains every trainable parameter. Use
    :meth:`BaseNetwork.set_trainable_sequence` to set it together with its shape.
trainable_input_shape : tuple[int, ...]
    Shape of one input to ``trainable_sequence``.
embed_dim : int
    Dimension of the embedding returned by ``forward`` (``num_targets`` when
    ``predicts_targets`` is ``True``).
batch_size : int
    Batch size fixed at construction time.
nside, nside_down : int
    HEALPix resolutions of the input maps and of the coarser footprint.
num_pixels : int
    Number of pixels in each input map.
num_channels : int
    Number of input channels (a complex map counts as one channel).
spins : Tensor
    Per-channel HEALPix spin values.

Required methods
----------------
forward(inputs, weights) -> Tensor
    Map a batch of channel lists to embeddings. ``inputs`` and ``weights`` are
    lists of ``(batch_size, num_pixels)`` tensors; the returned embeddings have
    shape ``(batch_size, embed_dim)``. Map encoders may ignore ``weights`` but
    must keep the argument for the shared interface.
"""

from __future__ import annotations

from torch import Tensor, nn


class BaseNetwork(nn.Module):
    """Template for the main encoder networks used by the training pipelines."""

    #: Whether ``forward`` already returns the regression targets.
    predicts_targets: bool = False

    # Interface attributes filled in by every concrete network's ``__init__``.
    trainable_sequence: nn.Module
    trainable_input_shape: tuple[int, ...]
    embed_dim: int
    batch_size: int
    nside: int
    nside_down: int
    num_pixels: int
    num_channels: int
    spins: Tensor

    def set_trainable_sequence(self, sequence: nn.Module, input_shape: tuple[int, ...]) -> None:
        """Register the sequential pipeline reported by ``torchinfo.summary``."""
        self.trainable_sequence = sequence
        self.trainable_input_shape = tuple(input_shape)

    def forward(self, inputs, weights) -> Tensor:
        """Return ``(batch_size, embed_dim)`` embeddings for ``inputs``/``weights``."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward(inputs, weights)."
        )
