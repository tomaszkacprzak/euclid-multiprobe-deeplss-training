"""Map-only DeepSphere regression network in PyTorch.

This is the PyTorch equivalent of the historical TensorFlow/Keras
``HealpyGCNN`` example that stacks pseudo-convolutions, Chebyshev graph
convolutions, residual graph-convolution blocks, and a dense regression head.

The network is a "main network" in the sense of
:mod:`...networks.base_network`: it subclasses :class:`BaseNetwork`, exposes the
``trainable_sequence``/``trainable_input_shape`` reported by the trainers, and
maps the shared channel-list batch ``(inputs, weights)`` to an ``embed_dim``
embedding that a regression head (see :class:`...networks.losses.MSEModel`)
turns into the targets.
"""

from __future__ import annotations

import numpy as np
import torch
from deepsphere import HealpyGCNN, healpy_layers
from deepsphere.utils import extend_indices
from torch import nn
from torch.nn import functional as F

from euclid_multiprobe_deeplss_training.utils import logger

from .base_network import BaseNetwork
from .common import RunningAvgStdScaler

LOGGER = logger.get_logger(__file__)

class MeanOverPixels(nn.Module):
    """Global average pooling over the HEALPix pixels.

    DeepSphere layers use the ``(batch, pixels, features)`` layout, so the pixel
    axis is ``dim=1``: ``(batch, pixels, features) -> (batch, features)``. The
    result is invariant to the pixel ordering and independent of the footprint
    size.
    """

    def forward(self, x):
        return x.mean(dim=1)


def _stack_channels(inputs: list[torch.Tensor]) -> torch.Tensor:
    """Stack a list of ``(batch_size, num_pixels)`` maps into ``(batch_size, num_pixels, num_channels)``.

    Complex (spin-2) maps contribute their real and imaginary parts as two
    channels, matching the other map encoders.
    """
    channels = []
    for x in inputs:
        if x.is_complex():
            channels.append(x.real)
            channels.append(x.imag)
        else:
            channels.append(x)
    return torch.stack(channels, dim=-1).float()


class ResnetDeepSphereRegressor(HealpyGCNN, BaseNetwork):
    """DeepSphere graph-convolutional encoder for a HEALPix NEST footprint.

    The implementation is preserved from the original DeepSphere example; it
    subclasses both :class:`deepsphere.HealpyGCNN` (the graph-convolution
    container) and :class:`BaseNetwork` (the training interface). The layer
    stack starts with the per-channel :class:`RunningAvgStdScaler` used by the
    other map encoders and ends in ``MeanOverPixels -> Linear(embed_dim)``
    (global average pooling over the pixels of the last feature map), so
    ``forward`` returns an ``(batch_size, embed_dim)`` embedding.
    """

    def __init__(
        self,
        *,
        nside: int,
        indices: list[int] | np.ndarray | torch.Tensor,
        batch_size: int,
        embed_dim: int,
        num_input_maps: int | None = None,
        num_pixels: int | None = None,
        nside_down: int | None = None,
        spins: list[int] | np.ndarray | torch.Tensor | None = None,
        n_filters: int = 32,
        downsampling_layers: int = 2,
        cheby_layers: int = 2,
        residual_layers: int = 6,
        poly_degree: int = 5,
        n_neighbors: int = 20,
    ) -> None:
        if indices is None:
            raise ValueError("indices are required for deepsphere_resnet.")
        if batch_size is None:
            raise ValueError("batch_size is required for deepsphere_resnet.")

        activation = F.relu

        #
        # metadata / channel bookkeeping
        #

        self.batch_size = int(batch_size)
        self.nside = int(nside)
        self.nside_down = None if nside_down is None else int(nside_down)
        self.embed_dim = int(embed_dim)
        self.n_filters = int(n_filters)
        self.num_input_maps = None if num_input_maps is None else int(num_input_maps)

        # The graph network takes the expanded channel count: every complex
        # (spin-2) map is split into a real and an imaginary channel.
        if spins is not None:
            spins_tensor = torch.as_tensor(spins).cpu()
            unsupported = ~((spins_tensor == 0) | (spins_tensor == 2))
            if bool(unsupported.any()):
                raise ValueError(
                    f"Only spin-0 and spin-2 maps are supported, got spins={spins_tensor.tolist()}"
                )
            self.num_scalar_maps = int((spins_tensor == 0).sum())
            self.num_complex_maps = int((spins_tensor == 2).sum())
            self.num_channels = self.num_scalar_maps + 2 * self.num_complex_maps
        else:
            if num_input_maps is None:
                raise ValueError("Provide either spins or num_input_maps for deepsphere_resnet.")
            spins_tensor = torch.zeros(int(num_input_maps), dtype=torch.long)
            self.num_scalar_maps = int(num_input_maps)
            self.num_complex_maps = 0
            self.num_channels = int(num_input_maps)
        self.spins = spins_tensor

        #
        # footprint preparation
        #

        # HealpyGCNN validates that the footprint can be reduced by the layers
        # that downsample. Extend sparse footprints to full NEST parent-pixel
        # groups before constructing the model. If the supplied indices already
        # satisfy this, the call below returns the same set.
        n_side_out = nside // (2 ** (downsampling_layers + cheby_layers))
        if n_side_out < 1:
            raise ValueError("nside is too small for the requested downsampling and Chebyshev layers.")
        indices = extend_indices(np.asarray(indices), nside_in=nside, nside_out=n_side_out)
        downsampling_factor = nside // n_side_out
        output_pixels = np.unique(np.asarray(indices) // (downsampling_factor**2)).size

        self.indices = indices
        self.num_pixels = len(indices)
        if num_pixels is not None and int(num_pixels) != self.num_pixels:
            LOGGER.debug(
                f"deepsphere_resnet extended {num_pixels} input pixels to {self.num_pixels} "
                "to match the graph downsampling."
            )

        #
        # layer stack
        #

        # Per-channel running standardisation of the stacked maps, as in the
        # other map encoders. It preserves the channel count, so the graph
        # layers still see ``num_channels`` input features.
        scaler = RunningAvgStdScaler(
            num_channels=self.num_channels,
            per_sample=True,
            name="scaler_deepsphere_resnet",
        )

        layers: list[nn.Module] = [scaler]

        # Downsampling / pseudo-convolution stack.
        current_filters = self.n_filters
        for _ in range(downsampling_layers):
            layers.append(healpy_layers.HealpyPseudoConv(p=1, Fout=current_filters, activation=activation))
            current_filters *= 2

        # Chebyshev graph-convolution downsampling blocks.
        for _ in range(cheby_layers):
            layers.append(healpy_layers.HealpyChebyshev(K=poly_degree, Fout=current_filters, activation=activation, use_bias=True))
            layers.append(nn.LayerNorm(current_filters))
            layers.append(healpy_layers.HealpyPseudoConv(p=1, Fout=current_filters, activation=activation))

        # Residual Chebyshev graph-convolution blocks.
        for _ in range(residual_layers):
            layers.append(
                healpy_layers.Healpy_ResidualLayer(
                    "CHEBY",
                    layer_kwargs={"K": poly_degree, "activation": activation, "use_bias": True},
                    use_bn=False,
                )
            )

        # Regression head straight from filters to features.
        # Averaging the final feature map over its pixels is on purpose: for cosmo maps we want
        # permutation-invariant ops. The pooled vector has the channel count of the last graph
        # layer, ``current_filters`` (= n_filters * 2**downsampling_layers), not ``n_filters``.
        layers.append(MeanOverPixels())
        layers.append(nn.Linear(current_filters, self.embed_dim))


        #
        # graph network
        #

        # ``HealpyGCNN`` stores the realized modules in ``self.layers_use`` as a
        # ``ModuleList``. Replace it with an equivalent, callable
        # ``nn.Sequential`` so it can also serve as ``trainable_sequence`` for
        # ``torchinfo.summary`` without registering the parameters twice.
        super().__init__(
            nside=nside,
            indices=indices,
            layers=layers,
            n_neighbors=n_neighbors,
            max_batch_size=self.batch_size,
            initial_Fin=self.num_channels,
        )
        self.layers_use = nn.Sequential(*self.layers_use)
        # Expose the scaler directly too, matching the other map encoders.
        self.scaler = scaler
        self.trainable_input_shape = (self.batch_size, self.num_pixels, self.num_channels)

        LOGGER.info(
            f"created ResnetDeepSphereRegressor with nside={nside} nside_down={self.nside_down} "
            f"indices={self.num_pixels} num_channels={self.num_channels} embed_dim={self.embed_dim} "
            f"n_filters={self.n_filters} downsampling_layers={downsampling_layers} "
            f"cheby_layers={cheby_layers} residual_layers={residual_layers}"
        )

    @property
    def trainable_sequence(self) -> nn.Module:
        """The realized layer stack, reported by ``torchinfo.summary``."""
        return self.layers_use

    def forward(self, inputs, weights=None) -> torch.Tensor:
        """Return ``(batch_size, embed_dim)`` embeddings for the unweighted maps.

        ``inputs`` is a channel list of ``(batch_size, num_pixels)`` tensors and
        ``weights`` is accepted for the shared interface but ignored by this
        map-only encoder.
        """
        maps = _stack_channels(inputs)
        if maps.shape[1] != self.num_pixels:
            raise ValueError(
                f"Expected {self.num_pixels} input pixels, got {maps.shape[1]}."
            )
        return super().forward(maps)
