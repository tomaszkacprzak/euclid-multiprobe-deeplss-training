from __future__ import annotations

import healpy as hp
import torch
from nestcorr.nestcorr import NestcorrFastFootprint
from nestcorr.pairs import get_pairs_filename
from torch import Tensor, nn
import numpy as np
from euclid_multiprobe_deeplss_training.utils import logger

from .base_network import BaseNetwork
from .common import RunningAvgStdScaler

from torch.nn.utils.parametrizations import weight_norm

LOGGER = logger.get_logger(__file__)

def get_footprint_indices(indices, L, R):
    assert np.all(np.diff(indices) >= 0), "indices must be sorted"
    return np.unique(np.asarray(indices) // ((hp.order2nside(L) // hp.order2nside(R)) ** 2))

class FlattenChannels(nn.Module):
    """Flatten the channels dimension of the input tensor."""

    def forward(self, x):
        return x.reshape(x.shape[0], -1)

class MLPRegressor(nn.Module):
    """Simple fully-connected regressor.

    Input:
        x: [batch_size, num_features]

    Output:
        y: [batch_size, output_dim]
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_hidden_layers: int,
        hidden_dim: int,
        dropout: float = 0.0,
        use_weight_norm: bool = False,
    ) -> None:
        super().__init__()

        if input_dim < 1:
            raise ValueError("input_dim must be positive")

        if output_dim < 1:
            raise ValueError("output_dim must be positive")

        if num_hidden_layers < 0:
            raise ValueError("num_hidden_layers must be non-negative")

        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must satisfy 0 <= dropout < 1")

        dims = [input_dim] + [hidden_dim] * num_hidden_layers + [output_dim]
        layers: list[nn.Module] = []
        for layer_index in range(len(dims) - 1):
            linear = nn.Linear(dims[layer_index], dims[layer_index + 1])
            if use_weight_norm:
                linear = weight_norm(linear)
            layers.append(linear)
            is_last = layer_index == len(dims) - 2
            if not is_last:
                layers.append(nn.ReLU())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError(
                "Expected x with shape [batch_size, num_features]"
            )
        return self.net(x)


########################################################################################
########################################################################################
##
##
## Main network class
##
##
########################################################################################
########################################################################################


class CorrsMLP(BaseNetwork):
    """Encode part-sky maps with an MLP applied to their correlations.

    This mirrors the sequential processing flow of
    :class:`~euclid_multiprobe_deeplss_training.networks.corrs_transformer.ShiftedWindowTransformerCorrNetwork`,
    but replaces the shifted-window transformer with a simple fully-connected
    network:

    1. Nestcorr computes every correlation using the supplied physics weights.
    2. The unique channel pairs are selected and normalised by a running scaler.
    3. The flattened correlation vector is passed through an MLP with
       ``num_hidden_layers`` hidden layers, each with ``hidden_dim`` neurons.
    """

    tag = "corrs_mlp"

    def __init__(
        self,
        *,
        batch_size: int,
        indices: list[int] | torch.Tensor,
        nside: int,
        nside_down: int,
        num_channels: int,
        spins: list[int],
        embed_dim: int,
        pairs_filename: str | None = None,
        sub_batch_size: int = 16,
        device: torch.device | str | None = None,
        num_hidden_layers: int = 2,
        hidden_dim: int = 256,
        dropout: float = 0.0,
        use_weight_norm: bool = False,
        scaler: str = "none",  # "none", "asinh"
        weighted_correlations: bool = True,
    ) -> None:
        super().__init__()

        #
        # preliminaries
        #

        self.batch_size = batch_size
        self.weighted_correlations = weighted_correlations
        self.embed_dim = int(embed_dim)
        self.num_channels = int(num_channels)
        if self.num_channels <= 0:
            raise ValueError("num_channels must be positive.")

        self.num_hidden_layers = int(num_hidden_layers)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.use_weight_norm = use_weight_norm

        self.nside = nside
        self.nside_down = nside_down
        L = hp.nside2order(self.nside)
        R = hp.nside2order(self.nside_down)

        self.indices = indices
        self.num_pixels = len(self.indices)
        if len(spins) != self.num_channels:
            raise ValueError("spins must have the same length as num_channels.")
        self.spins = torch.as_tensor(spins)
        self.complex_input = bool(torch.any(self.spins == 2))
        self.num_channel_pairs = self.num_channels * (self.num_channels + 1) // 2

        #
        # correlator
        #

        self.correlator = NestcorrFastFootprint(
            L=L,
            spins=self.spins,
            R_footprint=R,
            matmul_precision="high",
            footprint_indices=get_footprint_indices(self.indices, L, R),
            symmetrize=True,
            execution="fused",
            pairs_filename=pairs_filename if pairs_filename is not None else get_pairs_filename(L),
        ).to(device)
        self.num_corrs = self.correlator.num_output_bins

        self.register_buffer(
            "upper_triangular_idx",
            torch.triu_indices(self.num_channels, self.num_channels),
            persistent=False,
        )

        #
        # trainable part
        #

        # scaler
        if scaler == "none":
            self.scaler = nn.Identity()
        elif scaler == "RunningAvgStd":
            self.scaler = RunningAvgStdScaler(num_channels=self.num_channel_pairs, per_sample=True, name="scaler_corrs_mlp")
        else:
            raise ValueError(f"Invalid scaler: {scaler}")

        # flattener
        self.flattener = FlattenChannels()

        # MLP
        self.mlp = MLPRegressor(
            input_dim=self.num_channel_pairs * self.num_corrs,
            output_dim=self.embed_dim,
            num_hidden_layers=self.num_hidden_layers,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            use_weight_norm=self.use_weight_norm,
        )

        # finalize trainable sequence
        self.set_trainable_sequence(
            nn.Sequential(
                self.scaler,
                self.flattener,
                self.mlp,
            ),
            (self.batch_size, self.num_corrs, self.num_channel_pairs),
        )

        # report
        LOGGER.info(
            f"created CorrsMLP with nside={self.nside} nside_down={self.nside_down} "
            f"indices={len(self.indices)} num_channels={self.num_channels}"
        )
        LOGGER.info(f" -- input shape {self.trainable_input_shape}")
        LOGGER.info(f" -- spins={self.spins}")
        LOGGER.info(f" -- num_corrs={self.num_corrs} num_channel_pairs={self.num_channel_pairs}")
        LOGGER.info(f" -- embed_dim={self.embed_dim} num_hidden_layers={self.num_hidden_layers} hidden_dim={self.hidden_dim} dropout={self.dropout} use_weight_norm={self.use_weight_norm}")
        LOGGER.info(f" -- scaler={scaler}")

    def forward(self, maps, weights) -> torch.Tensor:
        """Return one MLP embedding for every set of input maps."""

        if LOGGER.isEnabledFor(logger.logging.DEBUG):
            for i, m in enumerate(maps):
                LOGGER.debug(
                    f"CorrsMLP: maps[{i}].shape={m.shape} dtype={m.dtype}"
                )

        # check the number of maps in the batch should be the same as the number of channels declared
        if len(maps) != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} input channels, "
                f"got {len(maps)}."
            )

        # each channel map should have the same number of pixels
        for i, m in enumerate(maps):
            assert m.shape[1] == self.num_pixels, (
                f"map {i} has {m.shape[1]} pixels, expected {self.num_pixels}"
            )
            assert m.shape[0] == self.batch_size, (
                f"map {i} has {m.shape[0]} rows, expected {self.batch_size}"
            )

        if len(weights) != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} weight channels, got {len(weights)}."
            )
        for i, (channel, weight) in enumerate(zip(maps, weights, strict=True)):
            if weight.shape != channel.shape:
                raise ValueError(
                    f"Weight channel {i} has shape {tuple(weight.shape)}, "
                    f"expected {tuple(channel.shape)}."
                )
            if weight.is_complex():
                raise TypeError("Correlation weights must be real-valued.")

        # if we have a spin2 channels, use everything as complex numbers
        if self.complex_input:  # use scalar maps as complex numbers with real component (imag set to zero)
            maps = torch.stack([m.to(torch.complex64) for m in maps], dim=-1)
        else:
            maps = torch.stack(maps, dim=-1)  # stack scalar maps only
        weights = torch.stack(weights, dim=-1).to(dtype=maps.real.dtype)
        if not self.weighted_correlations:
            weights = torch.ones_like(weights)

        # reshape for correlations
        maps = torch.movedim(maps, -1, 1).contiguous()  # -> (batch_size, num_channels, num_pixels)
        weights = torch.movedim(weights, -1, 1).contiguous()  # -> (batch_size, num_channels, num_pixels)

        # main magic - calculate the correlations
        correlations = self.correlator(maps, weights)

        # empty or entirely masked bins have no measured correlation. Encode
        # them as zero before scaling and updating normalization statistics.
        correlations = torch.nan_to_num(correlations, nan=0.0, posinf=0.0, neginf=0.0)
        correlations_unique = correlations[
            :,
            self.upper_triangular_idx[0],
            self.upper_triangular_idx[1],
            :,
        ].transpose(1, 2)

        outputs = self.trainable_sequence(correlations_unique)
        return outputs
