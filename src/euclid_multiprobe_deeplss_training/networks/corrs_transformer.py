from __future__ import annotations

import math
import warnings

import healpy as hp
import numpy as np
import torch
import torch.nn.functional as F
from nestcorr.nestcorr import NestcorrFastFootprint
from nestcorr.pairs import get_pairs_filename
from .common import RunningAvgStdScaler
from torch import Tensor, nn

from euclid_multiprobe_deeplss_training.utils import logger
LOGGER = logger.get_logger(__file__)


NORM_OPS = {"layer": nn.LayerNorm, "rms": nn.RMSNorm}

class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ShiftedWindowBlock1D(nn.Module):
    """
    Pre-norm 1D transformer block with local window attention.

    Input/output:
        x: [batch_size, sequence_length, embedding_dim]

    For shift_size == 0:
        [0 ........ W-1] [W ........ 2W-1] ...

    For shift_size == W // 2:
        [edge] [W/2 ........ W/2+W-1] ... [edge]
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        shift_size: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"dim={dim} must be divisible by num_heads={num_heads}"
            )

        if window_size < 1:
            raise ValueError("window_size must be positive")

        if not 0 <= shift_size < window_size:
            raise ValueError(
                "shift_size must satisfy 0 <= shift_size < window_size"
            )

        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )

        self.attention_output_dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)

        self.feed_forward = FeedForward(
            dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            dropout=dropout,
        )

    def _window_attention(self, x: torch.Tensor) -> torch.Tensor:
        """
        Perform self-attention independently within each local window.

        Instead of cyclically rolling the sequence and constructing a
        pairwise wraparound mask, we offset the window grid with left
        padding. For valid tokens, this is equivalent to cyclic shifting
        followed by masking the wrapped edge regions.
        """
        batch_size, length, dim = x.shape
        window_size = self.window_size

        # Regular windows use no left padding.
        #
        # For a shift S, adding W-S tokens on the left produces:
        #
        #   [padding, x[0:S]]
        #   [x[S:S+W]]
        #   [x[S+W:S+2W]]
        #   ...
        #
        left_pad = (
            0
            if self.shift_size == 0
            else window_size - self.shift_size
        )

        # Make the padded length divisible by window_size.
        right_pad = (-(left_pad + length)) % window_size

        # Pad sequence dimension, not embedding dimension.
        x = F.pad(
            x,
            pad=(0, 0, left_pad, right_pad),
            mode="constant",
            value=0.0,
        )

        padded_length = x.shape[1]
        num_windows = padded_length // window_size

        # True for real tokens; False for padding.
        valid = torch.ones(
            batch_size,
            length,
            dtype=torch.bool,
            device=x.device,
        )
        valid = F.pad(
            valid,
            pad=(left_pad, right_pad),
            mode="constant",
            value=False,
        )

        # Convert windows into additional batch elements:
        #
        # [B, num_windows, W, D]
        #     -> [B * num_windows, W, D]
        #
        windows = x.reshape(
            batch_size,
            num_windows,
            window_size,
            dim,
        ).reshape(
            batch_size * num_windows,
            window_size,
            dim,
        )

        valid_windows = valid.reshape(
            batch_size,
            num_windows,
            window_size,
        ).reshape(
            batch_size * num_windows,
            window_size,
        )

        attended_windows, _ = self.attention(
            query=windows,
            key=windows,
            value=windows,
            # For MultiheadAttention, True means this key is ignored.
            key_padding_mask=~valid_windows,
            need_weights=False,
        )

        # Reverse the window partition.
        x = attended_windows.reshape(
            batch_size,
            num_windows,
            window_size,
            dim,
        ).reshape(
            batch_size,
            padded_length,
            dim,
        )

        # Remove left and right padding.
        return x[:, left_pad : left_pad + length, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm attention residual.
        x = x + self.attention_output_dropout(
            self._window_attention(self.norm1(x))
        )

        # Pre-norm feed-forward residual.
        x = x + self.feed_forward(self.norm2(x))

        return x


class TargetQueryCrossAttentionHead(nn.Module):
    """
    Aggregate an encoded sequence with one learned query per regression target.

    Input:
        memory: [batch_size, sequence_length, dim]

    Output:
        predictions: [batch_size, num_targets]

    Each target query attends globally to every encoded sequence position. This
    preserves target-specific information that would otherwise be discarded by
    reducing the sequence to one mean-pooled vector.
    """

    def __init__(
        self,
        dim: int,
        num_targets: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        norm_type: str = "layer", # "layer", "rms"
    ) -> None:
        super().__init__()

        if norm_type not in ["layer", "rms"]:
            raise ValueError(f"norm_type must be 'layer' or 'rms', got {norm_type}")

        if dim < 1:
            raise ValueError("dim must be positive")

        if num_targets < 1:
            raise ValueError("num_targets must be positive")

        if num_heads < 1:
            raise ValueError("num_heads must be positive")

        if dim % num_heads != 0:
            raise ValueError(
                f"dim={dim} must be divisible by num_heads={num_heads}"
            )

        if mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")

        self.dim = dim
        self.num_targets = num_targets

        # Query t is learned specifically for regression target t.
        # It is shared across examples and expanded over the batch at runtime.
        self.target_queries = nn.Parameter(
            torch.empty(1, num_targets, dim)
        )
        nn.init.trunc_normal_(self.target_queries, std=0.02)

        # Pre-norm cross-attention. The queries provide Q, while the encoded
        # correlation sequence provides both K and V.
        self.query_norm = NORM_OPS[norm_type](dim)
        self.memory_norm = NORM_OPS[norm_type](dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.attention_output_dropout = nn.Dropout(dropout)

        # A decoder-style FFN refines each target representation independently.
        self.feed_forward_norm = NORM_OPS[norm_type](dim)
        self.feed_forward = FeedForward(
            dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            dropout=dropout,
        )
        self.output_norm = NORM_OPS[norm_type](dim)

        # Target-specific scalar readout. This is equivalent to giving every
        # target its own Linear(dim, 1), but is evaluated in one einsum.
        self.output_weight = nn.Parameter(
            torch.empty(num_targets, dim)
        )
        self.output_bias = nn.Parameter(torch.zeros(num_targets))
        nn.init.trunc_normal_(self.output_weight, std=0.02)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        if memory.ndim != 3:
            raise ValueError(
                "Expected memory with shape "
                "[batch_size, sequence_length, embedding_dim]"
            )

        batch_size, sequence_length, dim = memory.shape

        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")

        if dim != self.dim:
            raise ValueError(
                f"Expected memory embedding dimension {self.dim}, got {dim}"
            )

        # expand creates a view; it does not duplicate the learned parameters.
        queries = self.target_queries.expand(batch_size, -1, -1)
        normalized_memory = self.memory_norm(memory)

        attended, _ = self.cross_attention(
            query=self.query_norm(queries),
            key=normalized_memory,
            value=normalized_memory,
            need_weights=False,
        )

        queries = queries + self.attention_output_dropout(attended)
        queries = queries + self.feed_forward(
            self.feed_forward_norm(queries)
        )
        queries = self.output_norm(queries)

        # [B, T, D] x [T, D] -> [B, T]
        predictions = torch.einsum(
            "btd,td->bt",
            queries,
            self.output_weight,
        )
        return predictions + self.output_bias


class ShiftedWindowTransformerRegressor(nn.Module):
    """
    1D shifted-window transformer for multi-output regression.

    Input:
        x: [batch_size, num_dimensions, num_channels]

    Output:
        y: [batch_size, embed_dim]
    """

    def __init__(
        self,
        input_channels: int,
        embed_dim: int,
        sequence_length: int,
        inner_embed_dim: int = 32,
        depth: int = 6,
        num_heads: int = 8,
        window_size: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attention_dropout: float = 0.0,
        norm_type: str = "rms", # "layer", "rms"
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()

        if norm_type not in ["layer", "rms"]:
            raise ValueError(f"norm_type must be 'layer' or 'rms', got {norm_type}")

        if input_channels < 1:
            raise ValueError("input_channels must be positive")

        if embed_dim < 1:
            raise ValueError("embed_dim must be positive")

        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")

        if depth < 1:
            raise ValueError("depth must be positive")

        if inner_embed_dim % num_heads != 0:
            raise ValueError(
                "inner_embed_dim must be divisible by num_heads"
            )

        self.input_channels = input_channels
        self.sequence_length = sequence_length

        # Project each position's input-channel vector into the model
        # embedding dimension:
        #
        # [B, L, input_channels] -> [B, L, inner_embed_dim]
        #
        self.input_projection = nn.Linear(
            input_channels,
            inner_embed_dim,
        )

        # Absolute position information. This is useful because window
        # attention alone does not identify the absolute sequence position.
        # [1, sequence_length, inner_embed_dim] -> [batch_size, sequence_length, inner_embed_dim]
        self.position_embedding = nn.Parameter(
            torch.empty(1, sequence_length, inner_embed_dim)
        )
        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02,
        )

        self.input_dropout = nn.Dropout(dropout)

        # Even blocks: regular windows.
        # Odd blocks: windows shifted by half their size.
        self.blocks = nn.ModuleList(
            [
                ShiftedWindowBlock1D(
                    dim=inner_embed_dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=(
                        0
                        if block_index % 2 == 0
                        else window_size // 2
                    ),
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                )
                for block_index in range(depth)
            ]
        )

        self.final_norm = NORM_OPS[norm_type](inner_embed_dim)

        # Replace global mean pooling with one learned query per regression
        # target. Every target can attend to a different subset of the full
        # encoded correlation sequence.
        self.target_query_head = TargetQueryCrossAttentionHead(
            dim=inner_embed_dim,
            num_targets=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=attention_dropout,
            norm_type=norm_type,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "Expected x with shape "
                "[batch_size, num_dimensions, num_channels]"
            )

        _, length, channels = x.shape

        if length != self.sequence_length:
            raise ValueError(f"Expected sequence length {self.sequence_length}, got {length}")

        if channels != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got {channels}"
            )


        x = self.input_projection(x)

        x = x + self.position_embedding

        x = self.input_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        # One learned query per target performs global cross-attention over
        # all sequence positions. No mean/single-vector pooling is used.
        # No output activation: appropriate for unconstrained regression.
        return self.target_query_head(x)




def get_footprint_indices(indices, L, R):
    assert np.all(np.diff(indices) >= 0), "indices must be sorted"
    return np.unique(np.asarray(indices) // ((hp.order2nside(L) // hp.order2nside(R)) ** 2))

class FlattenChannels(nn.Module):
    """Flatten the channels dimension of the input tensor."""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.reshape(x.shape[0], -1, 1)

class ShiftedWindowTransformerCorrNetwork(nn.Module):
    """Encode part-sky maps by applying a transformer to their correlations.

    Maps and weights are channel lists with entries shaped ``(batch, pixels)``.
    Nestcorr computes every correlation using the supplied physics weights.
    The resulting correlation sequence is passed to a 
    :class:`ShiftedWindowTransformerRegressor`, with one input feature per
    correlation.
    """

    tag = "corr_transformer"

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
        inner_embed_dim: int = 128,
        depth: int = 6,
        num_heads: int = 8,
        window_size: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        norm_type = "layer", # "layer", "rms"
        scaler: str = "none", # "none", "asinh"
        weighted_correlations: bool = True,
    ) -> None:
        super().__init__()

        # 
        # preliminaries
        #

        self.batch_size = batch_size
        self.weighted_correlations = weighted_correlations
        self.embed_dim = int(embed_dim)
        self.norm_type = norm_type
        self.num_channels = int(num_channels)
        if self.num_channels <= 0:
            raise ValueError("num_channels must be positive.")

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
        
        seq = []


        # scaler
        self.scaler = RunningAvgStdScaler(num_channels=self.num_channel_pairs, per_sample=True)
        # self.scaler_map = RunningAvgStdScaler(num_channels=self.num_channels, per_sample=True)

        # flattener
        self.flattener = FlattenChannels()

        # transformer
        self.transformer = ShiftedWindowTransformerRegressor(
            # input_channels=1,
            input_channels=self.num_channel_pairs,
            embed_dim=self.embed_dim,
            sequence_length=self.num_corrs,
            inner_embed_dim=inner_embed_dim,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=attention_dropout,
            norm_type=self.norm_type,
        )

        # finalize trainable sequence
        self.trainable_sequence = nn.Sequential(
            # self.scaler,
            # self.flattener,
            self.transformer,
        )
        self.trainable_input_shape = (self.batch_size, self.num_corrs, self.num_channel_pairs)

        # report
        LOGGER.debug(f"created ShiftedWindowTransformerCorrNetwork with nside={self.nside} nside_down={self.nside_down} indices={len(self.indices)} num_channels={self.num_channels}")
        LOGGER.debug(f" -- input shape {self.trainable_input_shape}")
        LOGGER.debug(f" -- spins={self.spins}")
        LOGGER.debug(f" -- num_corrs={self.num_corrs} num_channel_pairs={self.num_channel_pairs}")
        LOGGER.debug(f" -- embed_dim={self.embed_dim} inner_embed_dim={inner_embed_dim} depth={depth} num_heads={num_heads} window_size={window_size} mlp_ratio={mlp_ratio} dropout={dropout} attention_dropout={attention_dropout}")



    def forward(self, maps, weights) -> torch.Tensor:
        """Return one transformer embedding for every set of input maps."""
        
        for i, m in enumerate(maps):
            LOGGER.debug(f"ShiftedWindowTransformerCorrNetwork: maps[{i}].shape={m.shape} dtype={m.dtype}")

        # check the number of maps in the batch should be the same as the number of channels declared
        if len(maps) != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} input channels, "
                f"got {len(maps)}."
            )

        # each channel map should have the same number of pixels
        for i, m in enumerate(maps):
            assert m.shape[1] == self.num_pixels, f"map {i} has {m.shape[1]} pixels, expected {self.num_pixels}"
            assert m.shape[0] == self.batch_size, f"map {i} has {m.shape[0]} rows, expected {self.batch_size}"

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


        # scale scalar maps to density contrast
        for i in range(len(maps)):

            if self.spins[i] == 0: # scalar map

                # convert to density contrast
                weighted_mean = torch.sum(maps[i] * weights[i], -1, keepdim=True) / torch.sum(weights[i], -1, keepdim=True) # compute the weighted mean
                maps[i] = maps[i] / weighted_mean.clamp_min(1e-6) - 1 # do density contrast, avoid division by zero
                maps[i] = torch.where(weights[i] == 0, 0, maps[i]) # set zero-weight pixels to zero
                if LOGGER.isEnabledFor(logger.logging.DEBUG):
                    sum_draw0 = ((maps[i]==-1) & (weights[i]>0)).sum()
                    sum_valid = (weights[i]>0).sum()
                    LOGGER.debug(f'normalization channel {i:02d} mean={torch.mean(maps[i][maps[i]!=0]): 0.5f} \
                                    min={torch.min(maps[i][maps[i]!=0]): 0.5f} \
                                    max={torch.max(maps[i][maps[i]!=0]): 0.5f}  \
                                    num(-1, valid)={sum_draw0}/{sum_valid}')

            elif self.spins[i] == 2: # shear map

                # do nothing for shear maps
                pass 

        # if we have a spin2 channels, use everything as complex numbers
        if self.complex_input: # use scalar maps as complex numbers with real component (imag set to zero)
            maps = torch.stack([m.to(torch.complex64) for m in maps], dim=-1)
        else:
            maps = torch.stack(maps, dim=-1) # stack scalar maps only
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

        # scale correlations (based on full training set)
        correlations_unique = self.scaler(correlations_unique)

        # trainable part 
        outputs = self.trainable_sequence(correlations_unique)

        return outputs
