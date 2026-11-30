from __future__ import annotations

import math
import warnings

import healpy as hp
import numpy as np
import torch
import torch.nn.functional as F
from nestcorr.nestcorr import NestcorrFastFootprint
from nestcorr.pairs import get_pairs_filename
from torch import Tensor, nn

from euclid_multiprobe_deeplss_training.utils import logger
LOGGER = logger.get_logger(__file__)




class RunningMedianAsinh(nn.Module):
    """
    Apply asinh(x / running_median) to a finite floating-point tensor.

    Input/output shape:
        (batch_size, num_pixels, num_channels)

    Training:
        1. Compute each sample's median along the pixel axis.
        2. Average those medians across the batch.
        3. Update the cumulative average across training batches.
        4. Transform the input using the updated running statistic.

    Evaluation:
        Transform the input using the stored statistic without updating it.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()

        if not isinstance(num_channels, int) or num_channels <= 0:
            raise ValueError("num_channels must be a positive integer.")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive.")

        self.num_channels = num_channels
        self.eps = eps

        self.register_buffer("running_median", torch.zeros(num_channels))
        self.register_buffer(
            "num_batches_tracked",
            torch.tensor(0, dtype=torch.long),
        )

    @torch.no_grad()
    def reset_running_stats(self) -> None:
        self.running_median.zero_()
        self.num_batches_tracked.zero_()

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.num_channels:
            raise ValueError(
                f"Expected (B, P, {self.num_channels}), got {tuple(x.shape)}."
            )
        if not x.is_floating_point():
            raise TypeError("x must be a floating-point tensor.")
        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("Batch and pixel dimensions must be nonempty.")
        if x.device != self.running_median.device:
            raise ValueError(
                "Move the module to x.device using module.to(x.device)."
            )

        # Avoid doing the division in float16/bfloat16.
        work = (
            x.float()
            if x.dtype in (torch.float16, torch.bfloat16)
            else x
        )

        if self.training:
            # Statistics are not part of the gradient computation.
            with torch.no_grad():
                sample_medians = work.median(dim=1).values  # (B, C)
                batch_median = sample_medians.mean(dim=0)   # (C,)
                batch_median = batch_median.to(self.running_median.dtype)

                self.num_batches_tracked.add_(1)

                # Cumulative average: r_t = r_(t-1) + (m_t - r_(t-1)) / t
                self.running_median.add_(
                    (batch_median - self.running_median)
                    / self.num_batches_tracked
                )

        elif self.num_batches_tracked.item() == 0:
            warnings.warn("Run at least one training batch before evaluation.", stacklevel=2)

        median = self.running_median.to(dtype=work.dtype)

        # Enforce |denominator| >= eps while preserving negative signs.
        # An exactly zero median becomes +eps.
        scale = torch.where(
            median < 0,
            median.clamp(max=-self.eps),
            median.clamp(min=self.eps),
        )

        # (1, 1, C) broadcasts across samples and pixels.
        return torch.asinh(work / scale.view(1, 1, -1)).to(dtype=x.dtype)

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
    ) -> None:
        super().__init__()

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
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.attention_output_dropout = nn.Dropout(dropout)

        # A decoder-style FFN refines each target representation independently.
        self.feed_forward_norm = nn.LayerNorm(dim)
        self.feed_forward = FeedForward(
            dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            dropout=dropout,
        )
        self.output_norm = nn.LayerNorm(dim)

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
        max_length: int,
        inner_embed_dim: int = 32,
        depth: int = 6,
        num_heads: int = 8,
        window_size: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attention_dropout: float = 0.0,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()

        if input_channels < 1:
            raise ValueError("input_channels must be positive")

        if embed_dim < 1:
            raise ValueError("embed_dim must be positive")

        if max_length < 1:
            raise ValueError("max_length must be positive")

        if depth < 1:
            raise ValueError("depth must be positive")

        if inner_embed_dim % num_heads != 0:
            raise ValueError(
                "inner_embed_dim must be divisible by num_heads"
            )

        self.input_channels = input_channels
        self.max_length = max_length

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
        self.position_embedding = nn.Parameter(
            torch.empty(1, max_length, inner_embed_dim)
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

        self.final_norm = nn.LayerNorm(inner_embed_dim)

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
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "Expected x with shape "
                "[batch_size, num_dimensions, num_channels]"
            )

        _, length, channels = x.shape

        if length < 1:
            raise ValueError("num_dimensions must be positive")

        if channels != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, "
                f"got {channels}"
            )

        if length > self.max_length:
            raise ValueError(
                f"Input length {length} exceeds "
                f"max_length={self.max_length}"
            )

        x = self.input_projection(x)

        x = (
            x
            + self.position_embedding[:, :length, :]
        )

        x = self.input_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        # One learned query per target performs global cross-attention over
        # all sequence positions. No mean/single-vector pooling is used.
        # No output activation: appropriate for unconstrained regression.
        return self.target_query_head(x)



class InputBatchNorm(nn.Module):
    def __init__(self, num_dimensions, num_channels):
        super().__init__()

        self.num_dimensions = num_dimensions
        self.num_channels = num_channels

        self.bn = nn.BatchNorm1d(num_dimensions * num_channels, track_running_stats=True)

    def forward(self, x):
        # x: (B, D, C)
        original_shape = x.shape

        # (B, D, C) -> (B, D*C)
        x = x.reshape(x.shape[0], -1)

        # Normalize each of the D*C features across the batch
        x = self.bn(x)

        # (B, D*C) -> (B, D, C)
        x = x.reshape(original_shape)

        return x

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
        preprocess_function: callable | None = None,
        inner_embed_dim: int = 128,
        depth: int = 6,
        num_heads: int = 8,
        window_size: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        scaler: str = "none", # "none", "asinh"
        weighted_correlations: bool = True,
    ) -> None:
        super().__init__()

        self.batch_size = batch_size
        self.weighted_correlations = weighted_correlations
        self.preprocess_function = preprocess_function
        self.embed_dim = int(embed_dim)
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

        # trainable part
        
        seq = []

        self.correlation_batch_norm = InputBatchNorm(self.num_corrs, self.num_channel_pairs)
        seq.append(self.correlation_batch_norm)
        
        self.scaler = None
        if scaler == "asinh":
            self.scaler = RunningMedianAsinh(self.num_channel_pairs)
            seq.append(self.scaler)

        self.flattener = FlattenChannels()
        seq.append(self.flattener)

        self.transformer = ShiftedWindowTransformerRegressor(
            input_channels=1,
            embed_dim=self.embed_dim,
            max_length=self.num_channel_pairs * self.num_corrs,
            inner_embed_dim=inner_embed_dim,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=attention_dropout,
        )
        seq.append(self.transformer)

        self.trainable_sequence = nn.Sequential(*seq)
        self.trainable_input_shape = (self.batch_size, self.num_corrs, self.num_channel_pairs)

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

        # Physics has already prepared the maps. Keep an explicitly configured
        # preprocessing callback available without recomputing its weights.
        if self.preprocess_function is not None:
            maps = self.preprocess_function(maps)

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

        outputs = self.trainable_sequence(correlations_unique)
        return outputs

        # if self.scaler is not None:
        #     correlations_unique = self.scaler(correlations_unique)

        # correlations_normalized = self.correlation_batch_norm(correlations_unique)
        # correlations_flat = correlations_normalized.reshape(correlations_normalized.shape[0], -1, 1)
    
        # return self.transformer(correlations_flat)



# class CorrPrepper(nn.Module):
#     """
#     """

#     tag = "corr_prepper"

#     def __init__(
#         self,
#         *,
#         batch_size: int,
#         indices: list[int] | torch.Tensor,
#         nside: int,
#         nside_down: int,
#         num_channels: int,
#         spins: list[int],
#         pairs_filename: str | None = None,
#         sub_batch_size: int = 16,
#         device: torch.device | str | None = None,
#         weight_function: callable | None = None,
#         preprocess_function: callable | None = None,
#     ) -> None:
#         super().__init__()

#         self.batch_size = batch_size
#         self.weight_function = weight_function
#         self.preprocess_function = preprocess_function
#         self.num_channels = int(num_channels)
#         if self.num_channels <= 0:
#             raise ValueError("num_channels must be positive.")

#         self.nside = nside
#         self.nside_down = nside_down
#         L = hp.nside2order(self.nside)
#         R = hp.nside2order(self.nside_down)

#         self.indices = indices
#         self.num_pixels = len(indices)
#         if len(spins) != self.num_channels:
#             raise ValueError("spins must have the same length as num_channels.")
#         self.spins = spins
#         self.num_channel_pairs = self.num_channels * (self.num_channels + 1) // 2

#         self.correlator = NestcorrFastFootprint(
#             L=L,
#             spins=self.spins,
#             R_footprint=R,
#             matmul_precision="high",
#             footprint_indices=get_footprint_indices(self.indices, L, R),
#             symmetrize=True,
#             execution="fused",
#             pairs_filename=pairs_filename if pairs_filename is not None else get_pairs_filename(L),
#         ).to(device)
#         self.num_corrs = self.correlator.num_output_bins
        

#     def forward(self, maps):
    
#         for i, m in enumerate(maps):
#             print(f"CorrPrepper: maps[{i}].shape={m.shape} dtype={m.dtype}", flush=True)

#         # check the number of maps in the batch should be the same as the number of channels declared
#         if len(maps) != self.num_channels:
#             raise ValueError(
#                 f"Expected {self.num_channels} input channels, "
#                 f"got {len(maps)}."
#             )

#         # each channel map should have the same number of pixels
#         for i, m in enumerate(maps):
#             assert m.shape[1] == self.num_pixels, f"map {i} has {m.shape[1]} pixels, expected {self.num_pixels}"
#             assert m.shape[0] == self.batch_size, f"map {i} has {m.shape[0]} rows, expected {self.batch_size}"

#         # calculate wegiths used for correlations (list of tensors with shape (batch_size, num_pixels))
#         weights = self.weight_function(maps)

#         # convert the raw counts to density contrast, subtract the mean from shear/kappa maps
#         # maps is a list of tensors with shape (batch_size, num_pixels)
#         maps = self.preprocess_function(maps)

#         # if we have a spin2 channels, use everything as complex numbers
#         if self.complex_input: # use scalar maps as complex numbers with real component (imag set to zero)
#             maps = torch.stack([m.to(torch.complex64) for m in maps], dim=-1)
#         else:
#             maps = torch.stack(maps, dim=-1) # stack scalar maps only
#         weights = torch.stack(weights, dim=-1) # stack scalar weights

#         # main magic - calculate the correlations
#         correlations = self.correlator(maps, weights)

#         # empty or entirely masked bins have no measured correlation. Encode
#         # them as zero before scaling and updating normalization statistics.
#         correlations = torch.nan_to_num(correlations, nan=0.0, posinf=0.0, neginf=0.0)
#         correlations_unique = correlations[
#             :,
#             self.upper_triangular_idx[0],
#             self.upper_triangular_idx[1],
#             :,
#         ].transpose(1, 2)

#         return correlations_unique




# class ShiftedWindowVectorTransformerNetwork(nn.Module):
#     """
#     """

#     tag = "vector_transformer"

#     def __init__(
#         self,
#         *,
#         batch_size: int,
#         num_channels: int,
#         num_corrs: int,
#         embed_dim: int,
#         sub_batch_size: int = 16,
#         device: torch.device | str | None = None,
#         inner_embed_dim: int = 128,
#         depth: int = 6,
#         num_heads: int = 8,
#         window_size: int = 64,
#         mlp_ratio: float = 4.0,
#         dropout: float = 0.0,
#         attention_dropout: float = 0.0,
#         scaler: str = "none", # "none", "asinh"
#     ) -> None:
#         super().__init__() 

#         self.embed_dim = int(embed_dim)
#         self.num_corrs = num_corrs
#         self.batch_size = batch_size
#         self.num_channels = int(num_channels)
#         self.num_channel_pairs = self.num_channels * (self.num_channels + 1) // 2
#         self.input_shape = (self.batch_size, self.num_channel_pairs * self.num_corrs)
        

#         self.transformer = ShiftedWindowTransformerRegressor(
#             input_channels=1,
#             embed_dim=self.embed_dim,
#             max_length=self.num_channel_pairs * self.num_corrs,
#             inner_embed_dim=inner_embed_dim,
#             depth=depth,
#             num_heads=num_heads,
#             window_size=window_size,
#             mlp_ratio=mlp_ratio,
#             dropout=dropout,
#             attention_dropout=attention_dropout,
#         )

#         self.correlation_batch_norm = InputBatchNorm(self.num_corrs, self.num_channel_pairs)

#         self.scaler = None
#         if scaler == "asinh":
#             self.scaler = RunningMedianAsinh(self.num_channel_pairs)



#     def forward(self, inputs: torch.Tensor) -> torch.Tensor:
#         """
#         """
              
#         if self.scaler is not None:
#             inputs = self.scaler(inputs)

#         inputs_normalized = self.correlation_batch_norm(inputs)
#         inputs_flat = inputs_normalized.reshape(inputs_normalized.shape[0], -1, 1)
    
#         return self.transformer(inputs_flat)








# class ShiftedWindowTransformerCorrNetwork(nn.Module):
#     """Encode part-sky maps by applying a transformer to their correlations.

#     As in :class:`~.transformer_cls.ShiftedWindowTransformerClsNetwork`, inputs have shape
#     ``(batch, pixels, channels)``, and nestcorr computes every correlation.
#     The resulting correlation sequence is passed to a 
#     :class:`ShiftedWindowTransformerRegressor`, with one input feature per
#     correlation.
#     """

#     tag = "corr_transformer"

#     def __init__(
#         self,
#         *,
#         indices: list[int] | torch.Tensor,
#         nside: int,
#         nside_down: int,
#         num_channels: int,
#         spins: torch.Tensor,
#         embed_dim: int,
#         pairs_filename: str | None = None,
#         sub_batch_size: int = 16,
#         device: torch.device | str | None = None,
#         inner_embed_dim: int = 128,
#         depth: int = 6,
#         num_heads: int = 8,
#         window_size: int = 64,
#         mlp_ratio: float = 4.0,
#         dropout: float = 0.0,
#         attention_dropout: float = 0.0,
#         scaler: str = "none", # "none", "asinh"
#     ) -> None:
#         super().__init__()

#         self.embed_dim = int(embed_dim)
#         self.num_channels = int(num_channels)
#         if self.num_channels <= 0:
#             raise ValueError("num_channels must be positive.")

#         self.nside = nside
#         self.nside_down = nside_down
#         L = hp.nside2order(self.nside)
#         R = hp.nside2order(self.nside_down)

#         self.indices = indices
#         if len(spins) != self.num_channels:
#             raise ValueError("spins must have the same length as num_channels.")
#         self.spins = spins
#         self.complex_input = torch.any(self.spins == 2)
#         self.num_channel_pairs = self.num_channels * (self.num_channels + 1) // 2

#         self.correlator = NestcorrFastFootprint(
#             L=L,
#             spins=self.spins,
#             R_footprint=R,
#             matmul_precision="high",
#             footprint_indices=get_footprint_indices(self.indices, L, R),
#             symmetrize=True,
#             execution="fused",
#             pairs_filename=pairs_filename if pairs_filename is not None else get_pairs_filename(L),
#         ).to(device)
#         self.num_corrs = self.correlator.num_output_bins
        
#         self.transformer = ShiftedWindowTransformerRegressor(
#             input_channels=1,
#             embed_dim=self.embed_dim,
#             max_length=self.num_channel_pairs * self.num_corrs,
#             inner_embed_dim=inner_embed_dim,
#             depth=depth,
#             num_heads=num_heads,
#             window_size=window_size,
#             mlp_ratio=mlp_ratio,
#             dropout=dropout,
#             attention_dropout=attention_dropout,
#         )

#         self.correlation_batch_norm = InputBatchNorm(
#             self.num_corrs, self.num_channel_pairs
#         )

#         self.scaler = None
#         if scaler == "asinh":
#             self.scaler = RunningMedianAsinh(self.num_channel_pairs)

#         self.register_buffer(
#             "upper_triangular_idx",
#             torch.triu_indices(self.num_channels, self.num_channels),
#             persistent=False,
#         )


#     def forward(self, inputs) -> torch.Tensor:
#         """Return one transformer embedding for every set of input maps."""

#         maps, weights = inputs

#         print('maps.shape=' + str(maps.shape), flush=True)
#         print('weights.shape=' + str(weights.shape), flush=True)

#         # reshape for correlations
#         maps = torch.movedim(maps, -1, 1).contiguous()  # -> (batch_size, num_channels, num_pixels)
#         weights = torch.movedim(weights, -1, 1).contiguous()  # -> (batch_size, num_channels, num_pixels)

#         # main magic - calculate the correlations
#         correlations = self.correlator(maps, weights)
#         # empty or entirely masked bins have no measured correlation. Encode
#         # them as zero before scaling and updating normalization statistics.
#         correlations = torch.nan_to_num(correlations, nan=0.0, posinf=0.0, neginf=0.0)
#         correlations_unique = correlations[
#             :,
#             self.upper_triangular_idx[0],
#             self.upper_triangular_idx[1],
#             :,
#         ].transpose(1, 2)

#         if self.scaler is not None:
#             correlations_unique = self.scaler(correlations_unique)

#         correlations_normalized = self.correlation_batch_norm(correlations_unique)
#         correlations_flat = correlations_normalized.reshape(correlations_normalized.shape[0], -1, 1)
    
#         return self.transformer(correlations_flat)

# class CorrPrepper(nn.Module):

#     def __init__(
#         self, 
#         batch_size: int, 
#         num_channels: int, 
#         num_pixels: int,
#         weight_function: callable | None = None,
#         preprocess_function: callable | None = None,
#         complex_input: bool = False,
#         ):
        
#         super().__init__()


#         self.num_channels = int(num_channels)
#         if self.num_channels <= 0:
#             raise ValueError("num_channels must be positive.")

#         self.nside = nside
#         self.nside_down = nside_down
#         L = hp.nside2order(self.nside)
#         R = hp.nside2order(self.nside_down)

#         self.indices = indices
#         if len(spins) != self.num_channels:
#             raise ValueError("spins must have the same length as num_channels.")
#         self.spins = spins
#         self.complex_input = torch.any(self.spins == 2)
#         self.num_channel_pairs = self.num_channels * (self.num_channels + 1) // 2

#         self.correlator = NestcorrFastFootprint(
#             L=L,
#             spins=self.spins,
#             R_footprint=R,
#             matmul_precision="high",
#             footprint_indices=get_footprint_indices(self.indices, L, R),
#             symmetrize=True,
#             execution="fused",
#             pairs_filename=pairs_filename if pairs_filename is not None else get_pairs_filename(L),
#         ).to(device)
#         self.num_corrs = self.correlator.num_output_bins


#         self.batch_size = batch_size
#         self.num_channels = num_channels
#         self.num_pixels = num_pixels
#         self.input_shapes = [(batch_size, num_pixels),]*num_channels
#         self.output_shapes = (batch_size, num_pixels, num_channels)

#         self.weight_function = weight_function
#         self.preprocess_function = preprocess_function
#         self.complex_input = complex_input

#     def forward(self, inputs):

#         maps = inputs

#         for i, m in enumerate(maps):
#             print(f"ShiftedWindowTransformerCorrPrepper: maps[{i}].shape={m.shape} dtype={m.dtype}", flush=True)

#         # check the number of maps in the batch should be the same as the number of channels declared
#         if len(maps) != self.num_channels:
#             raise ValueError(
#                 f"Expected {self.num_channels} input channels, "
#                 f"got {len(maps)}."
#             )

#         # each channel map should have the same number of pixels
#         for i, m in enumerate(maps):
#             assert m.shape[1] == self.num_pixels, f"map {i} has {m.shape[1]} pixels, expected {self.num_pixels}"

#         # calculate wegiths used for correlations (list of tensors with shape (batch_size, num_pixels))
#         weights = self.weight_function(maps)

#         # convert the raw counts to density contrast, subtract the mean from shear/kappa maps
#         # maps is a list of tensors with shape (batch_size, num_pixels)
#         maps = self.preprocess_function(maps)

#         # if we have a spin2 channels, use everything as complex numbers
#         if self.complex_input: # use scalar maps as complex numbers with real component (imag set to zero)
#             maps = torch.stack([m.to(torch.complex64) for m in maps], dim=-1)
#         else:
#             maps = torch.stack(maps, dim=-1) # stack scalar maps only
#         weights = torch.stack(weights, dim=-1) # stack scalar weights

#         outputs = [maps, weights]

#         return outputs

