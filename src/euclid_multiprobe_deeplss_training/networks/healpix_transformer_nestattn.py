import healpy as hp
import numpy as np
import torch
import torch.nn as nn
from nestattn import NestAttn

from euclid_multiprobe_deeplss_training.utils import logger

from .base_network import BaseNetwork
from .common import RunningAvgStdScaler
from .healpix_transformer_plain import TargetQueryDecoderHead, stack_channels

LOGGER = logger.get_logger(__file__)

#
# NestAttn (multi-resolution pair attention) transformer
#


class _ChannelsFirst(nn.Module):
    """Convert (B, P, C) stacked maps into (B, C, P) maps expected by NestAttn."""

    def forward(self, x):
        return x.transpose(1, 2).contiguous()


class _NestAttnTokenEncoder(NestAttn):
    """NestAttn encoder that returns its multi-resolution token sequence by default.

    Tokenization is part of NestAttn itself: finest level tokens are single pixels and every coarser
    level pools 2x2 NEST children, so tokens exist at all resolution levels without a convolutional
    stem. Attention runs on the precomputed pair graph of accepted token pairs.
    """

    def forward(self, x, return_tokens=True):
        return super().forward(x, return_tokens=return_tokens)


########################################################################################
########################################################################################
##
##
## Main network class
##
##
########################################################################################
########################################################################################

class HealpixNestattnTransformer(BaseNetwork):
    """Multi-resolution nestattn transformer on a NEST HEALPix footprint that predicts targets directly.

    1. scaler: per-channel running standardisation, as in the plain transformer
    2. encoder: NestAttn tokenises single pixels and pooled patches at every NEST resolution level and
       applies sparse pair attention over the selected interaction pairs (no convolutional stem)
    3. head: one learned query per target with cross-attention to the multi-resolution token sequence,
       query self-attention and an MLP

    ``indices`` are the NEST pixel ids of the input maps at ``nside``. They may describe a part-sphere
    footprint but must be sorted in ascending NEST order (the order NestAttn uses for compact support
    maps). The output has shape (batch_size, num_targets), so ``build_loss`` pairs this encoder with the
    identity MSE head.
    """

    predicts_targets = True

    def __init__(
        self,
        batch_size,
        spins,
        num_pixels,
        nside,
        indices,
        num_targets,
        dim=256,
        depth=12,
        num_heads=8,
        mlp_ratio=4,
        nd=1,
        dropout=0.0,
        attn_dropout=0.0,
        pair_chunk_size=2048,
        norm_type="layer",  # "layer", "none", "rms" (applies to the target-query head)
        device=None,
    ):
        super().__init__()

        spins = torch.as_tensor(spins).cpu()
        if not bool(torch.all((spins == 0) | (spins == 2))):
            raise ValueError(f"Only spin-0 and spin-2 maps are supported, got spins={spins.tolist()}")
        if nside < 2 or not hp.isnsideok(nside, nest=True):
            raise ValueError(f"nside must be a power of two of at least 2, got {nside}")

        full_sky_pixels = 12 * nside * nside
        if indices is None:
            if num_pixels != full_sky_pixels:
                raise ValueError(
                    f"indices=None requires num_pixels={full_sky_pixels} for full-sky maps, got {num_pixels}"
                )
            support_pixels = None
        else:
            indices = np.asarray(indices, dtype=np.int64)
            if indices.ndim != 1 or indices.size != num_pixels or indices.size == 0:
                raise ValueError(f"Expected {num_pixels} pixel indices, got shape {indices.shape}")
            if np.any(indices < 0) or np.any(indices >= full_sky_pixels):
                raise ValueError(f"indices must lie in [0, {full_sky_pixels})")
            if indices.size > 1 and not np.all(np.diff(indices) > 0):
                raise ValueError("indices must be sorted in ascending NEST order without duplicates")
            support_pixels = indices

        # constants
        self.batch_size = batch_size
        self.nside = nside
        self.num_pixels = num_pixels
        self.spins = spins
        self.indices = support_pixels
        self.num_channels = int((spins == 0).sum() + 2 * (spins == 2).sum())
        self.nd = nd
        self.embed_dim = num_targets
        self.norm_type = norm_type

        # components
        self.scaler = RunningAvgStdScaler(num_channels=self.num_channels, per_sample=True, name="scaler_healpix_nestattn")
        self.encoder = _NestAttnTokenEncoder(
            nside=nside,
            nd=nd,
            pixels=support_pixels,
            in_channels=self.num_channels,
            embed_dim=dim,
            num_heads=num_heads,
            num_layers=depth,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=attn_dropout,
            pair_chunk_size=pair_chunk_size,
        )
        self.num_tokens = self.encoder.num_tokens
        self.head = TargetQueryDecoderHead(dim, num_targets, num_heads, mlp_ratio, norm_type)

        # full network: (B, P, C) -> scaler -> channels first -> multi-level tokens -> target predictions
        self.set_trainable_sequence(
            nn.Sequential(
                self.scaler,
                _ChannelsFirst(),
                self.encoder,
                self.head,
            ),
            (self.batch_size, self.num_pixels, self.num_channels),
        )

        if device is not None:
            self.to(device)

        LOGGER.info(
            f"created HealpixNestattnTransformer with nside={nside} num_pixels={num_pixels} "
            f"num_tokens={self.num_tokens} num_pairs={self.encoder.num_pairs} nd={nd} "
            f"num_channels={self.num_channels} dim={dim} depth={depth} num_heads={num_heads} "
            f"num_targets={num_targets}"
        )

    def forward(self, x, w=None):
        """Predict the targets from the unweighted maps; ``w`` is accepted for the shared interface."""
        return self.trainable_sequence(stack_channels(x))
