from .nested_transfomer import MLP, NestedHierarchicalLocalWindowTransformer
from .common import RunningAvgStdScaler
import math
import healpy as hp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from euclid_multiprobe_deeplss_training.utils import logger
LOGGER = logger.get_logger(__file__)


class FlatToNested(nn.Module):
    def __init__(self, nested_shape):
        super().__init__()
        self.nested_shape = nested_shape

    def forward(self, x):
        # dimensions: (batch_size, num_channels, num_top_level_tokens, *nested_shape)
        return x.movedim(2, 1).contiguous().reshape(x.shape[0], *self.nested_shape)

class HealpixNestedHierarchicalLocalWindowTransformer(nn.Module):

    def __init__(self, batch_size, spins, num_pixels, nside, nside_down, num_input_maps, **kwargs):

        super().__init__()

        assert nside>nside_down, "nside must be greater than nside_down"

        self.batch_size = batch_size
        self.spins = spins
        self.nside = nside
        self.nside_down = nside_down
        self.num_pixels = num_pixels
        self.num_input_maps = num_input_maps
        self.num_scalar_maps = int(torch.sum(torch.where(spins==0, 1, 0)))
        self.num_complex_maps = int(torch.sum(torch.where(spins==2, 1, 0)))
        self.num_channels = int(self.num_scalar_maps + 2*self.num_complex_maps)
        self.num_nested_levels =  hp.nside2order(nside) - hp.nside2order(nside_down)
       
        # get the number of top-level healpix pixels present in the map, at nside_down
        num_pixels_per_top_level_token = hp.nside2npix(nside) // hp.nside2npix(nside_down)
        assert self.num_pixels % num_pixels_per_top_level_token ==0, f"Cannot split {num_pixels} pixels into {num_pixels_per_top_level_token} top-level tokens"
        num_top_level_tokens = num_pixels // num_pixels_per_top_level_token
        
        # get the number of nested levels of each top-level pixel
        nested_shape = (4,) * self.num_nested_levels
        self.nested_shape = (self.num_channels, num_top_level_tokens, *nested_shape)

        # nn modules
        self.transformer = NestedHierarchicalLocalWindowTransformer(num_nested_levels=self.num_nested_levels, in_channels=self.num_channels, **kwargs)
        self.scaler = RunningAvgStdScaler(num_channels=self.num_channels, per_sample=True, name="scaler_healpix_transformer")
        self.nester = FlatToNested(nested_shape=self.nested_shape)

        self.embed_dim = self.transformer.embed_dim
        self.trainable_sequence = nn.Sequential(
            self.scaler,
            self.nester,
            self.transformer,
        )
        self.trainable_input_shape = (self.batch_size, self.num_pixels, self.num_channels)

        LOGGER.debug(f"created HealpixNestedHierarchicalLocalWindowTransformer with nside={nside} nside_down={nside_down} num_pixels={num_pixels}")
        LOGGER.debug(f" -- spins={spins}")
        LOGGER.debug(f" -- num_input_maps={self.num_input_maps}")
        LOGGER.debug(f" -- num_channels={self.num_channels}")
        LOGGER.debug(f" -- num_nested_levels={self.num_nested_levels}")
        LOGGER.debug(f" -- nested_shape={self.nested_shape}")
        
    def forward(self, x, w=None):
        """Encode the unweighted maps; ``w`` is accepted for the shared interface."""

        # x is a list of channel tensors with shape (batch_size, num_pixels), they can have scalars or complex data types
        x_stacked = []
        for i, x_i in enumerate(x):
            if x_i.is_complex(): # convert complex tensors to real,imag channels if needed
                x_stacked.append(x_i.real)
                x_stacked.append(x_i.imag)
            else: # stack scalar tensors
                x_stacked.append(x_i)
        # dimensions: (batch_size, num_pixels, num_channels)
        x_stacked = torch.stack(x_stacked, dim=-1)

        return self.trainable_sequence(x_stacked)


#
# Plain (merge-free) vision transformer
#

# Every token embeds one 64-pixel NEST window: the 4**3 descendants of one pixel at nside / 8.
TOKEN_PIXELS = 64


def stack_channels(x):
    """Stack a list of (batch_size, num_pixels) maps into (batch_size, num_pixels, num_channels).

    Complex (spin-2) maps contribute their real and imaginary parts as two channels.
    """
    channels = []
    for x_i in x:
        if x_i.is_complex():
            channels.append(x_i.real)
            channels.append(x_i.imag)
        else:
            channels.append(x_i)
    return torch.stack(channels, dim=-1)


def nested_windows_to_patches(x):
    """Reshape (B, P, C) maps into (B * P / 64, C, 8, 8) image patches, one per 64-pixel NEST window.

    Inside a window the NEST index is a Morton (Z-order) code: each of its three base-4 digits holds one
    y bit and one x bit of the HEALPix face coordinates, most significant digit first. Regrouping the bits
    as (y2, y1, y0) and (x2, x1, x0) gives the 8x8 patch of the face grid (rows y, columns x).
    """
    batch_size, num_pixels, num_channels = x.shape
    x = x.reshape(batch_size, num_pixels // TOKEN_PIXELS, 2, 2, 2, 2, 2, 2, num_channels)   # (B, T, y2, x2, y1, x1, y0, x0, C)
    x = x.permute(0, 1, 8, 2, 4, 6, 3, 5, 7)                                                # (B, T, C, y2, y1, y0, x2, x1, x0)
    return x.reshape(-1, num_channels, 8, 8)


class NestedWindowConvStem(nn.Module):
    """Embed every 64-pixel NEST window as one token with a small CNN.

        (B, P, C) -> (B * T, C, 8, 8) -> 8x8 -> 4x4 -> 2x2 -> 1x1 -> (B, T, dim),   T = P / 64

    Convolutions are zero-padded at the window edges, so windows do not exchange information here.
    """

    def __init__(self, in_channels, dim, stem_channels=64):
        super().__init__()
        c = stem_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, c, kernel_size=3, padding=1),            # 8x8
            nn.GELU(),
            nn.Conv2d(c, 2 * c, kernel_size=3, stride=2, padding=1),        # 4x4
            nn.GELU(),
            nn.Conv2d(2 * c, 4 * c, kernel_size=3, stride=2, padding=1),    # 2x2
            nn.GELU(),
            nn.Conv2d(4 * c, dim, kernel_size=2),                           # 1x1
        )

    def forward(self, x):
        batch_size, num_pixels, _ = x.shape
        tokens = self.net(nested_windows_to_patches(x))                     # (B * T, dim, 1, 1)
        return tokens.reshape(batch_size, num_pixels // TOKEN_PIXELS, -1)


class BiasedSelfAttention(nn.Module):
    """Multi-head self-attention with an additive attention bias broadcastable to (B, heads, T, T)."""

    def __init__(self, dim, num_heads):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, bias):
        batch_size, num_tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch_size, num_tokens, 3, self.num_heads, dim // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)                                # each (B, heads, T, head_dim)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        return self.proj(x.transpose(1, 2).reshape(batch_size, num_tokens, dim))


class BiasedTransformerBlock(nn.Module):
    """Pre-norm transformer block whose self-attention takes an additive bias."""

    def __init__(self, dim, num_heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = BiasedSelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)

    def forward(self, x, bias):
        x = x + self.attn(self.norm1(x), bias)
        return x + self.mlp(self.norm2(x))


class AngularBiasTransformer(nn.Module):
    """Transformer blocks over a fixed set of tokens, with an attention bias from their angular separation.

    Head h adds -separation_ij / length_scale_h to the attention logit between tokens i and j. Like the ALiBi
    slopes, the length scales are fixed: log-spaced between length_scales_deg[0] and length_scales_deg[1], so the
    first heads attend locally and the last ones almost globally. The bias depends on distance only, so the
    model has no absolute positions.

        separation: (T, T) angular separation of the token centres in radians
    """

    def __init__(self, dim, depth, num_heads, mlp_ratio, separation, length_scales_deg=(1.0, 30.0)):
        super().__init__()
        low, high = length_scales_deg
        if not 0 < low <= high:
            raise ValueError(f"length_scales_deg must satisfy 0 < low <= high, got {length_scales_deg}")
        length_scales = torch.logspace(math.log10(low), math.log10(high), num_heads, dtype=torch.float64)

        # both follow from the footprint and the constructor arguments, so they are not stored in checkpoints
        self.register_buffer("separation", separation, persistent=False)                                 # (T, T)
        self.register_buffer("inverse_length_scales", 1.0 / torch.deg2rad(length_scales).float(), persistent=False)  # (heads,)
        self.blocks = nn.ModuleList([BiasedTransformerBlock(dim, num_heads, mlp_ratio) for _ in range(depth)])

    def attention_bias(self):
        return -self.inverse_length_scales[None, :, None, None] * self.separation                        # (1, heads, T, T)

    def forward(self, x):
        bias = self.attention_bias()                                        # computed once, shared by all blocks
        for block in self.blocks:
            x = block(x, bias)
        return x


class TargetQueryDecoderHead(nn.Module):
    """One learned query per regression target, read out like a single DETR decoder layer.

        memory (B, T, dim) -> predictions (B, num_targets)

    1. cross-attention from the queries to the tokens. Queries and keys are layer-normalised; the values are
       not, and neither are the tokens before the head, so the token amplitudes reach the pooled vectors
    2. self-attention among the target queries. It comes after the cross-attention so that it mixes
       input-dependent states: in a single layer, DETR's self-attention-first order would only mix the
       constant learned queries
    3. MLP, then one scalar readout per target, without a final norm for the same reason as in 1
    """

    def __init__(self, dim, num_targets, num_heads, mlp_ratio=4):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(1, num_targets, dim))
        nn.init.trunc_normal_(self.queries, std=0.02)

        self.query_norm = nn.LayerNorm(dim)
        self.key_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.self_attention_norm = nn.LayerNorm(dim)
        self.self_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)

        # one Linear(dim, 1) per target, evaluated in one einsum
        self.output_weight = nn.Parameter(torch.empty(num_targets, dim))
        nn.init.trunc_normal_(self.output_weight, std=0.02)
        self.output_bias = nn.Parameter(torch.zeros(num_targets))

    def forward(self, memory):
        queries = self.queries.expand(memory.shape[0], -1, -1)

        attended, _ = self.cross_attention(self.query_norm(queries), self.key_norm(memory), memory, need_weights=False)
        queries = queries + attended

        normed = self.self_attention_norm(queries)
        attended, _ = self.self_attention(normed, normed, normed, need_weights=False)
        queries = queries + attended

        queries = queries + self.mlp(self.mlp_norm(queries))
        return torch.einsum("btd,td->bt", queries, self.output_weight) + self.output_bias


class HealpixVisionTransformer(nn.Module):
    """Plain (merge-free) vision transformer on a NEST HEALPix footprint that predicts the targets directly.

    1. scaler: per-channel running standardisation, as in the nested transformer
    2. stem: a small CNN turns every 64-pixel NEST window (8x8 pixels, one pixel at nside / 8) into one token
    3. transformer: `depth` pre-norm blocks at a constant token count with residual connections; attention gets
       a per-head bias from the angular separation of the token centres, computed once here
    4. head: one learned query per target with cross-attention, query self-attention and an MLP

    All tokens take part in attention, including those of masked windows (no coverage awareness yet).
    ``indices`` are the NEST pixel ids of the input maps at ``nside``. They must form complete 64-pixel windows,
    each in ascending order, which holds for footprints padded to whole pixels at nside / 8 or coarser.
    The output has shape (batch_size, num_targets), so ``build_loss`` pairs this encoder with the identity
    MSE head.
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
        stem_channels=64,
        length_scales_deg=(1.0, 30.0),
    ):
        super().__init__()

        spins = torch.as_tensor(spins).cpu()
        if not bool(torch.all((spins == 0) | (spins == 2))):
            raise ValueError(f"Only spin-0 and spin-2 maps are supported, got spins={spins.tolist()}")
        if nside < 8 or not hp.isnsideok(nside, nest=True):
            raise ValueError(f"nside must be a power of two of at least 8, got {nside}")
        if indices is None:
            raise ValueError("indices (the NEST pixel ids of the input maps) are required")
        indices = np.asarray(indices, dtype=np.int64)
        if indices.shape != (num_pixels,) or num_pixels % TOKEN_PIXELS != 0:
            raise ValueError(f"Expected {num_pixels} pixel indices forming 64-pixel windows, got shape {indices.shape}")

        # tokens are the pixels at nside / 8 whose 64 descendants are listed contiguously and in order
        windows = indices.reshape(-1, TOKEN_PIXELS)
        token_ids = windows[:, 0] // TOKEN_PIXELS
        if not np.array_equal(windows, token_ids[:, None] * TOKEN_PIXELS + np.arange(TOKEN_PIXELS)):
            raise ValueError("indices must list complete 64-pixel NEST windows, each in ascending order")

        self.batch_size = batch_size
        self.nside = nside
        self.num_pixels = num_pixels
        self.num_channels = int((spins == 0).sum() + 2 * (spins == 2).sum())
        self.num_tokens = len(token_ids)
        self.token_ids = token_ids
        self.embed_dim = num_targets

        # angular separation of the token centres, computed once and reused by every forward pass
        centres = np.stack(hp.pix2vec(nside // 8, token_ids, nest=True), axis=-1)                        # (T, 3)
        separation = np.arccos(np.clip(centres @ centres.T, -1.0, 1.0))
        np.fill_diagonal(separation, 0.0)

        self.scaler = RunningAvgStdScaler(num_channels=self.num_channels, per_sample=True, name="scaler_healpix_vit")
        self.stem = NestedWindowConvStem(self.num_channels, dim, stem_channels)
        self.transformer = AngularBiasTransformer(
            dim, depth, num_heads, mlp_ratio, torch.from_numpy(separation).float(), length_scales_deg
        )
        self.head = TargetQueryDecoderHead(dim, num_targets, num_heads, mlp_ratio)

        self.trainable_sequence = nn.Sequential(
            self.scaler,
            self.stem,
            self.transformer,
            self.head,
        )
        self.trainable_input_shape = (self.batch_size, self.num_pixels, self.num_channels)

        LOGGER.info(
            f"created HealpixVisionTransformer with nside={nside} num_pixels={num_pixels} num_tokens={self.num_tokens} "
            f"num_channels={self.num_channels} dim={dim} depth={depth} num_heads={num_heads} num_targets={num_targets} "
            f"length_scales_deg={tuple(length_scales_deg)}"
        )

    def forward(self, x, w=None):
        """Predict the targets from the unweighted maps; ``w`` is accepted for the shared interface."""
        return self.trainable_sequence(stack_channels(x))
