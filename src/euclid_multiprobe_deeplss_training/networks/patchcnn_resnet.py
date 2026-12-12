"""Residual CNN on HEALPix *patches* laid out as 2D images, for multi-target regression.

The map encoders in this package all consume part-sky NEST HEALPix maps: a
channel list whose entries are ``(batch_size, num_pixels)`` tensors supported on
a shared set of NEST pixel ids (the ``indices`` passed to the constructor). This
network additionally assumes that those pixel ids are the union of complete
patches at the coarser resolution ``nside_down``: every patch holds all
``(nside / nside_down) ** 2`` descendants of one ``nside_down`` pixel.

The pipeline is:

1. **Patch -> image.** Every ``nside_down`` patch is laid out as a flat
   ``patch_size x patch_size`` image, ``patch_size = nside / nside_down``. The
   cell of a pixel is its position inside the face grid of the patch, exactly as
   returned by :func:`healpy.pixelfunc.pix2xyf` once the patch origin is
   subtracted (row ``y``, column ``x``, the same convention as
   :mod:`...networks.healpix_transformer_plain`). One batch then becomes
   ``num_patches`` independent images,
   ``(batch_size, num_patches, patch_size, patch_size, num_channels)``.

2. **Residual CNN.** The ``num_patches`` axis is treated as independent: the CNN
   folds it into the batch dimension while it runs and restores it afterwards,
   so a stack of residual ``3x3`` convolutions encodes every image without any
   information exchange between patches. Group normalisation keeps the
   normalisation per patch/sample, so the patches never share statistics through
   the network either.

3. **Per-target read-out.** A final ``1x1`` convolution produces ``num_targets``
   filter maps. Each filter is one regression target, and the embedding is its
   mean over *all* patches and *all* pixels, giving ``(batch_size, num_targets)``.

Because the network returns the targets themselves, ``predicts_targets`` is
``True`` and :func:`...networks.builder.build_loss` pairs it with the
parameter-free identity MSE head.
"""

from __future__ import annotations

import math

import healpy as hp
import numpy as np
import torch
from torch import Tensor, nn

from euclid_multiprobe_deeplss_training.utils import logger

from .base_network import BaseNetwork
from .common import RunningAvgStdScaler, stack_channels

LOGGER = logger.get_logger(__file__)


_ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


def build_patch_image_index(
    indices: list[int] | np.ndarray | Tensor,
    nside: int,
    nside_down: int,
) -> tuple[Tensor, int, int]:
    """Map the flat map ordering onto ``(patch, row, column)`` image cells.

    ``indices`` are the NEST pixel ids (at ``nside``) that the input maps are
    supported on. They must be the union of complete ``nside_down`` patches. The
    returned ``pixel_index`` is a ``(num_patches * patch_size**2,)`` long tensor
    whose ``m * patch_size**2 + row * patch_size + column`` entry is the position
    in ``indices`` of the pixel that belongs to that image cell. Indexing one
    stacked map with it turns the flat pixels into images.

    Returns ``(pixel_index, num_patches, patch_size)``.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1:
        raise ValueError(f"indices must be one-dimensional, got shape {indices.shape}.")

    level = hp.nside2order(nside) - hp.nside2order(nside_down)
    patch_size = 1 << max(level, 0)
    cells_per_patch = patch_size * patch_size

    # ``pix2xyf`` gives the face-grid coordinates of every pixel; the parent id
    # is the pixel id shifted down by the number of bits inside a patch.
    x, y, _face = hp.pix2xyf(int(nside), indices, nest=True)
    parent = indices // cells_per_patch
    patches, patch_of = np.unique(parent, return_inverse=True)
    num_patches = int(patches.size)

    # Local coordinates inside the patch: the high bits of x/y select the parent,
    # the low ``level`` bits are the position inside the patch.
    local_x = x - (x // patch_size) * patch_size
    local_y = y - (y // patch_size) * patch_size

    cells = patch_of * cells_per_patch + local_y * patch_size + local_x
    if np.unique(cells).size != indices.size:
        raise ValueError(
            "indices do not cover whole patches: several pixels map to the same "
            "patch image cell. Ensure every nside_down patch is complete."
        )

    pixel_index = np.full(num_patches * cells_per_patch, -1, dtype=np.int64)
    pixel_index[cells] = np.arange(indices.size)
    if np.any(pixel_index < 0):
        missing = int((pixel_index < 0).sum())
        raise ValueError(
            f"indices are missing {missing} pixels from complete nside_down "
            f"patches (expected {num_patches} patches of {cells_per_patch} pixels)."
        )

    return torch.from_numpy(pixel_index), num_patches, patch_size


def _group_norm(num_channels: int, max_groups: int = 8) -> nn.Module:
    """GroupNorm with as many groups as possible up to ``max_groups``.

    ``num_channels`` is not necessarily divisible by ``max_groups`` (channel
    widths double stage by stage), so the group count is their greatest common
    divisor. One group degenerates to a per-patch LayerNorm over channels and
    pixels, which is still independent across patches.
    """
    groups = math.gcd(int(num_channels), int(max_groups))
    return nn.GroupNorm(groups, int(num_channels))


class PatchToImages(nn.Module):
    """Gather a stacked map ``(batch, num_pixels, channels)`` into patch images.

    Output: ``(batch, num_patches, patch_size, patch_size, channels)``, i.e. the
    ``(batch_size, M, N, N, C)`` tensor of the design. The ``M`` axis is kept
    separate here and only folded into the batch dimension by the CNN, so nothing
    ever mixes patches.
    """

    def __init__(self, pixel_index: Tensor, num_patches: int, patch_size: int) -> None:
        super().__init__()
        self.num_patches = int(num_patches)
        self.patch_size = int(patch_size)
        # Derived from ``indices``, so it does not belong in checkpoints.
        self.register_buffer("pixel_index", pixel_index.to(torch.long), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"PatchToImages expects (batch, num_pixels, channels), got {tuple(x.shape)}."
            )
        batch_size, num_pixels, num_channels = x.shape
        if num_pixels != self.pixel_index.numel():
            raise ValueError(
                f"Expected {self.pixel_index.numel()} pixels, got {num_pixels}."
            )

        images = x.index_select(1, self.pixel_index)                        # (B, M*N*N, C)
        return images.reshape(
            batch_size, self.num_patches, self.patch_size, self.patch_size, num_channels
        )                                                                   # (B, M, N, N, C)

    def extra_repr(self) -> str:
        return f"num_patches={self.num_patches}, patch_size={self.patch_size}"


class PatchAveragePool(nn.Module):
    """Average the per-patch filter maps over all patches and pixels.

    Input: ``(batch, num_patches, num_targets, h, w)``. Output:
    ``(batch, num_targets)``, one value per target filter.
    """

    def __init__(self, num_patches: int) -> None:
        super().__init__()
        self.num_patches = int(num_patches)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5:
            raise ValueError(
                f"PatchAveragePool expects (batch, patches, targets, h, w), got {tuple(x.shape)}."
            )
        if x.shape[1] != self.num_patches:
            raise ValueError(
                f"Expected {self.num_patches} patches, got {x.shape[1]}."
            )
        return x.mean(dim=(1, 3, 4))

    def extra_repr(self) -> str:
        return f"num_patches={self.num_patches}"


class ResidualBlock(nn.Module):
    """Post-activation residual block of two ``3x3`` convolutions.

    A ``stride`` other than one (or a channel change) is absorbed into a
    ``1x1`` convolutional shortcut so the residual path keeps its shape.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        norm_groups: int = 8,
        activation: str = "gelu",
    ) -> None:
        super().__init__()

        act = _ACTIVATIONS[activation]

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = _group_norm(out_channels, norm_groups)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = _group_norm(out_channels, norm_groups)
        self.act = act()

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                _group_norm(out_channels, norm_groups),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        identity = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + identity)


class PatchResnetBackbone(nn.Module):
    """Stack of residual stages ending in a ``1x1`` convolution to ``out_channels``.

    Input/output keep the ``(batch, patches, ...)`` layout of the design:

        (batch, num_patches, patch_size, patch_size, in_channels)
            -> (batch * num_patches, in_channels, patch_size, patch_size)   # fold M in
            -> ... convolutions ...
            -> (batch, num_patches, out_channels, h, w)                     # unfold M

    Stage ``s`` runs at ``width * 2**s`` channels. Stages after the first halve
    the spatial size when ``downsample`` is set and the current size is at least
    four, so small patches (e.g. ``2x2``) are left at full resolution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_size: int,
        width: int = 64,
        num_stages: int = 3,
        blocks_per_stage: int = 2,
        downsample: bool = True,
        norm_groups: int = 8,
        activation: str = "gelu",
    ) -> None:
        super().__init__()

        if width < 1:
            raise ValueError("width must be positive.")
        if num_stages < 1:
            raise ValueError("num_stages must be at least 1.")
        if blocks_per_stage < 1:
            raise ValueError("blocks_per_stage must be at least 1.")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(_ACTIVATIONS)}, got {activation!r}.")

        act = _ACTIVATIONS[activation]

        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.out_channels = int(out_channels)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1, bias=False),
            _group_norm(width, norm_groups),
            act(),
        )

        stages: list[nn.Module] = []
        current_size = int(patch_size)
        for stage in range(num_stages):
            stage_channels = width * (2 ** stage)
            in_stage_channels = width if stage == 0 else width * (2 ** (stage - 1))
            stride = 2 if (downsample and stage > 0 and current_size >= 4) else 1
            if stride == 2:
                current_size = (current_size + 1) // 2

            blocks: list[nn.Module] = [
                ResidualBlock(
                    in_stage_channels,
                    stage_channels,
                    stride=stride,
                    norm_groups=norm_groups,
                    activation=activation,
                )
            ]
            blocks.extend(
                ResidualBlock(
                    stage_channels,
                    stage_channels,
                    norm_groups=norm_groups,
                    activation=activation,
                )
                for _ in range(blocks_per_stage - 1)
            )
            stages.append(nn.Sequential(*blocks))

        self.stages = nn.ModuleList(stages)
        self.final = nn.Conv2d(width * (2 ** (num_stages - 1)), out_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5:
            raise ValueError(
                f"PatchResnetBackbone expects (batch, patches, h, w, channels), got {tuple(x.shape)}."
            )
        batch_size, num_patches, in_height, in_width, channels = x.shape
        if channels != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {channels}."
            )

        images = x.reshape(batch_size * num_patches, channels, in_height, in_width)
        images = self.stem(images)
        for stage in self.stages:
            images = stage(images)
        images = self.final(images)                                         # (B*M, out, h, w)

        out_channels, out_h, out_w = images.shape[1], images.shape[2], images.shape[3]
        return images.reshape(batch_size, num_patches, out_channels, out_h, out_w)


########################################################################################
########################################################################################
##
## Main network class
##
########################################################################################
########################################################################################


class PatchCnnResnet(BaseNetwork):
    """Residual CNN over ``nside_down`` patches that predicts the targets directly.

    See the module docstring for the layout. ``indices`` must be the union of
    complete ``nside_down`` patches of NEST pixels at ``nside``. The constructor
    accepts either ``spins`` (one entry per input map, spin-0 and spin-2 only) or
    an explicit ``num_channels``; spin-2 maps contribute a real and an imaginary
    channel, as in the other map encoders.

    The forward pass returns ``(batch_size, num_targets)``, so ``build_loss``
    wraps this encoder with the parameter-free identity MSE head.
    """

    predicts_targets = True
    tag = "patchcnn_resnet"

    def __init__(
        self,
        *,
        batch_size: int,
        indices: list[int] | np.ndarray | Tensor,
        nside: int,
        nside_down: int,
        num_targets: int,
        spins: list[int] | np.ndarray | Tensor | None = None,
        num_channels: int | None = None,
        num_input_maps: int | None = None,
        num_pixels: int | None = None,
        width: int = 64,
        num_stages: int = 3,
        blocks_per_stage: int = 2,
        downsample: bool = True,
        scaler: bool = True,
        scaler_per_sample: bool = True,
        norm_groups: int = 8,
        activation: str = "gelu",
    ) -> None:
        super().__init__()

        if indices is None:
            raise ValueError("indices (the NEST pixel ids of the input maps) are required.")
        if batch_size is None:
            raise ValueError("batch_size is required for patchcnn_resnet.")
        if num_targets is None or int(num_targets) < 1:
            raise ValueError("num_targets must be a positive integer.")

        nside = int(nside)
        nside_down = int(nside_down)
        if not (hp.isnsideok(nside, nest=True) and hp.isnsideok(nside_down, nest=True)):
            raise ValueError(f"nside={nside} and nside_down={nside_down} must be valid HEALPix resolutions.")
        if nside <= nside_down:
            raise ValueError(f"nside ({nside}) must be greater than nside_down ({nside_down}).")
        if nside % nside_down != 0:
            raise ValueError(f"nside ({nside}) must be a multiple of nside_down ({nside_down}).")

        self.batch_size = int(batch_size)
        self.nside = nside
        self.nside_down = nside_down
        self.num_targets = int(num_targets)
        self.embed_dim = int(num_targets)

        # The network predicts the targets directly, so the batch is one channel
        # list per input map. Each spin-2 map becomes a real/imaginary pair.
        if spins is not None:
            spins_tensor = torch.as_tensor(spins).cpu().long().reshape(-1)
            if not bool(torch.all((spins_tensor == 0) | (spins_tensor == 2))):
                raise ValueError(
                    f"Only spin-0 and spin-2 maps are supported, got spins={spins_tensor.tolist()}."
                )
            num_channels_from_spins = int((spins_tensor == 0).sum()) + 2 * int((spins_tensor == 2).sum())
            if num_channels is not None and int(num_channels) != num_channels_from_spins:
                raise ValueError(
                    f"num_channels={num_channels} contradicts spins={spins_tensor.tolist()} "
                    f"({num_channels_from_spins} channels)."
                )
            self.num_channels = num_channels_from_spins
            self.num_input_maps = int(spins_tensor.numel())
        else:
            if num_channels is None:
                if num_input_maps is None:
                    raise ValueError("Provide either spins, num_channels or num_input_maps for patchcnn_resnet.")
                num_channels = int(num_input_maps)
            self.num_channels = int(num_channels)
            self.num_input_maps = int(num_input_maps) if num_input_maps is not None else int(num_channels)
            spins_tensor = torch.zeros(self.num_channels, dtype=torch.long)
        self.spins = spins_tensor

        if self.num_channels < 1:
            raise ValueError("num_channels must be positive.")

        # Patch layout: one image per nside_down patch, each patch_size x patch_size.
        pixel_index, num_patches, patch_size = build_patch_image_index(indices, nside, nside_down)
        self.num_pixels = int(pixel_index.numel())
        if num_pixels is not None and int(num_pixels) != self.num_pixels:
            raise ValueError(
                f"num_pixels={num_pixels} does not match the {self.num_pixels} pixels "
                "covered by the supplied indices."
            )
        self.num_patches = int(num_patches)
        self.patch_size = int(patch_size)

        #
        # module stack
        #

        self.scaler: nn.Module = (
            RunningAvgStdScaler(
                num_channels=self.num_channels,
                per_sample=scaler_per_sample,
                name="scaler_patchcnn_resnet",
            )
            if scaler
            else nn.Identity()
        )
        self.patcher = PatchToImages(pixel_index, self.num_patches, self.patch_size)
        self.backbone = PatchResnetBackbone(
            in_channels=self.num_channels,
            out_channels=self.num_targets,
            patch_size=self.patch_size,
            width=width,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
            downsample=downsample,
            norm_groups=norm_groups,
            activation=activation,
        )
        self.pooler = PatchAveragePool(self.num_patches)

        self.set_trainable_sequence(
            nn.Sequential(
                self.scaler,
                self.patcher,
                self.backbone,
                self.pooler,
            ),
            (self.batch_size, self.num_pixels, self.num_channels),
        )

        LOGGER.info(
            f"created PatchCnnResnet with nside={self.nside} nside_down={self.nside_down} "
            f"num_patches={self.num_patches} patch_size={self.patch_size} "
            f"num_pixels={self.num_pixels} num_channels={self.num_channels} "
            f"num_targets={self.num_targets} width={width} num_stages={num_stages} "
            f"blocks_per_stage={blocks_per_stage} downsample={downsample}"
        )
        LOGGER.debug(f" -- input shape {self.trainable_input_shape}")
        LOGGER.debug(f" -- spins={self.spins}")

    def forward(self, inputs, weights=None) -> Tensor:
        """Predict ``(batch_size, num_targets)`` targets from the unweighted maps.

        ``inputs`` is a channel list of ``(batch_size, num_pixels)`` tensors;
        ``weights`` is accepted for the shared interface but ignored, like the
        other map encoders.
        """
        if len(inputs) != self.num_input_maps:
            raise ValueError(
                f"Expected {self.num_input_maps} input maps, got {len(inputs)}."
            )
        for i, x in enumerate(inputs):
            if x.shape[-1] != self.num_pixels:
                raise ValueError(
                    f"Map {i} has {x.shape[-1]} pixels, expected {self.num_pixels}."
                )
            if x.shape[0] != self.batch_size:
                raise ValueError(
                    f"Map {i} has batch size {x.shape[0]}, expected {self.batch_size}."
                )

        maps = stack_channels(inputs)                                       # (B, num_pixels, C)
        return self.trainable_sequence(maps)
