from __future__ import annotations

import warnings

import healpy as hp
import torch
from incremental_pca_torch import IncrementalPCA
from nestcorr.nestcorr import NestcorrFastFootprint
from nestcorr.pairs import get_pairs_filename
from torch import Tensor, nn

from euclid_multiprobe_deeplss_training.utils import logger

from .base_network import BaseNetwork
from .common import RunningAvgStdScaler
from .corrs_transformer import get_footprint_indices

LOGGER = logger.get_logger(__file__)


from collections.abc import Sequence

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Fully-connected network for inputs of shape (batch_size, in_features).

    in_features  : number of input features (last dim of x)
    hidden_dims  : e.g. [] (linear model), [128], [256, 128, 64]
    out_features : e.g. 1 for regression, num_classes for logits
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: Sequence[int],
        out_features: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dims = list(hidden_dims)
        self.out_features = out_features

        dims = [in_features, *self.hidden_dims, out_features]

        layers: list[nn.Module] = []
        n_blocks = len(dims) - 1
        for i in range(n_blocks):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            is_last = i == n_blocks - 1
            if not is_last:
                layers.append(nn.ReLU())      # no activation on the output layer
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FlattenCorrelations(nn.Module):
    """Flatten the per-pair and per-separation axes of a correlation tensor.

    Input/output:
        (batch_size, num_channel_pairs, num_corrs) -> (batch_size, num_channel_pairs * num_corrs)
    """

    def forward(self, x: Tensor) -> Tensor:
        return x.reshape(x.shape[0], -1)


class RunningIncrementalPCA(nn.Module):
    """Non-trainable incremental PCA over a stream of flattened correlation vectors.

    This module wraps :class:`incremental_pca_torch.IncrementalPCA` so that it
    behaves like a regular ``nn.Module`` inside a sequential pipeline:

    * it holds **no trainable parameters** and no gradients ever flow through
      it (``forward`` runs under ``torch.no_grad`` and detaches its input);
    * the principal components are updated *incrementally*, one batch at a time,
      while ``self.training`` is ``True``;
    * in ``eval()`` the stored components are frozen and only used to project
      the input;
    * the fitted PCA state is mirrored into registered buffers, so it is saved
      and restored together with the rest of the model's ``state_dict``.

    The underlying implementation needs the very first ``partial_fit`` to see at
    least ``embed_dim`` samples to return ``embed_dim`` components. During a short
    warm-up the incoming batches are therefore buffered until that many samples
    have been collected; until then the module returns zeros of shape
    ``(batch_size, embed_dim)`` (it has not learned anything to project onto yet).

    Input/output:
        x: (batch_size, num_features)

    Output:
        (batch_size, embed_dim)
    """

    def __init__(
        self,
        *,
        num_features: int,
        embed_dim: int,
        batch_size: int = 128,
        device: torch.device | str | None = None,
        whiten: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()

        if num_features < 1:
            raise ValueError("num_features must be positive.")
        if embed_dim < 1:
            raise ValueError("embed_dim must be positive.")
        if embed_dim > num_features:
            raise ValueError(
                f"embed_dim={embed_dim} cannot exceed num_features={num_features}: "
                "PCA cannot return more coefficients than input features."
            )

        self.num_features = int(num_features)
        self.embed_dim = int(embed_dim)
        self.dtype = dtype

        device = "cpu" if device is None else device
        self._device = torch.device(device)

        # sklearn-compatible, GPU-capable incremental PCA. It is a plain object
        # (not an nn.Module) and therefore contributes no parameters.
        self.pca = IncrementalPCA(
            n_components=self.embed_dim,
            whiten=bool(whiten),
            batch_size=int(batch_size),
            device=str(device),
            dtype=dtype,
        )

        # Warm-up buffer, kept as a plain attribute on purpose: it is transient
        # and should not follow ``module.to(device)`` or enter the state_dict.
        self._pending = torch.empty(0, self.num_features, dtype=dtype)

        # Persistent mirror of the fitted PCA state. Registered as buffers so a
        # checkpoint round-trip resumes the running decomposition instead of
        # starting it from scratch.
        self.register_buffer("pca_components", torch.zeros(self.embed_dim, self.num_features, dtype=dtype))
        self.register_buffer("pca_mean", torch.zeros(self.num_features, dtype=dtype))
        self.register_buffer("pca_var", torch.zeros(self.num_features, dtype=dtype))
        self.register_buffer("pca_singular_values", torch.zeros(self.embed_dim, dtype=dtype))
        self.register_buffer("pca_n_samples_seen", torch.zeros((), dtype=torch.long))

    @property
    def is_fitted(self) -> bool:
        """Whether the PCA has enough statistics to project an input."""
        return self.pca.components_ is not None

    def _warmup_threshold(self) -> int:
        # The PCA needs at least ``embed_dim`` samples, and at least two to
        # compute an unbiased explained variance without dividing by zero.
        return max(self.embed_dim, 2)

    @torch.no_grad()
    def _partial_fit(self, x: Tensor) -> None:
        self.pca.partial_fit(x)
        self._sync_buffers_from_pca()

    @torch.no_grad()
    def _sync_buffers_from_pca(self) -> None:
        """Mirror the internal PCA state into the registered buffers."""
        if self.pca.components_ is None:
            return

        k = self.pca.components_.shape[0]
        self.pca_components.zero_()
        self.pca_components[:k].copy_(self.pca.components_.to(self.pca_components.device))
        self.pca_mean.copy_(self.pca.mean_.to(self.pca_mean.device))
        self.pca_var.copy_(self.pca.var_.to(self.pca_var.device))
        self.pca_singular_values.zero_()
        self.pca_singular_values[:k].copy_(self.pca.singular_values_.to(self.pca_singular_values.device))
        self.pca_n_samples_seen.fill_(int(self.pca.n_samples_seen_))

    @torch.no_grad()
    def _restore_pca_from_buffers(self) -> None:
        """Rebuild the internal PCA state from buffers after ``load_state_dict``."""
        if self.pca.components_ is not None:
            return
        if int(self.pca_n_samples_seen) == 0:
            return

        self.pca.n_components_ = int(self.pca_components.shape[0])
        self.pca.components_ = self.pca_components.clone()
        self.pca.mean_ = self.pca_mean.clone()
        self.pca.var_ = self.pca_var.clone()
        self.pca.singular_values_ = self.pca_singular_values.clone()
        self.pca.n_samples_seen_ = int(self.pca_n_samples_seen)

        n = max(int(self.pca_n_samples_seen), 2)
        self.pca.explained_variance_ = (self.pca.singular_values_**2) / (n - 1)
        total_var = self.pca.var_.sum() * n / (n - 1)
        self.pca.explained_variance_ratio_ = self.pca.explained_variance_ / total_var

    @torch.no_grad()
    def _project(self, x: Tensor) -> Tensor:
        # ``IncrementalPCA.transform`` returns CPU tensors; keep the wrapper
        # device-agnostic by moving the result back to the caller's device.
        x = x.to(self.dtype).to(self._device)
        return self.pca.transform(x)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.num_features:
            raise ValueError(
                f"Expected (batch_size, {self.num_features}), got {tuple(x.shape)}."
            )

        input_device = x.device
        input_dtype = x.dtype
        work = x.detach().to(self.dtype)

        self._restore_pca_from_buffers()

        if self.training:
            if self.is_fitted:
                # Project with the components learned so far, then update with
                # this batch. The update is deliberately detached from autograd.
                embeddings = self._project(work)
                self._partial_fit(work)
            else:
                # Warm-up: collect enough samples for the first decomposition.
                self._pending = torch.cat([self._pending, work.cpu()], dim=0)
                if self._pending.shape[0] >= self._warmup_threshold():
                    self._partial_fit(self._pending)
                    self._pending = torch.empty(0, self.num_features, dtype=self.dtype)
                    embeddings = self._project(work)
                else:
                    if LOGGER.isEnabledFor(logger.logging.DEBUG):
                        LOGGER.debug(
                            "RunningIncrementalPCA warm-up: %d/%d samples collected.",
                            self._pending.shape[0],
                            self._warmup_threshold(),
                        )
                    # embeddings = self._project(work)
                    embeddings = work.new_zeros(work.shape[0], self.embed_dim)
        elif self.is_fitted:
            embeddings = self._project(work)
        else:
            warnings.warn(
                "RunningIncrementalPCA is untrained; returning zero embeddings.",
                stacklevel=2,
            )
            embeddings = work.new_zeros(work.shape[0], self.embed_dim)

        return embeddings.to(device=input_device, dtype=input_dtype)

    def extra_repr(self) -> str:
        return (
            f"num_features={self.num_features}, embed_dim={self.embed_dim}, "
            f"whiten={self.pca.whiten}, fitted={self.is_fitted}"
        )

class ScalerPCA(nn.Module):
    """Scaler adapted to PCA coefficients.
    """
    def __init__(self, embed_dim: int) -> None:

        super().__init__()
        self.embed_dim = embed_dim
        self.base_scaler = RunningAvgStdScaler(num_channels=self.embed_dim, per_sample=False, name="scaler_corrs_pca")

    def forward(self, x: Tensor) -> Tensor:

        x_ = x.reshape(x.shape[0], 1, x.shape[1])
        x_ = self.base_scaler(x_)
        return x_.reshape(x.shape[0], x.shape[1])

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}"


########################################################################################
########################################################################################
##
##
## Main network class
##
##
########################################################################################
########################################################################################


class CorrsPCA(BaseNetwork):
    """Encode part-sky maps with a running PCA of their cross-correlations.

    This mirrors the sequential processing flow of
    :class:`~euclid_multiprobe_deeplss_training.networks.corrs_transformer.ShiftedWindowTransformerCorrNetwork`,
    but replaces the shifted-window transformer with an incremental PCA:

    1. Nestcorr computes every correlation from the supplied maps and weights.
    2. The unique channel pairs are selected and normalised by a running scaler.
    3. The flattened correlation vector is projected onto ``embed_dim``
       principal coefficients by a :class:`RunningIncrementalPCA`.

    The module has **no trainable parameters**: the PCA is not updated by
    gradients but by an online decomposition of the batches it sees while
    ``self.training`` is ``True``. Its output is meant to be consumed by an MSE
    regression head (see :class:`~euclid_multiprobe_deeplss_training.networks.mse_loss.MSEModel`)
    that learns the mapping from embeddings to the regression targets.
    """

    tag = "corr_pca"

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
        device: torch.device | str | None = None,
        weighted_correlations: bool = True,
        execution: str = "fused",
        pca_whiten: bool = False,
        pca_batch_size: int = 128,
        pca_dtype: torch.dtype = torch.float32,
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
            execution=execution,
            pairs_filename=pairs_filename if pairs_filename is not None else get_pairs_filename(L),
        ).to(device)
        self.num_corrs = self.correlator.num_output_bins

        self.register_buffer(
            "upper_triangular_idx",
            torch.triu_indices(self.num_channels, self.num_channels),
            persistent=False,
        )

        #
        # non-trainable part
        #

        # flattener
        self.flattener = FlattenCorrelations()

        # incremental PCA (no trainable parameters)
        self.pca = RunningIncrementalPCA(
            num_features=self.num_channel_pairs * self.num_corrs,
            embed_dim=self.embed_dim,
            batch_size=pca_batch_size,
            device=device,
            whiten=pca_whiten,
            dtype=pca_dtype,
        )

        # scale maps 
        self.scaler = RunningAvgStdScaler(num_channels=self.num_channel_pairs, per_sample=True, name="scaler_corrs_pca")
        self.scaler_pca = ScalerPCA(embed_dim=self.embed_dim)

        # add MLP 
        self.mlp = MLP(in_features=self.embed_dim, hidden_dims=[2*self.embed_dim, 2*self.embed_dim], out_features=self.embed_dim, dropout=0.0)

        # finalize the sequence exposed to the training pipeline. Despite the
        # name inherited from the transformer encoder, it holds no trainable
        # parameters: the scaler and PCA are updated by running statistics.
        self.set_trainable_sequence(
            nn.Sequential(
                self.scaler,
                self.flattener,
                self.pca,
                self.scaler_pca,
                self.mlp,
            ),
            (self.batch_size, self.num_corrs, self.num_channel_pairs),
        )

        # report
        LOGGER.debug(
            f"created CorrPCA with nside={self.nside} nside_down={self.nside_down} "
            f"indices={len(self.indices)} num_channels={self.num_channels}"
        )
        LOGGER.debug(f" -- input shape {self.trainable_input_shape}")
        LOGGER.debug(f" -- spins={self.spins}")
        LOGGER.debug(f" -- num_corrs={self.num_corrs} num_channel_pairs={self.num_channel_pairs}")
        LOGGER.debug(f" -- embed_dim={self.embed_dim} pca_whiten={pca_whiten}")

    def forward(self, maps, weights) -> Tensor:
        """Return one PCA embedding for every set of input maps."""
        
        if LOGGER.isEnabledFor(logger.logging.DEBUG):
            for i, m in enumerate(maps):
                LOGGER.debug(f"CorrPCA: maps[{i}].shape={m.shape} dtype={m.dtype}")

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

        # normalize, flatten and project onto the running PCA.
        return self.trainable_sequence(correlations_unique)
