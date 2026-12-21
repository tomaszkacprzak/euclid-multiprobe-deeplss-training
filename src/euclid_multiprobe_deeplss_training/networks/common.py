import math
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

# MAD of a standard normal is Phi^{-1}(3/4) = 0.67448975..., so
# 1.482602218505602 * MAD is a consistent estimator of sigma for Gaussian data.
GAUSSIAN_MAD_TO_STD = 1.482602218505602


import math
import warnings
from typing import Optional, Tuple

import torch
from torch import nn, Tensor



from euclid_multiprobe_deeplss_training.utils import logger
LOGGER = logger.get_logger(__file__)

# class RunningAvgStdScaler(nn.Module):
#     r"""Per-channel shift/scale using a running average and std.

#         y = (x - avg_c) / max(std_c, eps)          x: (B, N, C)

#     Per-batch statistics (per channel c):
#         avg_c = mean_{b,n} x[b, n, c]
#         std_c = sqrt(mean_{b,n} (x[b, n, c] - avg_c)^2)

#     With per_sample=True they are computed per sample over n and then
#     aggregated across b using arithmetic means.

#     Running statistics (buffers, no gradients, updated ONLY in training):
#         window=None -> exact cumulative average of the per-batch statistics
#         window=K    -> arithmetic mean over the last K per-batch statistics

#     In eval() the two buffers are frozen and only read.
#     """

#     def __init__(
#         self,
#         num_channels: int,
#         eps: float = 1e-6,
#         per_sample: bool = False,
#         window: Optional[int] = None,
#         name: str = "RunningAvgStdScaler",
#     ) -> None:
#         super().__init__()

#         if not isinstance(num_channels, int) or num_channels <= 0:
#             raise ValueError("num_channels must be a positive integer")
#         if not math.isfinite(eps) or eps <= 0:
#             raise ValueError("eps must be finite and positive")
#         if window is not None and (not isinstance(window, int) or window <= 0):
#             raise ValueError("window must be None or a positive integer")

#         self.num_channels = num_channels
#         self.eps = float(eps)
#         self.per_sample = bool(per_sample)
#         self.window = window
#         self.name = name

#         # Identity before the first training batch: avg = 0, std = 1.
#         self.register_buffer("running_avg", torch.zeros(num_channels))
#         self.register_buffer("running_std", torch.ones(num_channels))
#         self.register_buffer("num_batches_tracked", torch.zeros((), dtype=torch.long))

#         if window is not None:
#             self.register_buffer("avg_history", torch.zeros(window, num_channels))
#             self.register_buffer("std_history", torch.zeros(window, num_channels))

#     # ------------------------------------------------------------------ helpers
#     @staticmethod
#     def _to_work(x: Tensor) -> Tensor:
#         """Compute statistics in at least fp32 for numerical stability."""
#         return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x

#     @torch.no_grad()
#     def reset_running_stats(self) -> None:
#         self.running_avg.zero_()
#         self.running_std.fill_(1.0)
#         self.num_batches_tracked.zero_()

#         if self.window is not None:
#             self.avg_history.zero_()
#             self.std_history.zero_()

#     @torch.no_grad()
#     def _batch_stats(self, work: Tensor) -> Tuple[Tensor, Tensor]:
#         """Per-channel (avg, std) of this batch. work: (B, N, C)."""
#         if self.per_sample:
#             std, avg = torch.std_mean(
#                 work, dim=1, correction=0
#             )                                                           # (B, C)
#             return avg.mean(dim=0), std.mean(dim=0)                       # (C,)

#         flat = work.flatten(0, 1)                                        # (B*N, C)
#         std, avg = torch.std_mean(flat, dim=0, correction=0)              # (C,)
#         return avg, std

#     # -------------------------------------------------------- training-only update
#     @torch.no_grad()
#     def update_running_stats(self, x: Tensor) -> None:
#         """Refresh running avg/std from one batch. Only in training."""
#         assert self.training, "running stats are only modifiable in training mode"

#         batch_avg, batch_std = self._batch_stats(self._to_work(x))
#         batch_avg = batch_avg.to(self.running_avg.dtype)
#         batch_std = batch_std.to(self.running_std.dtype)

#         self.num_batches_tracked.add_(1)
#         t = int(self.num_batches_tracked)

#         if self.window is None:
#             # Exact cumulative average: r_t = r_{t-1} + (m_t - r_{t-1}) / t
#             self.running_avg.add_((batch_avg - self.running_avg) / t)
#             self.running_std.add_((batch_std - self.running_std) / t)
#         else:
#             k = self.window
#             slot = (t - 1) % k

#             self.avg_history[slot] = batch_avg
#             self.std_history[slot] = batch_std

#             n = min(t, k)

#             self.running_avg.copy_(self.avg_history[:n].mean(dim=0))
#             self.running_std.copy_(self.std_history[:n].mean(dim=0))

#     # ------------------------------------------------------------------- forward
#     def forward(self, x: Tensor) -> Tensor:
#         if x.ndim != 3 or x.shape[-1] != self.num_channels:
#             raise ValueError(
#                 f"Expected (B, N, {self.num_channels}), got {tuple(x.shape)}."
#             )
#         if not x.is_floating_point():
#             raise TypeError("x must be a floating-point tensor.")
#         if x.shape[0] == 0 or x.shape[1] == 0:
#             raise ValueError("Batch and pixel dimensions must be nonempty.")
#         if x.device != self.running_avg.device:
#             raise ValueError(
#                 "Move the module to x.device using module.to(x.device)."
#             )

#         work = self._to_work(x)

#         if self.training:
#             self.update_running_stats(x)
#         elif self.num_batches_tracked.item() == 0:
#             warnings.warn(
#                 "RunningAvgStdScaler is untrained; using its identity "
#                 "initialisation (avg 0, std 1).",
#                 stacklevel=2,
#             )

#         # In eval() these are read-only frozen buffers.
#         avg = self.running_avg.to(dtype=work.dtype)                      # (C,)
#         std = self.running_std.to(dtype=work.dtype)                      # (C,)
#         scale = std.clamp_min(self.eps)


#         if LOGGER.isEnabledFor(logger.logging.DEBUG):
#             LOGGER.debug(f"RunningAvgStdScaler {self.name} len(avg)={len(avg)} scale={avg}")
#             LOGGER.debug(f"RunningAvgStdScaler {self.name} len(scale)={len(scale)} scale={scale}")

#         return ((work - avg) / scale).to(dtype=x.dtype)

#     def extra_repr(self) -> str:
#         return (
#             f"num_channels={self.num_channels}, eps={self.eps}, "
#             f"per_sample={self.per_sample}, window={self.window}"
#         )




# class RunningMedMadScaler(nn.Module):
#     r"""Per-channel robust shift/scale using a running median and MAD.

#         y = (x - med_c) / max(mad_scale * mad_c, eps)          x: (B, N, C)

#     Per-batch statistics (per channel c):
#         med_c = median_{b,n} x[b, n, c]
#         mad_c = median_{b,n} |x[b, n, c] - med_c|
#     with per_sample=True they are computed per sample over n and then aggregated
#     across b with a median (a mean of medians is not robust).

#     Running statistics (buffers, no gradients, updated ONLY in training):
#         window=None -> exact cumulative average of the per-batch statistics
#         window=K    -> median over the last K per-batch statistics (a true
#                        running median: recovers from outlier batches)

#     In eval() the two buffers are frozen and only read.
#     """

#     def __init__(
#         self,
#         num_channels: int,
#         eps: float = 1e-6,
#         mad_scale: float = GAUSSIAN_MAD_TO_STD,
#         per_sample: bool = False,
#         window: Optional[int] = None,
#     ) -> None:
#         super().__init__()

#         if not isinstance(num_channels, int) or num_channels <= 0:
#             raise ValueError("num_channels must be a positive integer")
#         if not math.isfinite(eps) or eps <= 0:
#             raise ValueError("eps must be finite and positive")
#         if not math.isfinite(mad_scale) or mad_scale <= 0:
#             raise ValueError("mad_scale must be finite and positive")
#         if window is not None and (not isinstance(window, int) or window <= 0):
#             raise ValueError("window must be None or a positive integer")

#         self.num_channels = num_channels
#         self.eps = float(eps)
#         self.mad_scale = float(mad_scale)
#         self.per_sample = bool(per_sample)
#         self.window = window

#         # Identity before the first training batch: median 0 and the MAD a
#         # standardised Gaussian channel would have, so mad_scale * mad == 1.
#         self.register_buffer("running_med", torch.zeros(num_channels))
#         self.register_buffer("running_mad", torch.full((num_channels,), 1.0 / self.mad_scale))
#         self.register_buffer("num_batches_tracked", torch.zeros((), dtype=torch.long))

#         if window is not None:
#             self.register_buffer("med_history", torch.zeros(window, num_channels))
#             self.register_buffer("mad_history", torch.zeros(window, num_channels))

#     # ------------------------------------------------------------------ helpers
#     @staticmethod
#     def _to_work(x: Tensor) -> Tensor:
#         """Statistics in fp32 (median sorts values; half precision is far too coarse)."""
#         return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x

#     @torch.no_grad()
#     def reset_running_stats(self) -> None:
#         self.running_med.zero_()
#         self.running_mad.fill_(1.0 / self.mad_scale)
#         self.num_batches_tracked.zero_()
#         if self.window is not None:
#             self.med_history.zero_()
#             self.mad_history.zero_()

#     @torch.no_grad()
#     def _batch_stats(self, work: Tensor) -> Tuple[Tensor, Tensor]:
#         """Per-channel (median, MAD) of this batch. work: (B, N, C) in fp32/fp64."""
#         if self.per_sample:
#             med = work.median(dim=1).values                              # (B, C)
#             mad = (work - med.unsqueeze(1)).abs().median(dim=1).values   # (B, C)
#             return med.median(dim=0).values, mad.median(dim=0).values
#         flat = work.flatten(0, 1)                                        # (B*N, C)
#         med = flat.median(dim=0).values                                  # (C,)
#         mad = (flat - med).abs().median(dim=0).values                    # (C,)
#         return med, mad

#     # -------------------------------------------------------- training-only update
#     @torch.no_grad()
#     def update_running_stats(self, x: Tensor) -> None:
#         """Refresh running median/MAD from one batch. Never called outside training."""
#         assert self.training, "running stats are only modifiable in training mode"

#         batch_med, batch_mad = self._batch_stats(self._to_work(x))
#         batch_med = batch_med.to(self.running_med.dtype)
#         batch_mad = batch_mad.to(self.running_mad.dtype)

#         self.num_batches_tracked.add_(1)
#         t = int(self.num_batches_tracked)

#         if self.window is None:
#             # exact cumulative average:  r_t = r_{t-1} + (m_t - r_{t-1}) / t
#             self.running_med.add_((batch_med - self.running_med) / t)
#             self.running_mad.add_((batch_mad - self.running_mad) / t)
#         else:
#             k = self.window
#             slot = (t - 1) % k
#             self.med_history[slot] = batch_med
#             self.mad_history[slot] = batch_mad
#             n = min(t, k)
#             # torch.median returns the lower of the two middle values for even n,
#             # so prefer an odd window. Use torch.quantile(q=0.5) for the
#             # interpolated median instead.
#             self.running_med.copy_(self.med_history[:n].median(dim=0).values)
#             self.running_mad.copy_(self.mad_history[:n].median(dim=0).values)

#     # ------------------------------------------------------------------- forward
#     def forward(self, x: Tensor) -> Tensor:
#         if x.ndim != 3 or x.shape[-1] != self.num_channels:
#             raise ValueError(
#                 f"Expected (B, N, {self.num_channels}), got {tuple(x.shape)}."
#             )
#         if not x.is_floating_point():
#             raise TypeError("x must be a floating-point tensor.")
#         if x.shape[0] == 0 or x.shape[1] == 0:
#             raise ValueError("Batch and pixel dimensions must be nonempty.")
#         if x.device != self.running_med.device:
#             raise ValueError(
#                 "Move the module to x.device using module.to(x.device)."
#             )

#         work = self._to_work(x)

#         if self.training:                      # requirement 3: update only here
#             self.update_running_stats(x)
#         elif self.num_batches_tracked.item() == 0:
#             warnings.warn(
#                 "RunningMedMadScaler is untrained; using its identity "
#                 "initialisation (median 0, mad_scale * mad == 1).",
#                 stacklevel=2,
#             )

#         # requirement 4: in eval() these are read-only frozen buffers
#         median = self.running_med.to(dtype=work.dtype)                    # (C,)
#         scale = (self.mad_scale * self.running_mad.to(dtype=work.dtype))
#         scale = scale.clamp_min(self.eps)

#         return ((work - median) / scale).to(dtype=x.dtype)

#     def extra_repr(self) -> str:
#         return (
#             f"num_channels={self.num_channels}, eps={self.eps}, "
#             f"mad_scale={self.mad_scale}, per_sample={self.per_sample}, "
#             f"window={self.window}"
#         )



class RunningAvgStdScaler(nn.Module):
    r"""Per-channel shift/scale using a running average and std.

    Works for real and complex inputs of shape (B, N, C).

    Real input:
        y = (x - avg_c) / max(std_c, eps)
        avg_c = mean_{b,n} x[b, n, c]
        std_c = sqrt(mean_{b,n} (x[b, n, c] - avg_c)^2)

    Complex input:
        avg_real_c = mean_{b,n} Re(x[b, n, c])
        avg_imag_c = mean_{b,n} Im(x[b, n, c])
        avg_c = (avg_real_c + avg_imag_c) / 2          # single real scalar
        std_c = sqrt(mean_{b,n} (
            (Re(x[b, n, c]) - avg_real_c)^2 +
            (Im(x[b, n, c]) - avg_imag_c)^2
        ))
        y = ((Re(x) - avg_c) + i (Im(x) - avg_c)) / max(std_c, eps)

    Thus the same scalar mean avg_c is subtracted from both the real and
    imaginary parts, and the same real scale std_c is applied to both.

    With per_sample=True, stats are computed per sample over n and then
    averaged across b using arithmetic means.

    Running statistics (buffers, no gradients, updated ONLY in training):
        window=None -> exact cumulative average of the per-batch statistics
        window=K    -> arithmetic mean over the last K per-batch statistics

    In eval() the buffers are frozen and only read.
    """

    def __init__(
        self,
        num_channels: int,
        eps: float = 1e-6,
        per_sample: bool = False,
        window: Optional[int] = None,
        name: str = "RunningAvgStdScaler",
    ) -> None:
        super().__init__()

        if not isinstance(num_channels, int) or num_channels <= 0:
            raise ValueError("num_channels must be a positive integer")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        if window is not None and (not isinstance(window, int) or window <= 0):
            raise ValueError("window must be None or a positive integer")

        self.num_channels = num_channels
        self.eps = float(eps)
        self.per_sample = bool(per_sample)
        self.window = window
        self.name = name
        
        # Identity before the first training batch: avg = 0, std = 1.
        self.register_buffer("running_avg", torch.zeros(num_channels))
        self.register_buffer("running_std", torch.ones(num_channels))
        self.register_buffer("num_batches_tracked", torch.zeros((), dtype=torch.long))

        if window is not None:
            self.register_buffer("avg_history", torch.zeros(window, num_channels))
            self.register_buffer("std_history", torch.zeros(window, num_channels))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _to_work(x: Tensor) -> Tensor:
        """Compute statistics in at least fp32 for numerical stability."""
        if x.is_complex():
            # complex64/128 already have fp32/fp64 components.
            complex32 = getattr(torch, "complex32", None)
            if complex32 is not None and x.dtype == complex32:
                return x.to(torch.complex64)
            return x
        return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x

    @torch.no_grad()
    def reset_running_stats(self) -> None:
        self.running_avg.zero_()
        self.running_std.fill_(1.0)
        self.num_batches_tracked.zero_()

        if self.window is not None:
            self.avg_history.zero_()
            self.std_history.zero_()

    @torch.no_grad()
    def _batch_stats(self, work: Tensor) -> Tuple[Tensor, Tensor]:
        """Per-channel (avg, std) for this batch.

        work: (B, N, C). For complex input, avg is
        (mean(Re(x)) + mean(Im(x))) / 2 and std is the magnitude std around
        the separate real and imaginary means.
        """
        if work.is_complex():
            if self.per_sample:
                r = work.real
                im = work.imag

                avg_r = r.mean(dim=1)                         # (B, C)
                avg_i = im.mean(dim=1)                        # (B, C)

                dr = r - avg_r.unsqueeze(1)
                di = im - avg_i.unsqueeze(1)
                var = (dr.square() + di.square()).mean(dim=1)  # (B, C)
                std = var.sqrt()                               # (B, C)

                avg = 0.5 * (avg_r + avg_i)                    # (B, C)
                return avg.mean(dim=0), std.mean(dim=0)

            flat = work.flatten(0, 1)                          # (B*N, C)
            r, im = flat.real, flat.imag

            avg_r = r.mean(dim=0)                              # (C,)
            avg_i = im.mean(dim=0)                             # (C,)

            avg = 0.5 * (avg_r + avg_i)                        # (C,)

            dr = r - avg_r
            di = im - avg_i
            var = (dr.square() + di.square()).mean(dim=0)      # (C,)
            return avg, var.sqrt()

        if self.per_sample:
            std, avg = torch.std_mean(
                work, dim=1, correction=0
            )                                                  # (B, C)
            return avg.mean(dim=0), std.mean(dim=0)

        flat = work.flatten(0, 1)                              # (B*N, C)
        std, avg = torch.std_mean(
            flat, dim=0, correction=0
        )                                                      # (C,)
        return avg, std

    # -------------------------------------------------------- training-only update
    @torch.no_grad()
    def update_running_stats(self, x: Tensor) -> None:
        """Refresh running avg/std from one batch. Only in training."""
        assert self.training, "running stats are only modifiable in training mode"

        if x.device != self.running_avg.device:
            raise ValueError(
                "Move the module to x.device using module.to(x.device)."
            )

        batch_avg, batch_std = self._batch_stats(self._to_work(x))
        batch_avg = batch_avg.to(self.running_avg.dtype)
        batch_std = batch_std.to(self.running_std.dtype)

        self.num_batches_tracked.add_(1)
        t = int(self.num_batches_tracked)

        if self.window is None:
            # Exact cumulative average: r_t = r_{t-1} + (m_t - r_{t-1}) / t
            self.running_avg.add_((batch_avg - self.running_avg) / t)
            self.running_std.add_((batch_std - self.running_std) / t)
        else:
            k = self.window
            slot = (t - 1) % k

            self.avg_history[slot] = batch_avg
            self.std_history[slot] = batch_std

            n = min(t, k)

            self.running_avg.copy_(self.avg_history[:n].mean(dim=0))
            self.running_std.copy_(self.std_history[:n].mean(dim=0))

    # ------------------------------------------------------------------- forward
    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.num_channels:
            raise ValueError(
                f"Expected (B, N, {self.num_channels}), got {tuple(x.shape)}."
            )
        if not (x.is_floating_point() or x.is_complex()):
            raise TypeError("x must be a real or complex floating-point tensor.")
        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("Batch and pixel dimensions must be nonempty.")
        if x.device != self.running_avg.device:
            raise ValueError(
                "Move the module to x.device using module.to(x.device)."
            )

        work = self._to_work(x)

        if self.training:
            self.update_running_stats(x)
        elif self.num_batches_tracked.item() == 0:
            warnings.warn(
                "RunningAvgStdScaler is untrained; using its identity "
                "initialisation (avg 0, std 1).",
                stacklevel=2,
            )

        is_complex = x.is_complex()
        real_dtype = work.real.dtype if is_complex else work.dtype

        # In eval() these are read-only frozen buffers.
        avg = self.running_avg.to(dtype=real_dtype)            # (C,)
        std = self.running_std.to(dtype=real_dtype)            # (C,)
        scale = std.clamp_min(self.eps)

        if is_complex:
            # Subtract the single scalar mean from both real and imag parts.
            avg_complex = torch.complex(avg, avg)
            return ((work - avg_complex) / scale).to(dtype=x.dtype)

        return ((work - avg) / scale).to(dtype=x.dtype)

    def extra_repr(self) -> str:
        return (
            f"num_channels={self.num_channels}, eps={self.eps}, "
            f"per_sample={self.per_sample}, window={self.window}"
        )
        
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

class ChannelStdScaler(nn.Module):
    """Per-channel running-std scaler:  y = x * (running_var + eps) ** -0.5

    x: (N, C, ...)  -- stats are reduced over every axis except dim=1.
    running_var / num_batches_tracked are buffers: in state_dict, no grads,
    updated ONLY while self.training is True.
    """

    def __init__(self, num_channels, eps=1e-5, momentum=0.1, warmup=100,
                 max_scale=1e4):
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.momentum = None if momentum is None else float(momentum)  # None => exact average
        self.warmup = int(warmup)
        self.max_scale = float(max_scale)

        self.register_buffer("running_var", torch.ones(self.num_channels))
        self.register_buffer("num_batches_tracked", torch.zeros((), dtype=torch.long))

    # ---------------- training-only update ----------------
    @torch.no_grad()                      # no autograd through the stats
    def update_running_stats(self, x):
        assert self.training, "running stats are only modifiable in training mode"

        batch_var = self._batch_var(x)    # (C,) fp32, detached
        self.num_batches_tracked += 1
        t = int(self.num_batches_tracked)

        # Exponential moving average; for the first `warmup` batches use the exact
        # cumulative average so the "ones" initialisation carries no bias.
        m = 1.0 / t if (self.momentum is None or t <= self.warmup) else self.momentum
        self.running_var.mul_(1.0 - m).add_(batch_var, alpha=m)

    def _batch_var(self, x):
        dims = [0] + list(range(2, x.dim()))
        xf = x.detach().float()           # accumulate in fp32 even for fp16/bf16 input
        n = xf.numel() // self.num_channels
        if n < 2:
            raise ValueError("need >= 2 elements per channel to estimate a std")
        return torch.var(xf, dim=dims, unbiased=True).reshape(self.num_channels)

    # ---------------- forward ----------------
    def forward(self, x):
        if self.training:
            self.update_running_stats(x)

        var = self.running_var.to(x.dtype)
        scale = torch.rsqrt(var + self.eps).clamp(max=self.max_scale)
        return x * scale.reshape((1, -1) + (1,) * (x.dim() - 2))


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()

        hidden_dim = dim * mlp_ratio

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        return self.net(x)


def stack_channels(inputs):
    """Stack a list of ``(batch_size, num_pixels)`` maps into ``(batch_size, num_pixels, num_channels)``.

    Complex (spin-2) maps contribute their real and imaginary parts as two
    consecutive channels, so the number of output channels matches
    ``num_scalar_maps + 2 * num_complex_maps``. Shared by the map encoders.
    """
    channels = []
    for x in inputs:
        if x.is_complex():
            channels.append(x.real)
            channels.append(x.imag)
        else:
            channels.append(x)
    return torch.stack(channels, dim=-1)
