"""Shared, rank-zero-written caches for the linear shear model's smoothers."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist

from ..utils.logger import get_logger

LOGGER = get_logger(__file__)


def load_smoother(*, cache_dir, name, nside, pixel_ids, sigma, device):
    """Build missing NestConv geometry on rank zero, then restore it on peers.

    All ranks must call this in the same order with a shared cache directory.
    Without a cache directory, retain the ordinary in-memory construction.
    Cache keys include the ordered footprint and smoothing settings so a new
    configuration can safely reuse a training tag.
    """
    from nestconv import NestConv

    settings = dict(nside=nside, pixel_ids=pixel_ids, sigma=sigma,
                    weighted=True, dtype=torch.float32, device=device)
    if cache_dir is None:
        return NestConv(**settings)

    ids = pixel_ids.detach().cpu().numpy() if isinstance(pixel_ids, torch.Tensor) else np.asarray(pixel_ids)
    key = hashlib.sha256(f"{nside}:{float(sigma).hex()}:float32".encode())
    key.update(np.asarray(ids, dtype="<i8").tobytes())
    filename = Path(cache_dir) / f"{name}-{key.hexdigest()[:16]}.h5"

    distributed = dist.is_available() and dist.is_initialized()
    is_main = not distributed or dist.get_rank() == 0
    smoother = None
    error = None
    if is_main:
        try:
            if not filename.exists():
                LOGGER.info(f"Creating smoother cache {filename}")
                filename.parent.mkdir(parents=True, exist_ok=True)
                # Publish only complete HDF5 files, including after interrupted
                # runs. Keep the temporary file on the same filesystem.
                with TemporaryDirectory(prefix=f".{name}-", dir=filename.parent) as temporary_dir:
                    temporary_file = Path(temporary_dir) / filename.name
                    smoother = NestConv(filename=temporary_file, **settings)
                    temporary_file.replace(filename)
        except Exception as exc:
            if not distributed:
                raise
            error = f"{type(exc).__name__}: {exc}"

    if distributed:
        # This also synchronizes readers with the completed write. On a warm
        # cache rank zero does no geometry I/O before releasing the readers.
        status = [error]
        dist.broadcast_object_list(status, src=0)
        if status[0] is not None:
            raise RuntimeError(f"Could not create smoother cache {filename}: {status[0]}")

    if smoother is None:
        if not filename.is_file():
            raise FileNotFoundError(
                f"Smoother cache {filename} is missing after rank-zero initialization; "
                "the cache directory must be shared by all DDP ranks."
            )
        LOGGER.info(f"Loading smoother cache {filename}")
        # Existing files restore their own static settings, including float32.
        # NestConv rejects explicit geometry/dtype arguments when restoring.
        smoother = NestConv(filename=filename, weighted=True, device=device)
    return smoother
