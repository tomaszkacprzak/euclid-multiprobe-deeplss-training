"""Small, readable training utilities for DeepLSS regression experiments."""

from __future__ import annotations

import shutil
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.distributed as dist
import torchinfo
import wandb
import yaml
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .optimizer_recipes import build_optimizer_scheduler, resolve_optimizer_config
from .plots import parameter_names_from_physics_model, plot_difference_file, plot_evaluation_file
from .utils.config import Config, ConfigPaths, config_paths, load_config, load_pixel_file
from .utils.logger import get_logger

LOGGER = get_logger(__file__)


# Backwards-compatible import for users of the former public name.
TrainingConfig = Config

# Reporting cadences shared with ``training_multi``. ``testmode`` overrides them.
_LOSS_LOG_EVERY_STEPS = 20
_IO_STATS_EVERY_STEPS = 1000
_GRADIENT_STATS_EVERY_STEPS = 1000


def _apply_testmode(
    training_config: dict[str, Any],
    constants: dict[str, Any],
    logger: Any = LOGGER,
) -> None:
    """Switch to the fast smoke-test schedule and log exactly what changed.

    ``constants`` is the namespace (``globals()``) that owns
    ``_LOSS_LOG_EVERY_STEPS`` and its siblings, so the single- and multi-model
    trainers can share this helper while overriding their own module constants.
    """
    config_overrides = {
        "validation_every_steps": 10,
        "checkpoint_every_steps": 20,
        "num_validation_examples": 10,
    }
    constant_overrides = {
        "_LOSS_LOG_EVERY_STEPS": 10,
        "_IO_STATS_EVERY_STEPS": 20,
        "_GRADIENT_STATS_EVERY_STEPS": 20,
    }

    changes = [
        f"training.{key}: {training_config.get(key)!r} -> {value!r}"
        for key, value in config_overrides.items()
    ]
    changes += [
        f"{key}: {constants.get(key)!r} -> {value!r}"
        for key, value in constant_overrides.items()
    ]

    training_config.update(config_overrides)
    constants.update(constant_overrides)

    logger.warning("TESTMODE enabled: running a quick smoke test of the training pipeline.")
    logger.warning("TESTMODE changed the following config values and constants:")
    for change in changes:
        logger.warning(f"  {change}")


def _ddp_env_world_size() -> int:
    """Return torchrun world size from the environment, defaulting to one process."""
    import os

    return int(os.environ.get("WORLD_SIZE", "1"))


def _is_main_process() -> bool:
    """Return True for rank zero and for non-distributed runs."""
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def _unwrap_parallel_module(module: nn.Module) -> nn.Module:
    """Return the original module behind DistributedDataParallel wrappers."""
    return module.module if isinstance(module, DDP) else module


def _exclude_sparse_ddp_buffers(model: nn.Module) -> set[str]:
    """Exclude sparse buffers from DDP synchronization.

    DDP broadcasts module buffers from rank zero at the start of every forward
    pass, but the underlying collective has no support for sparse tensors, so
    modules holding sparse COO buffers (e.g. deepsphere ``sparse_L`` /
    ``sparse_kernel``) raise ``RuntimeError: No support for sparse tensors``.
    Those buffers are fixed graph/smoothing operators, identical on every rank
    and never trained, so leaving them unsynchronized is safe.  Dense stateful
    buffers (running-stat scalers, PCA mirrors, ...) keep synchronizing.
    """
    names = {name for name, buffer in model.named_buffers() if buffer.is_sparse}
    if names:
        ignored = set(getattr(model, "_ddp_params_and_buffers_to_ignore", ()))
        DDP._set_params_and_buffers_to_ignore_for_model(model, ignored | names)
    return names


def _setup_ddp(config: Config, requested_device: torch.device | str | None) -> tuple[bool, int, int, int, torch.device]:
    """Initialize DDP from torchrun environment variables and choose this rank's device."""
    import os

    world_size = _ddp_env_world_size()
    ddp_enabled = bool(config.training['use_ddp'] and world_size > 1)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    if ddp_enabled:
        backend = config.training['ddp_backend'] or ("nccl" if torch.cuda.is_available() else "gloo")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device(requested_device or "cpu")
    else:
        device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))

    return ddp_enabled, rank, world_size, local_rank, device


def _ddp_barrier() -> None:
    """Synchronize ranks when DDP is active."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


# Re-export shared helpers for callers and tests that import them from this module.






@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device | str,
    num_examples: int | str | Path = 10000,
    predictions_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Evaluate one full validation stream pass and optionally save targets/predictions.

    The primary ``loss`` metric is computed by the model so it matches
    training. ``prediction_loss`` is always computed with standard mean
    squared error for consistent validation monitoring, regardless of the
    configured training loss. ``residual_std`` holds one standard deviation of
    the target-minus-prediction residuals per target parameter.
    """
    if isinstance(num_examples, str | Path):
        predictions_path = num_examples
        num_examples = 10000

    model.eval()
    losses: list[float] = []
    prediction_losses: list[float] = []
    target_batches: list[torch.Tensor] = []
    prediction_batches: list[torch.Tensor] = []
    num_examples_seen = 0

    for inputs, weights, targets, inds in dataloader:

        targets = targets.to(device=device, dtype=torch.float32)

        # Preserve real/complex channel dtypes. Each pass gets its own list:
        # physics preprocessing may replace entries in the channel list.
        loss = float(model(move_to_device(inputs, device), move_to_device(weights, device), targets).detach().cpu())
        losses.append(loss)

        # Evaluate predictions and their MSE loss
        predictions = model.predict(move_to_device(inputs, device), move_to_device(weights, device))
        prediction_loss = float(F.mse_loss(predictions, targets).detach().cpu())
        prediction_losses.append(prediction_loss)

        # Store targets and predictions for summary statistics and optional output.
        target_batches.append(targets.detach().cpu())
        prediction_batches.append(predictions.detach().cpu())

        # Housekeeping
        num_examples_seen += targets.shape[0]
        if num_examples_seen >= num_examples:
            break

    if not losses:
        return None

    _print_evaluation_statistics(target_batches, prediction_batches)

    if predictions_path is not None:
        _save_evaluation_predictions(predictions_path, target_batches, prediction_batches)

    metrics = {
        "loss": sum(losses) / len(losses),
        "prediction_loss": sum(prediction_losses) / len(prediction_losses),
        "residual_std": _residual_standard_deviations(target_batches, prediction_batches),
    }

    return metrics


def _residual_standard_deviations(
    target_batches: list[torch.Tensor],
    prediction_batches: list[torch.Tensor],
) -> list[float]:
    """Return the per-parameter standard deviation of target-minus-prediction residuals.

    The returned list has one entry per target parameter, so it can be logged
    as a separate validation line for each parameter.
    """
    targets = torch.cat(target_batches, dim=0).detach().cpu()
    predictions = torch.cat(prediction_batches, dim=0).detach().cpu()
    if targets.shape != predictions.shape:
        raise ValueError(
            f"Targets and predictions must have the same shape, got {targets.shape} and {predictions.shape}."
        )

    if targets.ndim == 1:
        targets = targets.unsqueeze(-1)
        predictions = predictions.unsqueeze(-1)
    else:
        targets = targets.reshape(-1, targets.shape[-1])
        predictions = predictions.reshape(-1, predictions.shape[-1])

    # Match the population standard deviation used in the difference plots.
    residuals = (targets - predictions).to(torch.float64)
    standard_deviations = residuals.std(dim=0, unbiased=False)
    return [float(value) for value in standard_deviations]


def _print_evaluation_statistics(
    target_batches: list[torch.Tensor],
    prediction_batches: list[torch.Tensor],
) -> None:
    """Print finite-value statistics and exceptional-value counts per feature."""
    targets = torch.cat(target_batches, dim=0)
    predictions = torch.cat(prediction_batches, dim=0)
    if targets.shape != predictions.shape:
        raise ValueError(
            f"Targets and predictions must have the same shape, got {targets.shape} and {predictions.shape}."
        )

    # A one-dimensional result represents one feature. For higher-dimensional
    # results, the final dimension is the feature dimension and all preceding
    # dimensions are observations.
    if targets.ndim == 1:
        targets = targets.unsqueeze(-1)
        predictions = predictions.unsqueeze(-1)
    else:
        targets = targets.reshape(-1, targets.shape[-1])
        predictions = predictions.reshape(-1, predictions.shape[-1])

    LOGGER.debug("Evaluation target and prediction statistics:")
    for feature_index in range(predictions.shape[-1]):
        for label, values in (
            ("targets", targets[:, feature_index]),
            ("predictions", predictions[:, feature_index]),
        ):
            finite_values = values[torch.isfinite(values)]
            if finite_values.numel():
                minimum = finite_values.min().item()
                maximum = finite_values.max().item()
                mean = finite_values.mean().item()
                std = finite_values.std(unbiased=False).item()
            else:
                minimum = maximum = mean = std = float("nan")

            exact_zeros = int((values == 0).sum().item())
            non_finite = int((~torch.isfinite(values)).sum().item())
            LOGGER.debug(
                f"Prediction {feature_index:>2d} {label:<20s}: min={minimum:.6e}, max={maximum:.6e}, "
                f"mean={mean:.6e}, std={std:.6e}, exact_zeros={exact_zeros:>4d}, "
                f"non_finite={non_finite:>4d}"
            )


def _save_evaluation_predictions(
    path: str | Path,
    target_batches: list[torch.Tensor],
    prediction_batches: list[torch.Tensor],
) -> None:
    """Save concatenated evaluation targets and predictions to an HDF5 file."""
    if len(target_batches) != len(prediction_batches):
        raise ValueError("Targets and predictions must have the same number of batches.")
    if not target_batches:
        return

    targets = torch.cat(target_batches, dim=0).numpy()
    predictions = torch.cat(prediction_batches, dim=0).numpy()
    if targets.shape != predictions.shape:
        raise ValueError(
            f"Targets and predictions must have the same shape, got {targets.shape} and {predictions.shape}."
        )

    import h5py

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("targets", data=targets)
        handle.create_dataset("predictions", data=predictions)


def _evaluation_predictions_path(config: Config, step: int) -> Path | None:
    """Return the run-specific HDF5 path for per-step evaluation arrays, if enabled."""
    if config.training['checkpoint_dir'] is None:
        return None
    return Path(config.training['checkpoint_dir']) / config.training['tag'] / f"evaluation-step-{step + 1:04d}.h5"


def _training_evaluation_predictions_path(config: Config, step: int) -> Path | None:
    """Return the run-specific HDF5 path for per-step training evaluation arrays, if enabled."""
    if config.training['checkpoint_dir'] is None:
        return None
    return Path(config.training['checkpoint_dir']) / config.training['tag'] / f"evaluation-training-step-{step + 1:04d}.h5"


def _latest_checkpoint_path(checkpoint_dir: Path) -> Path:
    """Return the rolling checkpoint path used for restarts and completed runs."""
    return checkpoint_dir / "checkpoint-latest.pt"

def _step_checkpoint_path(checkpoint_dir: Path, step: int) -> Path:
    """Return the rolling checkpoint path used for restarts and completed runs."""
    return checkpoint_dir / f"checkpoint-step-{step:06d}.pt"


def _validate_gradient_flow(model: nn.Module) -> None:
    """Fail fast when backpropagation produced no usable trainable gradients."""
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("The model has no trainable parameters with requires_grad=True.")

    gradients = [parameter.grad for parameter in trainable_parameters if parameter.grad is not None]
    if not gradients:
        raise RuntimeError(
            "No gradients were produced for any trainable model parameter; "
            "the loss is not connected to the model output."
        )

    finite_gradient_count = sum(int(torch.isfinite(gradient).all().item()) for gradient in gradients)
    nonzero_gradient_count = sum(int(torch.any(gradient != 0).item()) for gradient in gradients)
    if finite_gradient_count != len(gradients):
        raise RuntimeError("Non-finite gradients were produced during backpropagation.")
    if nonzero_gradient_count == 0:
        raise RuntimeError(
            "All produced gradients are exactly zero; the optimizer step cannot update the model."
        )


def _wandb_info_from_run(run: Any | None) -> dict[str, Any] | None:
    """Return checkpoint-safe metadata needed to resume a W&B run later."""
    if run is None:
        return None

    info = {
        "id": getattr(run, "id", None),
        "project": getattr(run, "project", None),
        "entity": getattr(run, "entity", None),
        "name": getattr(run, "name", None),
    }
    return {key: value for key, value in info.items() if value is not None}


def _wandb_info_from_checkpoint(path: str | Path | None) -> dict[str, Any] | None:
    """Load W&B resume metadata from a checkpoint without restoring training state."""
    if path is None:
        return None

    checkpoint = torch.load(Path(path), map_location="cpu")
    wandb_info = checkpoint.get("wandb")
    if isinstance(wandb_info, Mapping):
        return dict(wandb_info)


    return None


def init_wandb(config: Config | Mapping[str, Any], wandb_info: Mapping[str, Any] | None = None):
    """Initialize a Weights & Biases run when enabled by configuration.

    Local training should not require network access, so runs default to
    ``offline`` mode unless ``wandb_mode`` explicitly requests another mode.
    Set ``wandb_mode: disabled`` or ``use_wandb: false`` to skip wandb entirely.
    When checkpoint metadata contains a W&B run id, reuse it so resumed
    training continues the same run.
    """
    full_config = asdict(config) if isinstance(config, Config) else dict(config)
    config_dict = config.training if isinstance(config, Config) else full_config
    use_wandb = bool(config_dict.get("use_wandb", True))
    wandb_mode = config_dict.get("wandb_mode")
    if not use_wandb or wandb_mode == "disabled":
        return None

    wandb_info_dict = dict(wandb_info or {})
    wandb_project = wandb_info_dict.get("project") or config_dict.get("wandb_project")
    wandb_entity = wandb_info_dict.get("entity") or config_dict.get("wandb_entity")
    if not wandb_project:
        return None

    init_kwargs = {
        "project": wandb_project,
        "entity": wandb_entity,
        "name": config_dict.get("wandb_run_name") or config_dict.get("tag"),
        "mode": wandb_mode or "offline",
        "config": full_config,
    }
    if wandb_info_dict.get("id") is not None:
        init_kwargs["id"] = wandb_info_dict["id"]
        init_kwargs["resume"] = "allow"
        if wandb_info_dict.get("name") is not None and config_dict.get("wandb_run_name") is None:
            init_kwargs["name"] = wandb_info_dict["name"]

    init_kwargs['settings'] = wandb.Settings(x_stats_sampling_interval=0.5)

    return wandb.init(**init_kwargs)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Config | Mapping[str, Any],
    train_losses: list[float],
    val_losses: list[float],
    wandb_info: Mapping[str, Any] | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> None:
    """Save model, loss function, optimizer, scheduler, config, loss history, and W&B resume metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": _unwrap_parallel_module(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "step": step,
        "config": asdict(config) if isinstance(config, Config) else dict(config),
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
    if wandb_info is not None:
        checkpoint["wandb"] = dict(wandb_info)
    torch.save(checkpoint, path)


def _prepare_checkpoint_dir(config: Config, *, clear_existing: bool | None = None) -> Path | None:
    """Prepare run outputs, including smoother caches; preserve them when resuming."""
    if not config.training['checkpoint_dir']:
        return None

    if clear_existing is None:
        clear_existing = not bool(config.training['resume_from_checkpoint'])

    checkpoint_dir = Path(config.training['checkpoint_dir']) / config.training['tag']
    if checkpoint_dir.exists():
        if not checkpoint_dir.is_dir():
            raise NotADirectoryError(f"Checkpoint path exists and is not a directory: {checkpoint_dir}")
        if clear_existing:
            for child in checkpoint_dir.iterdir():
                try:
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
                except Exception as e:
                    LOGGER.warning(f"Error deleting {child}: {e}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir


def _write_reproducibility_config(checkpoint_dir: Path | None, config: Config) -> Path | None:
    """Write the resolved training configuration into the run checkpoint directory."""
    if checkpoint_dir is None:
        return None

    config_path = checkpoint_dir / "config.yaml"
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False)
    return config_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> tuple[int, list[float], list[float]]:
    """Restore model/loss/optimizer/scheduler state and return step plus loss histories.

    Iterable dataset stream position is not exactly restored during resume.
    Until a future dataset implementation supports deterministic seeking,
    for now restarting from a checkpoint restores model state, loss-function
    state, optimizer and scheduler state, and global-step/loss-history bookkeeping.
    """
    checkpoint = torch.load(Path(path), map_location=device)
    _unwrap_parallel_module(model).load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler_state = checkpoint.get("scheduler_state_dict")
    if scheduler is not None:
        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
        else:
            LOGGER.warning(
                f"Checkpoint {path} has no scheduler state; the scheduler will start "
                "from its initial state."
            )
    LOGGER.info(f"Loaded checkpoint from {path} with step {checkpoint['step']}")
    return (
        int(checkpoint["step"]),
        list(checkpoint.get("train_losses", [])),
        list(checkpoint.get("val_losses", checkpoint.get("validation_losses", []))),
    )



def safe_name(name):
    """
    W&B metric names are easier to work with when they avoid
    dots and unusual characters.
    """
    return name.replace(".", "_").replace("/", "_")


def log_selected_gradient_histograms(model):

    logs = {}

    for name, p in model.named_parameters():
        if p.grad is None:
            continue

        # Example: only log attention and head gradients
        if "attn" not in name and "head" not in name:
            continue

        g = p.grad.detach().float().cpu().flatten()

        if torch.isfinite(g).all():
            logs[f"grad_hist_{safe_name(name)}"] = wandb.Histogram(g.numpy())

    return logs

def get_gradient_stats(model, log_per_parameter=False):
    """
    Collect gradient statistics after loss.backward()
    and before optimizer.step().

    Returns a dictionary suitable for wandb.log().
    """
    logs = {}

    total_sq_norm = 0.0
    max_abs_grad = 0.0
    mean_abs_grads = []

    num_params_with_grad = 0
    num_params_without_grad = 0
    num_nonfinite_grads = 0

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        if p.grad is None:
            num_params_without_grad += 1
            continue

        g = p.grad.detach()

        num_params_with_grad += 1

        finite = torch.isfinite(g).all()
        if not finite:
            num_nonfinite_grads += 1
            continue

        grad_norm = g.norm(2)
        grad_mean_abs = g.abs().mean()
        grad_max_abs = g.abs().max()

        total_sq_norm += grad_norm.item() ** 2
        max_abs_grad = max(max_abs_grad, grad_max_abs.item())
        mean_abs_grads.append(grad_mean_abs.item())

        if log_per_parameter:
            n = safe_name(name)

            logs[f"grad_norm_{n}"] = grad_norm.item()
            logs[f"grad_mean_abs_{n}"] = grad_mean_abs.item()
            logs[f"grad_max_abs_{n}"] = grad_max_abs.item()

    total_grad_norm = total_sq_norm ** 0.5

    logs["grad_norm_total"] = total_grad_norm
    logs["grad_max_abs_global"] = max_abs_grad

    if mean_abs_grads:
        logs["grad_mean_abs_average"] = sum(mean_abs_grads) / len(mean_abs_grads)
    else:
        logs["grad_mean_abs_average"] = 0.0

    logs["grad_num_params_with_grad"] = num_params_with_grad
    logs["grad_num_params_without_grad"] = num_params_without_grad
    logs["grad_num_nonfinite"] = num_nonfinite_grads

    return logs


def train(
    config_or_path: ConfigPaths | Mapping[str, Any] | Config,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Run a compact train/evaluate/checkpoint loop.

    Resuming from a checkpoint restores the model, loss function, optimizer,
    and global-step state before the main loop starts.  Iterable dataset stream
    position is not exactly restored unless a future dataset implementation
    supports deterministic seeking; for now, restarts resume model/loss/
    optimizer/global-step state rather than seeking to the prior stream item.
    """
    from euclid_multiprobe_deeplss_training.loaders.dataloaders import OntheflyPipeline

    from .networks.builder import build_encoder, build_loss


    #
    # Configuration
    #

    # read config
    config = _coerce_config(config_or_path)
    LOGGER.info(f"\n\nTag: {config.training['tag']}\n")

    # setup ddp
    ddp_enabled, rank, world_size, local_rank, device = _setup_ddp(config, device)
    LOGGER.info(f"Training on {device} with config: {config}")
    if ddp_enabled:
        LOGGER.info(f"DDP enabled: rank={rank} local_rank={local_rank} world_size={world_size}")
    else:
        LOGGER.info(f"DDP disabled")

    # All ranks use the same cache path. Only rank zero clears/writes run
    # outputs, and it must finish before any rank can read cached smoothers.
    checkpoint_dir = (
        Path(config.training['checkpoint_dir']) / config.training['tag']
        if config.training['checkpoint_dir'] else None
    )
    if _is_main_process():
        _prepare_checkpoint_dir(config)
        _write_reproducibility_config(checkpoint_dir, config)
    _ddp_barrier()

    # cuda info
    LOGGER.info(f"CUDA available: {torch.cuda.is_available()}")
    LOGGER.info(f"CUDA device count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        LOGGER.info(f"Device {i}: {torch.cuda.get_device_name(i)}")

    # numerical precision
    torch.set_float32_matmul_precision("high")
    LOGGER.info(f'Matmul precision: {torch.get_float32_matmul_precision()}')

    # recompile models
    # torch._dynamo.reset()

    #
    # Data loaders
    #

    indices_pixels_healpix, _, _, _ = load_pixel_file(config.forward_model)
    nside_training = config.forward_model["analysis"]["n_side"]
    # nside_training = 512
    # import numpy as np
    # indices_pixels_healpix = np.unique(indices_pixels_healpix // (1024//nside_training)**2) # assume nested

    # use non-reproducible seed, TODO: fix to reproducible
    seed = int(time.time())
    OntheflyPhysicsModel = load_physics_model_class(config.training['physics_model'])
    physics_model_args = dict(config.training.get('physics_model_args', {}))
    if config.training['physics_model'] == 'onthefly_linear_shear':
        physics_model_args['smoothers_dir'] = checkpoint_dir / 'smoothers' if checkpoint_dir is not None else None
    physics_model = OntheflyPhysicsModel(config.forward_model,
                        scalers=True,
                        device=device,
                        seed=seed,
                        nside=nside_training,
                        indices_pixels=indices_pixels_healpix,
                        **physics_model_args)
    physics_model = physics_model.to(device)
    # physics_model = torch.compile(physics_model, dynamic=True)


    def get_loaders(**kwargs):
        loader_training = OntheflyPipeline(**kwargs)
        loader_validation = OntheflyPipeline(**kwargs, validation=True)
        # Training-set diagnostics need their own loader: with persistent
        # workers, iterating ``loader_training`` again would reset the iterator
        # the training loop consumes and restart its stream at every validation.
        # Its workers start only when it is first iterated.
        loader_training_eval = OntheflyPipeline(**kwargs, infer_shapes=False)
        return loader_training, loader_validation, loader_training_eval


    # One seed for every loader: the training and validation loaders then draw
    # the same file permutation (disjoint split), and every rank and every
    # resumed invocation sees the same split and shard order.
    loader_training, loader_validation, loader_training_eval = get_loaders(
        webds_pattern=config.training['records_pattern'],
        batch_size=config.training['batch_size'],
        physics_model=physics_model,
        device=device,
        num_workers=config.training['num_workers'],
        seed=config.training.get('seed'),
    )

    #
    # Build encoder neural network
    #

    encoder = build_encoder(config.training['encoder_name'],
                            num_input_maps=physics_model.num_maps,
                            embed_dim=config.training['embed_dim'],
                            num_pixels=loader_training.num_pixels,
                            nside=nside_training,
                            nside_down=int(config.forward_model["analysis"]["n_side_down"]),
                            encoder_args=config.training.get('encoder_args', {}),
                            batch_size=config.training['batch_size'],
                            indices=indices_pixels_healpix,
                            physics_model=physics_model,
                            device=device)
    encoder = encoder.to(device)
    # encoder = torch.compile(encoder, dynamic=True)

    # print some info
    torchinfo.summary(encoder.trainable_sequence,
                      input_size=encoder.trainable_input_shape,
                      col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds", "trainable"],
                      col_width=40)

    LOGGER.info(f"Encoder: {config.training['encoder_name']}")

    #
    # Loss function
    #

    model_loss = build_loss(config.training['loss_function'],
                      encoder=encoder,
                      num_targets=physics_model.num_targets,
                      embed_dim=config.training['embed_dim'],
                      batch_size=config.training['batch_size'],
                      loss_args=config.training.get('loss_args', {}))
    model_loss = model_loss.to(device)
    # loss = torch.compile(loss)
    LOGGER.info(f"Loss function: {config.training['loss_function']}")


    #
    # Configure and distribute the model
    #
    if ddp_enabled and any(parameter.requires_grad for parameter in model_loss.parameters()):
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        excluded_buffers = _exclude_sparse_ddp_buffers(model_loss)
        if excluded_buffers:
            LOGGER.info(f"Excluded {len(excluded_buffers)} sparse buffers from DDP synchronization")
        model_loss = DDP(model_loss, **ddp_kwargs)

    #
    # Optimizer
    #

    # Every supported loss model owns ``encoder`` as a child module, so its
    # parameters are already returned by model_loss.parameters().  Adding the
    # encoder separately duplicates every encoder parameter in the optimizer.
    optimizer_config = resolve_optimizer_config(
        config.training.get("optimizer"),
        legacy_learning_rate=config.training.get("learning_rate"),
        context="training",
    )
    optimizer, scheduler = build_optimizer_scheduler(
        optimizer_config["recipe"],
        optimizer_config["recipe_args"],
        model_loss.parameters(),
    )
    LOGGER.info('Optimizer:\n' + str(optimizer) + '\n')
    LOGGER.info('Scheduler:\n' + str(scheduler) + '\n')


    #
    # Checkpoint management
    #

    step = 0
    session_step = 0
    train_losses: list[float] = []
    validation_losses: list[float] = []

    checkpoint_wandb_info = None
    if config.training['resume_from_checkpoint']:

        # if checkpoint does not exist, set resume_from_checkpoint to None and start the run from scratch
        if not Path(config.training['resume_from_checkpoint']).exists():
            LOGGER.warning(f"Checkpoint file {config.training['resume_from_checkpoint']} does not exist")
            config.training['resume_from_checkpoint'] = None

        else:
            step, train_losses, validation_losses = load_checkpoint(
                config.training['resume_from_checkpoint'],
                model_loss,
                optimizer,
                device,
                scheduler=scheduler,
            )
            checkpoint_wandb_info = _wandb_info_from_checkpoint(config.training['resume_from_checkpoint'])

    LOGGER.info("checkpoint_wandb_info: " + str(checkpoint_wandb_info))
    
    #
    # Training loop
    #
    _ddp_barrier()

    # Housekeeping
    run = init_wandb(config, checkpoint_wandb_info) if _is_main_process() else None
    active_wandb_info = _wandb_info_from_run(run) or checkpoint_wandb_info
    train_examples_seen = 0
    train_timer = Timer()
    loss_sums: torch.Tensor | None = None
    loss_window_steps = 0
    if run is not None:
        previous_read, previous_write = tree_io_counters()
        previous_io_time = time.perf_counter()

    # Training loop.
    LOGGER.info(
        f"Training loop starting with num_epochs={config.training['num_epochs']} "
        f"batch_size={config.training['batch_size']}"
    )
    for _epoch in range(config.training['num_epochs'] or 10**12):

        # epoch_batches = training_batches if _epoch == 0 else loader_training
        # with DeviceTraceMode(only_cpu=True):
        with torch.profiler.record_function("training_loop"):

            LOGGER.timer.start("10steps")
            train_timer.start()
            for batch in loader_training:

                step += 1
                session_step += 1
                LOGGER.debug(f"====================================== step {step}")

                #
                # Forward pass
                #

                model_loss.train()
                maps, weights, labels, inds = batch
                optimizer.zero_grad(set_to_none=True)
                LOGGER.debug('Running forward pass')
                train_loss = model_loss(maps, weights, labels)
                LOGGER.debug('Running loss')


                #
                # Backward pass
                #

                if not train_loss.requires_grad:
                    raise RuntimeError(
                        "The training loss is detached from the model parameters; "
                        "check the model forward pass for torch.no_grad(), detach(), or non-PyTorch conversions."
                    )

                LOGGER.debug('Running backward pass')
                train_loss.backward()

                #
                # Optimizer step
                #

                LOGGER.debug('Clipping gradients')
                clip_grad_norm_(model_loss.parameters(), config.training['grad_clip_max_norm'])

                LOGGER.debug('Running optimizer step')
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                #
                # Step housekeeping
                #

                # every step housekeeping
                LOGGER.debug('Running housekeeping')
                batch_loss = train_loss.detach()
                if loss_sums is None:
                    loss_sums = batch_loss
                else:
                    loss_sums.add_(batch_loss)
                loss_window_steps += 1
                train_examples_seen += labels.shape[0]
                train_timer.stop()

                # warm-up checks
                if step < 10:

                    _validate_gradient_flow(model_loss)

                # frequent metrics: report the mean loss over the window of
                # steps since the last report, mirroring training_multi.py.
                if step % _LOSS_LOG_EVERY_STEPS == 0:

                    mean_loss = reduce_mean(loss_sums / loss_window_steps).item()
                    loss_sums.zero_()
                    loss_window_steps = 0
                    train_losses.append(mean_loss)

                    shared_logs: dict[str, Any] = {}
                    if run is not None:

                        # IO statistics are sampled at a coarser cadence than the
                        # loss reports so per-report logging stays cheap.
                        current_learning_rate = optimizer.param_groups[0]["lr"]
                        shared_logs.update(get_examples_stats(train_examples_seen, train_timer.elapsed()))
                        if step % _IO_STATS_EVERY_STEPS == 0:
                            now_time = time.perf_counter()
                            now_read, now_write = tree_io_counters()
                            shared_logs.update(get_io_stats(
                                now_read - previous_read,
                                now_write - previous_write,
                                now_time - previous_io_time,
                            ))
                            previous_read, previous_write = now_read, now_write
                            previous_io_time = now_time
                        if step <= 100:
                            shared_logs.update(get_tensor_stats(maps, "maps"))
                            shared_logs.update(get_tensor_stats(labels, "labels"))

                        wandb.log(
                            {
                                "Train/loss": mean_loss,
                                "step": step,
                                "learning_rate": current_learning_rate,
                                **shared_logs,
                            },
                            step=step,
                        )

                    LOGGER.info(
                        f'Train loss epoch={_epoch:>3d} step={step:>5d} '
                        f'loss={mean_loss: .8e} time_elapsed={LOGGER.timer.elapsed("10steps")}')
                    LOGGER.timer.reset("10steps")

                # infrequent metrics
                if run is not None and step % _GRADIENT_STATS_EVERY_STEPS == 0:

                    LOGGER.debug('Running gradient logging')
                    grad_logs = get_gradient_stats(encoder, log_per_parameter=False)
                    grad_hist = log_selected_gradient_histograms(encoder)
                    wandb.log({**grad_logs, **grad_hist}, step=step)

                #
                # Checkpoint management
                #

                if _is_main_process() and config.training['checkpoint_dir'] and config.training['checkpoint_every_steps'] and step % config.training['checkpoint_every_steps'] == 0:

                    LOGGER.info(f'Saving checkpoint at step {step}')

                    checkpoint_path_latest = _latest_checkpoint_path(checkpoint_dir)
                    checkpoint_path_step = _step_checkpoint_path(checkpoint_dir, step)
                    for checkpoint_path in [checkpoint_path_latest, checkpoint_path_step]:
                        save_checkpoint(
                            checkpoint_path,
                            model_loss,
                            optimizer,
                            step,
                            config,
                            train_losses,
                            validation_losses,
                            active_wandb_info,
                            scheduler=scheduler,
                        )

                    if run is not None:
                        wandb.log(
                            {"Checkpoint/saved": 1, "Checkpoint/path": str(checkpoint_path), "step": step},
                            step=step,
                        )

                #
                # Validation after each epoch
                #

                if _is_main_process() and config.training['validation_every_steps'] and step % config.training['validation_every_steps'] == 0:

                    LOGGER.info(f'Running validation at step {step}')

                    model_loss_eval = _unwrap_parallel_module(model_loss)
                    validation_predictions_path = _evaluation_predictions_path(config, step)
                    validation_metrics = evaluate(
                        model_loss_eval,
                        loader_validation,
                        device,
                        num_examples=config.training['num_validation_examples'],
                        predictions_path=validation_predictions_path,
                    )
                    if validation_metrics is not None:
                        validation_loss = validation_metrics["loss"]
                        validation_losses.append(validation_loss)

                        training_predictions_path = _training_evaluation_predictions_path(config, step)
                        if run is not None:
                            evaluate(
                                model_loss_eval,
                                loader_training_eval,
                                device,
                                num_examples=config.training['num_validation_examples'],
                                predictions_path=training_predictions_path,
                            )

                            parameter_names = parameter_names_from_physics_model(physics_model)
                            validation_log: dict[str, Any] = {
                                "Validation/loss": validation_loss,
                                "Validation/prediction_loss": validation_metrics["prediction_loss"],
                                "step": step,
                                "learning_rate": optimizer.param_groups[0]["lr"],
                            }
                            for parameter_name, residual_std in zip(
                                parameter_names, validation_metrics["residual_std"], strict=True,
                            ):
                                validation_log[f"Validation/residual_std_{parameter_name}"] = residual_std
                            wandb.log(validation_log, step=step)

                            plots_log = {}
                            if validation_predictions_path is not None and validation_predictions_path.exists():
                                fig = plot_evaluation_file(
                                    validation_predictions_path,
                                    parameter_names,
                                )
                                plots_log["Plots/targets_vs_predictions"] = wandb.Image(fig)
                                import matplotlib.pyplot as plt
                                plt.close(fig)

                                fig = plot_difference_file(
                                    validation_predictions_path,
                                    parameter_names,
                                )
                                plots_log["Plots/prediction_differences"] = wandb.Image(fig)
                                plt.close(fig)

                            if training_predictions_path is not None and training_predictions_path.exists():
                                fig = plot_evaluation_file(
                                    training_predictions_path,
                                    parameter_names,
                                )
                                plots_log["Plots/targets_vs_predictions_training"] = wandb.Image(fig)
                                import matplotlib.pyplot as plt
                                plt.close(fig)

                                fig = plot_difference_file(
                                    training_predictions_path,
                                    parameter_names,
                                )
                                plots_log["Plots/prediction_differences_training"] = wandb.Image(fig)
                                plt.close(fig)

                            if plots_log:
                                wandb.log(plots_log, step=step)
                                LOGGER.debug(f'Logged evaluation plots for step {step}')


                # break dataloader loop if max steps is reached
                if config.training['max_steps'] is not None and session_step >= config.training['max_steps']:
                    LOGGER.debug('Breaking training loop due to max steps')
                    break

                train_timer.start()
                LOGGER.debug('End of step')

            # break epoch if max steps is reached
            if config.training['max_steps'] is not None and session_step >= config.training['max_steps']:
                break

        LOGGER.info(f'Epoch {_epoch} completed')

    LOGGER.info(f'Training completed with {step} steps')

    # save the latest checkpoint after all epochs/steps complete
    if _is_main_process() and checkpoint_dir:
        latest_checkpoint_path = _latest_checkpoint_path(checkpoint_dir)
        save_checkpoint(
            latest_checkpoint_path,
            model_loss,
            optimizer,
            step,
            config,
            train_losses,
            validation_losses,
            active_wandb_info,
            scheduler=scheduler,
        )
        if run is not None:
            wandb.log(
                {"Checkpoint/saved": 1, "Checkpoint/path": str(latest_checkpoint_path), "step": step},
                step=step,
            )

    # finish wandb run
    if run is not None:
        run.finish()
    _ddp_barrier()

    # destroy process group
    if ddp_enabled and dist.is_initialized():
        dist.destroy_process_group()

    return {
        "encoder": encoder,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "step": step,
        "train_losses": train_losses,
        "validation_losses": validation_losses,
    }


def train_from_config(
    config_path: ConfigPaths,
    *,
    testmode: bool = False,
    resume_from_checkpoint: str | None = None,
    checkpoint_dir: str | None = None,
    max_steps: int | None = None,
    device: torch.device | str | None = None,
    wandb_mode: str | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    """Train from one or more YAML config files with optional CLI overrides.

    In addition to a sequence of paths, accept the comma-separated value used
    by pipeline command files (``--config=base.yaml,override.yaml``).  Configs
    are merged from left to right, so the last file has precedence.

    ``testmode`` shrinks the validation, checkpoint and logging schedules and
    the validation set so the pipeline can be smoke-tested quickly.
    """
    paths = config_paths(config_path)
    raw_config = load_config(paths)
    overrides = {
        "resume_from_checkpoint": resume_from_checkpoint,
        "checkpoint_dir": checkpoint_dir,
        "max_steps": max_steps,
        "wandb_mode": wandb_mode,
        "tag": tag,
    }

    training_config = raw_config.setdefault("training", {})
    training_config.setdefault('grad_clip_max_norm', 1.0)
    training_config.setdefault('use_ddp', True)
    training_config.setdefault('ddp_backend', 'nccl')
    training_config.setdefault('num_validation_examples', 1000)

    if not isinstance(training_config, dict):
        raise TypeError("The 'training' configuration section must be a mapping.")
    if testmode:
        _apply_testmode(training_config, globals())
    training_config.update({key: value for key, value in overrides.items() if value is not None})
    return train(raw_config, device=device)


def _coerce_config(config_or_path: ConfigPaths | Mapping[str, Any] | Config) -> Config:
    if isinstance(config_or_path, Config):
        return config_or_path
    if not isinstance(config_or_path, Mapping):
        paths = config_paths(config_or_path)
        return Config.from_mapping(load_config(paths))
    return Config.from_mapping(config_or_path)


#
# Tracing of tensor placement
#

from collections.abc import Mapping, Sequence

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def tree_tensors(x):
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, Mapping):
        for v in x.values():
            yield from tree_tensors(v)
    elif isinstance(x, Sequence) and not isinstance(x, (str, bytes)):
        for v in x:
            yield from tree_tensors(v)

def tensor_sig(t):
    return f"{tuple(t.shape)} {t.dtype} {t.device}"

class DeviceTraceMode(TorchDispatchMode):
    def __init__(self, only_cpu=True, max_lines=5000):
        super().__init__()
        self.only_cpu = only_cpu
        self.max_lines = max_lines
        self.lines = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        in_tensors = list(tree_tensors((args, kwargs)))
        result = func(*args, **kwargs)
        out_tensors = list(tree_tensors(result))

        devices = {str(t.device) for t in in_tensors + out_tensors}

        should_log = True
        if self.only_cpu:
            should_log = any(d == "cpu" for d in devices)

        if should_log and self.lines < self.max_lines:
            print(f"\n{func}")
            if in_tensors:
                print("  in :", [tensor_sig(t) for t in in_tensors])
            if out_tensors:
                print("  out:", [tensor_sig(t) for t in out_tensors])
            self.lines += 1

        return result


#
# Prefetcher data loader
#

from collections.abc import Mapping, Sequence

import torch


def iter_tensors(x):
    """Yield all tensors inside a nested batch structure."""
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, Mapping):
        for v in x.values():
            yield from iter_tensors(v)
    elif isinstance(x, Sequence) and not isinstance(x, (str, bytes)):
        for v in x:
            yield from iter_tensors(v)


def move_to_device(x, device):
    """Recursively move a nested batch structure to device."""
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    elif isinstance(x, Mapping):
        return type(x)({k: move_to_device(v, device) for k, v in x.items()})
    elif isinstance(x, tuple) and hasattr(x, "_fields"):  # namedtuple
        return type(x)(*(move_to_device(v, device) for v in x))
    elif isinstance(x, tuple):
        return tuple(move_to_device(v, device) for v in x)
    elif isinstance(x, list):
        return [move_to_device(v, device) for v in x]
    else:
        return x


class CUDAPrefetcher:
    """
    Wraps a DataLoader and asynchronously preloads the next batch onto CUDA.

    Usage:
        loader = DataLoader(..., pin_memory=True)
        loader = CUDAPrefetcher(loader, device="cuda:0")

        for batch in loader:
            loss = train_step(batch)
    """

    def __init__(self, loader, device="cuda"):
        self.loader = loader
        self.device = torch.device(device)

        if self.device.type != "cuda":
            raise ValueError(f"CUDAPrefetcher requires a CUDA device, got {self.device}")

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return _CUDAPrefetcherIterator(self.loader, self.device)


class _CUDAPrefetcherIterator:
    def __init__(self, loader, device):
        self.loader_iter = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.next_batch = None
        self._done = False

        self._preload()

    def __iter__(self):
        return self

    def __next__(self):
        if self._done and self.next_batch is None:
            raise StopIteration

        # Wait until the side-stream H2D copy for next_batch is complete.
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

        batch = self.next_batch

        if batch is None:
            raise StopIteration

        # Tell the caching allocator that these tensors are used on the
        # current stream too, not only on the prefetch stream.
        for t in iter_tensors(batch):
            if t.device.type == "cuda":
                t.record_stream(torch.cuda.current_stream(self.device))

        # Start copying the following batch while the caller computes on this one.
        self._preload()

        return batch

    def _preload(self):
        try:
            batch = next(self.loader_iter)
        except StopIteration:
            self.next_batch = None
            self._done = True
            return

        with torch.cuda.stream(self.stream):
            self.next_batch = move_to_device(batch, self.device)

#
# IO helpers
#

import os
import time

import psutil


def tree_io_counters(root_pid=None):
    root = psutil.Process(root_pid or os.getpid())
    procs = [root] + root.children(recursive=True)

    read_bytes = 0
    write_bytes = 0

    for p in procs:
        try:
            io = p.io_counters()
            read_bytes += io.read_bytes
            write_bytes += io.write_bytes
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    return read_bytes, write_bytes


#
# Logging helpers
#

def get_tensor_stats(x, name: str):

    stats = {}

    for i, x_i in enumerate(x):

        if x_i.is_complex():
        
            stats[f"Batch/{name}_real/mean_{i:02d}"] = x_i.real.mean().detach().cpu()
            stats[f"Batch/{name}_real/std_{i:02d}"]  = x_i.real.std().detach().cpu()
            stats[f"Batch/{name}_real/min_{i:02d}"]  = x_i.real.min().detach().cpu()
            stats[f"Batch/{name}_real/max_{i:02d}"]  = x_i.real.max().detach().cpu()
            stats[f"Batch/{name}_imag/mean_{i:02d}"] = x_i.imag.mean().detach().cpu()
            stats[f"Batch/{name}_imag/std_{i:02d}"]  = x_i.imag.std().detach().cpu()
            stats[f"Batch/{name}_imag/min_{i:02d}"]  = x_i.imag.min().detach().cpu()
            stats[f"Batch/{name}_imag/max_{i:02d}"]  = x_i.imag.max().detach().cpu()
        
        else:
            
            stats[f"Batch/{name}/mean_{i:02d}"] = x_i.mean().detach().cpu()
            stats[f"Batch/{name}/std_{i:02d}"]  = x_i.std().detach().cpu()
            stats[f"Batch/{name}/min_{i:02d}"]  = x_i.min().detach().cpu()
            stats[f"Batch/{name}/max_{i:02d}"]  = x_i.max().detach().cpu()

    return stats

def get_examples_stats(examples_seen, dt):
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    return {
        "Runtime/examples_per_second": examples_seen / dt * world_size,
    }

def get_io_stats(d_read, d_write, dt):

    world_size = dist.get_world_size() if dist.is_initialized() else 1
    return {
        "Proc_tree_io/read_MB_s": d_read / dt / 1e6 * world_size,
        "Proc_tree_io/write_MB_s": d_write / dt / 1e6 * world_size,
        "Proc_tree_io/read_MB": d_read / 1e6 * world_size,
        "Proc_tree_io/write_MB": d_write / 1e6 * world_size,
    }

def print_model_device(model):
    for name, module in model.named_modules():
        try:
            device = next(module.parameters()).device
            print(name or "<root>", device)
        except StopIteration:
            print(name or "<root>", "no parameters")

#
# Timer
#

class Timer:

    def __init__(self):
        self.start_time = 0
        self.elapsed_time = 0
        self.running = False

    def start(self):
        if self.running:
            pass
        else:
            self.running = True
            self.start_time = time.perf_counter()

    def stop(self):
        if not self.running:
            pass
        else:
            self.elapsed_time += time.perf_counter() - self.start_time
            self.running = False

    def elapsed(self):
        if self.running:
            self.elapsed_time += time.perf_counter() - self.start_time
        return self.elapsed_time

    def __str__(self):
        return f'Timer(elapsed={self.elapsed_time:.2f}s)'


#
# DDP helpers
#

def reduce_mean(x: torch.Tensor) -> torch.Tensor:
    """Return ``x`` averaged across ranks, or a detached local copy outside DDP."""

    x = x.detach().clone()
    if not dist.is_available() or not dist.is_initialized():
        return x

    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    x /= dist.get_world_size()

    return x

#
# Physics model helpers
#

def load_physics_model_class(model_name: str):

    class_names = {'onthefly_linear_shear': 'OntheflyPhysicsModelLinearShear',
                   'onthefly_linear_convergence': 'OntheflyPhysicsModelLinearConvergence'}

    if model_name not in class_names:
        raise ValueError(f"Invalid model name: {model_name}")

    module_name = f"euclid_multiprobe_deeplss_training.physics.{model_name}"
    import importlib
    module = importlib.import_module(module_name)
    try:
        return getattr(module, class_names[model_name])
    except AttributeError as exc:
        raise ImportError(
            f"Could not find class {class_names[model_name]} in module {module_name}"
        ) from exc
