"""Stage profiling command for DeepLSS training records."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from euclid_multiprobe_deeplss_training.dataloaders import OntheflyPipeline
from euclid_multiprobe_deeplss_training.networks.builder import build_encoder, build_loss

from .datastats import print_profiler_stats
from .training import iter_tensors, load_physics_model_class
from .utils.config import Config, ConfigPaths, config_paths, load_config, load_pixel_file
from .utils.logger import get_logger

LOGGER = get_logger(__file__)

PROFILE_STAGES = ("loader", "forward", "backward", "all")
_MAX_PROFILED_BATCHES = 100


def modelprofile(
    config_or_path: ConfigPaths | Mapping[str, Any] | Config,
    *,
    stage: str = "all",
    device: torch.device | str | None = None,
) -> list[torch.Tensor]:
    """Profile selected stages of the training pipeline over dataset batches.

    ``stage`` selects what is measured:

    * ``loader``: the dataloader, batch preparation and the on-the-fly physics
      transformations (including smoothing), without running the network.
    * ``forward``: the encoder and loss forward pass only.
    * ``backward``: the forward pass together with its backpropagation.
    * ``all``: the loader, forward and backward stages together.

    Multi-model configurations are rejected; profiling is only supported for
    the single-model layout used by ``train``.
    """
    if stage not in PROFILE_STAGES:
        raise ValueError(
            f"Unknown modelprofile stage {stage!r}; choose one of {PROFILE_STAGES}."
        )

    config = _coerce_config(config_or_path)
    _require_single_model_config(config)

    device = _resolve_device(device)
    LOGGER.info(f"Using device: {device}")
    LOGGER.info(f"Profiling stage: {stage}")

    physics_model, indices = _build_physics_model(config, device)

    needs_model = stage != "loader"
    loader = OntheflyPipeline(
        webds_pattern=config.training['records_pattern'],
        batch_size=config.training['batch_size'],
        physics_model=physics_model,
        smoother=None,
        downsampler=None,
        num_workers=config.training['num_workers'],
        device=device,
        # The loader evaluates physics once to infer ``num_pixels``.  The
        # loader-only stage does not need those shapes, so it skips that pass.
        infer_shapes=needs_model,
    )

    model = None
    if needs_model:
        model = _build_model(config, physics_model, indices, loader, device)

    return _profile_stages(
        loader, model, stage=stage, batch_size=config.training['batch_size']
    )


def _resolve_device(device: torch.device | str | None) -> torch.device:
    """Return the requested device, defaulting to CUDA when available."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _require_single_model_config(config: Config) -> None:
    """Reject multi-model configurations, which modelprofile does not support."""
    specifications = config.training.get("encoder_models")
    if specifications:
        raise ValueError(
            "modelprofile supports a single-model configuration only; "
            "remove 'training.encoder_models' (multi-model) or pass a single-model config."
        )


def _build_physics_model(config: Config, device: torch.device) -> tuple[torch.nn.Module, Any]:
    """Create the physics model exactly as the single-model trainer does."""
    indices = load_pixel_file(config.forward_model)[0]
    nside = config.forward_model["analysis"]["n_side"]
    # Match training: a non-reproducible seed for the stochastic physics.
    seed = int(time.time())

    physics_model_args = dict(config.training.get('physics_model_args', {}))
    if config.training.get('physics_model') == 'onthefly_linear_shear':
        # Share the smoother cache location used by training runs.
        checkpoint_dir = config.training.get('checkpoint_dir')
        physics_model_args['smoothers_dir'] = (
            Path(checkpoint_dir) / config.training.get('tag', 'modelprofile') / 'smoothers'
            if checkpoint_dir else None
        )

    physics_model_class = load_physics_model_class(config.training['physics_model'])
    physics_model = physics_model_class(
        config.forward_model,
        scalers=True,
        device=device,
        seed=seed,
        nside=nside,
        indices_pixels=indices,
        **physics_model_args,
    ).to(device)
    return physics_model, indices


def _build_model(
    config: Config,
    physics_model: torch.nn.Module,
    indices: Any,
    loader: OntheflyPipeline,
    device: torch.device,
) -> torch.nn.Module:
    """Build the encoder and wrap it in the configured loss model."""
    encoder = build_encoder(
        config.training['encoder_name'],
        num_input_maps=physics_model.num_maps,
        embed_dim=config.training['embed_dim'],
        num_pixels=loader.num_pixels,
        nside=int(config.forward_model["analysis"]["n_side"]),
        nside_down=int(config.forward_model["analysis"]["n_side_down"]),
        encoder_args=config.training.get('encoder_args', {}),
        batch_size=config.training['batch_size'],
        indices=indices,
        physics_model=physics_model,
        device=device,
    ).to(device)
    model = build_loss(
        config.training['loss_function'],
        encoder=encoder,
        num_targets=physics_model.num_targets,
        embed_dim=config.training['embed_dim'],
        batch_size=config.training['batch_size'],
        loss_args=config.training.get('loss_args', {}),
    ).to(device)
    LOGGER.info(
        f"Profiling model: {model.__class__.__name__} "
        f"(encoder {encoder.__class__.__name__})"
    )
    return model


def _register_model_specification_hooks(model: torch.nn.Module) -> tuple[list[tuple[str, str, str, str, str, str, int]], list[Any]]:
    """Register hooks that collect a layer-by-layer model specification."""
    rows: list[tuple[str, str, str, str, str, str, int]] = []
    module_names = {module: name for name, module in model.named_modules()}
    hooks: list[Any] = []

    lazy_parameter_candidates: set[torch.nn.Module] = set()

    def should_summarize(module: torch.nn.Module) -> bool:
        if module is model or isinstance(module, (torch.nn.ModuleList, torch.nn.Sequential)):
            return False
        if any(parameter.requires_grad for parameter in module.parameters(recurse=False)):
            return True

        # Some layers, including PyTorch Lazy modules and wrappers used by
        # DeepSphere, create their trainable submodules/parameters during the
        # first forward pass.  They have no parameters when hooks are registered,
        # so also hook parameterless leaves and decide whether to print them
        # after the forward pass has materialized any lazy state.
        if not any(module.children()):
            lazy_parameter_candidates.add(module)
            return True
        return False

    def trainable_parameters(module: torch.nn.Module) -> int:
        recurse = module in lazy_parameter_candidates
        return sum(parameter.numel() for parameter in module.parameters(recurse=recurse) if parameter.requires_grad)

    def make_hook(module: torch.nn.Module):
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            parameter_count = trainable_parameters(module)
            if parameter_count == 0:
                return

            rows.append(
                (
                    module_names.get(module, module.__class__.__name__),
                    module.__class__.__name__,
                    _format_tensor_shapes(inputs),
                    _format_tensor_dtypes(inputs),
                    _format_tensor_shapes(output),
                    _format_tensor_dtypes(output),
                    parameter_count,
                )
            )

        return hook

    for module in model.modules():
        if should_summarize(module):
            hooks.append(module.register_forward_hook(make_hook(module)))

    return rows, hooks


def _print_model_specification_table(model: torch.nn.Module, rows: list[tuple[str, str, str, str, str, str, int]]) -> None:
    """Print the collected layer-by-layer model specification table."""
    total_trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    _print_table(
        [
            "Layer",
            "Operation",
            "Input shape(s)",
            "Input dtype(s)",
            "Output shape(s)",
            "Output dtype(s)",
            "Trainable params",
        ],
        [(*row[:6], f"{row[6]:,}") for row in rows],
    )
    print(f"Total trainable parameters: {total_trainable_parameters:,}")


def _format_tensor_shapes(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return str(tuple(value.shape))
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key}: {_format_tensor_shapes(item)}" for key, item in value.items()) + "}"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        shapes = [_format_tensor_shapes(item) for item in value if _contains_tensor(item)]
        return ", ".join(shapes) if shapes else type(value).__name__
    return type(value).__name__


def _format_tensor_dtypes(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return str(value.dtype).removeprefix("torch.")
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key}: {_format_tensor_dtypes(item)}" for key, item in value.items()) + "}"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        dtypes = [_format_tensor_dtypes(item) for item in value if _contains_tensor(item)]
        return ", ".join(dtypes) if dtypes else type(value).__name__
    return type(value).__name__


def _contains_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, Mapping):
        return any(_contains_tensor(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_tensor(item) for item in value)
    return False


def _print_table(headers: list[str], rows: list[tuple[str, ...]]) -> None:
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row, strict=True)]

    def format_row(cells: Sequence[str]) -> str:
        return " | ".join(cell.ljust(width) for cell, width in zip(cells, widths, strict=True))

    print("\nNeural network model specifications:")
    print(format_row(headers))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(format_row(row))
    print()


def modelprofile_from_config(config_path: ConfigPaths, *, stage: str = "all") -> list[torch.Tensor]:
    """Run modelprofile from one or more YAML config files."""
    paths = config_paths(config_path)
    raw_config = load_config(paths)
    return modelprofile(raw_config, stage=stage)


def _profile_stages(
    dataloader: Iterable,
    model: torch.nn.Module | None,
    *,
    stage: str,
    batch_size: int,
    max_batches: int = _MAX_PROFILED_BATCHES,
) -> list[torch.Tensor]:
    """Profile the requested pipeline stages for a bounded number of batches.

    Besides the per-stage profiler report, this measures the wall-clock time of
    the whole batch loop and reports the time per processed example. Per-step
    losses are averaged over the profiling window and returned as a
    single-element list (empty for the loader-only stage).
    """
    from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

    run_forward = stage in ("forward", "backward", "all")
    run_backward = stage in ("backward", "all")
    run_loader_only = stage[0] == 'loader'

    outputs: list[torch.Tensor] = []
    prof_schedule = schedule(wait=2, warmup=2, active=5, repeat=1)

    profiler_activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        profiler_activities.append(ProfilerActivity.CUDA)

    specification_rows: list[tuple[str, str, str, str, str, str, int]] = []
    specification_hooks: list[Any] = []
    if model is not None:
        specification_rows, specification_hooks = _register_model_specification_hooks(model)
        # Backpropagation needs the training-mode forward path, matching train().
        model.train(run_backward)
    should_print_specification = model is not None

    iterator = iter(dataloader)
    num_batches = 0
    loss_sums: torch.Tensor | None = None
    start_time = time.perf_counter()
    with profile(
        activities=profiler_activities,
        schedule=prof_schedule,
        on_trace_ready=tensorboard_trace_handler("./torch_profiler_logs"),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for _batch_count in range(max_batches):
            with torch.profiler.record_function("stage/loader"):
                try:
                    maps, weights, labels, _indices = next(iterator)
                except StopIteration:
                    break
            
            if run_loader_only:
                torch.cuda.synchronize()

            LOGGER.debug(
                "Batch encoder input shapes=%s size=%.2f MB",
                _format_tensor_shapes(maps),
                sum(m.numel() * m.itemsize for m in iter_tensors(maps)) / 1024**2,
            )

            if run_backward:
                with torch.profiler.record_function("stage/forward"):
                    loss = model(maps, weights, labels)
                with torch.profiler.record_function("stage/backward"):
                    loss.backward()
                model.zero_grad(set_to_none=True)
            elif run_forward:
                with torch.no_grad(), torch.profiler.record_function("stage/forward"):
                    loss = model(maps, weights, labels)
                torch.cuda.synchronize()

            if run_forward or run_backward:
                # Accumulate the loss on device, as training_multi does, so the
                # batch loop does not transfer a loss to the host every step.
                detached_loss = loss.detach()
                loss_sums = detached_loss if loss_sums is None else loss_sums + detached_loss

            if should_print_specification:
                for handle in specification_hooks:
                    handle.remove()
                _print_model_specification_table(model, specification_rows)
                should_print_specification = False

            num_batches += 1
            prof.step()

        # No per-batch synchronisation: measure the total wall-clock time of the
        # whole loop. A single final synchronisation flushes any queued device
        # work so the measured total includes it.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    total_time = time.perf_counter() - start_time

    # Average the per-step losses over the profiling window, like training_multi.
    mean_loss = (
        loss_sums / num_batches
        if loss_sums is not None and num_batches > 0
        else None
    )
    if mean_loss is not None:
        outputs.append(mean_loss.detach().cpu())

    print_profiler_stats(prof)

    if mean_loss is not None:
        print(f"Average loss over {num_batches} batches: {mean_loss.item():.6e}")

    num_examples = batch_size * num_batches
    if num_examples > 0:
        print(
            f"Total time: {total_time:.3f} s for {num_examples} examples "
            f"({total_time / num_examples * 1000:.3f} ms/example)"
        )
    else:
        print("Total time: no batches were processed.")

    return outputs


def _coerce_config(config_or_path: ConfigPaths | Mapping[str, Any] | Config) -> Config:
    if isinstance(config_or_path, Config):
        return config_or_path
    if not isinstance(config_or_path, Mapping):
        paths = config_paths(config_or_path)
        return Config.from_mapping(load_config(paths))
    return Config.from_mapping(config_or_path)
