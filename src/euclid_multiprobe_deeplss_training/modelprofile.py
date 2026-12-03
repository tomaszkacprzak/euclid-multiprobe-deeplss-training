"""Stage profiling command for DeepLSS training records."""

from __future__ import annotations

import time
import types
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from euclid_multiprobe_deeplss_training.dataloaders import OntheflyPipeline
from euclid_multiprobe_deeplss_training.networks.builder import build_encoder, build_loss

from .training import iter_tensors, load_physics_model_class
from .utils.config import Config, ConfigPaths, config_paths, load_config, load_pixel_file
from .utils.logger import get_logger

LOGGER = get_logger(__file__)

_MAX_PROFILED_BATCHES = 100
_STAGE_PREFIX = "stage/"


def modelprofile(
    config_or_path: ConfigPaths | Mapping[str, Any] | Config,
    *,
    device: torch.device | str | None = None,
) -> None:
    """Profile the loader, forward and backward stages over dataset batches.

    Every stage is always profiled and the only output is the torch profiler
    report. Multi-model configurations are rejected; profiling is only
    supported for the single-model layout used by ``train``.
    """
    config = _coerce_config(config_or_path)
    _require_single_model_config(config)

    device = _resolve_device(device)
    LOGGER.info(f"Using device: {device}")

    physics_model, indices = _build_physics_model(config, device)

    loader = OntheflyPipeline(
        webds_pattern=config.training['records_pattern'],
        batch_size=config.training['batch_size'],
        physics_model=physics_model,
        smoother=None,
        downsampler=None,
        num_workers=config.training['num_workers'],
        device=device,
    )

    model = _build_model(config, physics_model, indices, loader, device)

    _profile_stages(loader, model)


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


def _format_tensor_shapes(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return str(tuple(value.shape))
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key}: {_format_tensor_shapes(item)}" for key, item in value.items()) + "}"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        shapes = [_format_tensor_shapes(item) for item in value if _contains_tensor(item)]
        return ", ".join(shapes) if shapes else type(value).__name__
    return type(value).__name__


def _contains_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, Mapping):
        return any(_contains_tensor(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_tensor(item) for item in value)
    return False


def modelprofile_from_config(config_path: ConfigPaths) -> None:
    """Run modelprofile from one or more YAML config files."""
    paths = config_paths(config_path)
    raw_config = load_config(paths)
    return modelprofile(raw_config)


def _merge_stage_events(events: Sequence[Any]) -> Any:
    """Combine the profiler rows that ``key_averages`` produced for one stage.

    ``EventList.key_averages`` groups events by ``(key, node_id, device_type,
    is_legacy, is_user_annotation)``. A ``record_function`` range that wraps
    CUDA work therefore yields two rows with the same name: a CPU-side
    ``user_annotation`` carrying the CPU time and memory, and a GPU-side
    ``gpu_user_annotation`` carrying the device time. The two rows populate
    disjoint fields, so taking the per-field maximum yields the complete stage
    entry without double counting the device time.
    """

    def event_attr(evt: Any, name: str, default: Any = 0) -> Any:
        return getattr(evt, name, default)

    def max_attr(name: str) -> Any:
        return max(event_attr(evt, name, 0) for evt in events)

    return types.SimpleNamespace(
        key=event_attr(events[0], "key", "<unknown>"),
        self_device_time_total=max_attr("self_device_time_total"),
        device_time_total=max_attr("device_time_total"),
        cpu_time_total=max_attr("cpu_time_total"),
        self_cpu_time_total=max_attr("self_cpu_time_total"),
        count=max_attr("count"),
        cpu_memory_usage=max_attr("cpu_memory_usage"),
        self_cpu_memory_usage=max_attr("self_cpu_memory_usage"),
        device_memory_usage=max_attr("device_memory_usage"),
        self_device_memory_usage=max_attr("self_device_memory_usage"),
    )


def print_profiler_stats(prof: Any, num_rows: int = 20) -> None:
    """Print per-event profiler statistics.

    Every ``stage/`` entry is always printed, independently of its execution
    time, so the custom stage ranges are never hidden by the top-``num_rows``
    cutoff. The CPU and device rows of each stage are merged into one entry.
    Afterwards the heaviest remaining events by self device time are printed.
    """

    def ms(us: float) -> float:
        return us / 1000.0

    def event_attr(evt: Any, name: str, default: Any = 0) -> Any:
        return getattr(evt, name, default)

    events = list(prof.key_averages())
    total_self_device = sum(
        event_attr(e, "self_device_time_total", 0) for e in events
    )

    def is_stage(evt: Any) -> bool:
        return str(event_attr(evt, "key", "")).startswith(_STAGE_PREFIX)

    stage_groups: dict[str, list[Any]] = {}
    for evt in events:
        if is_stage(evt):
            stage_groups.setdefault(str(event_attr(evt, "key", "")), []).append(evt)

    stage_events = sorted(
        (_merge_stage_events(group) for group in stage_groups.values()),
        key=lambda e: event_attr(e, "self_device_time_total", 0),
        reverse=True,
    )
    other_events = sorted(
        (e for e in events if not is_stage(e)),
        key=lambda e: event_attr(e, "self_device_time_total", 0),
        reverse=True,
    )

    for i, evt in enumerate(stage_events + other_events[:num_rows], start=1):
        self_device = event_attr(evt, "self_device_time_total", 0)
        device_total = event_attr(evt, "device_time_total", 0)

        pct = (
            100.0 * self_device / total_self_device
            if total_self_device > 0
            else 0.0
        )

        print(f"\n================================================================ Event #{i}")
        print(f"Name: {event_attr(evt, 'key', '<unknown>')}")
        print()
        print(f"Self device: {ms(self_device):.3f} ms")
        print(f"Self device %: {pct:.2f}%")
        print(f"Device total: {ms(device_total):.3f} ms")
        print(f"CPU total: {ms(event_attr(evt, 'cpu_time_total', 0)):.3f} ms")
        print(f"Self CPU: {ms(event_attr(evt, 'self_cpu_time_total', 0)):.3f} ms")
        print(f"Calls: {event_attr(evt, 'count', 0)}")
        print(f"CPU mem: {event_attr(evt, 'cpu_memory_usage', 0) / 1024**2:.2f} MB")
        print(f"Self CPU mem: {event_attr(evt, 'self_cpu_memory_usage', 0) / 1024**2:.2f} MB")
        print(f"Device mem: {event_attr(evt, 'device_memory_usage', 0) / 1024**2:.2f} MB")
        print(f"Self device mem: {event_attr(evt, 'self_device_memory_usage', 0) / 1024**2:.2f} MB")

    print()


def _profile_stages(
    dataloader: Iterable,
    model: torch.nn.Module,
    *,
    max_batches: int = _MAX_PROFILED_BATCHES,
) -> None:
    """Profile the loader, forward and backward stages for a bounded number of batches."""
    from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

    prof_schedule = schedule(wait=2, warmup=2, active=5, repeat=1)

    profiler_activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        profiler_activities.append(ProfilerActivity.CUDA)

    # Backpropagation needs the training-mode forward path, matching train().
    model.train(True)

    iterator = iter(dataloader)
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

            with torch.profiler.record_function("stage/forward"):
                loss = model(maps, weights, labels)

            with torch.profiler.record_function("stage/backward"):
                loss.backward()

            model.zero_grad(set_to_none=True)

            if any(m.is_cuda for m in iter_tensors(maps)):
                torch.cuda.synchronize()

            prof.step()

    print_profiler_stats(prof)


def _coerce_config(config_or_path: ConfigPaths | Mapping[str, Any] | Config) -> Config:
    if isinstance(config_or_path, Config):
        return config_or_path
    if not isinstance(config_or_path, Mapping):
        paths = config_paths(config_or_path)
        return Config.from_mapping(load_config(paths))
    return Config.from_mapping(config_or_path)
