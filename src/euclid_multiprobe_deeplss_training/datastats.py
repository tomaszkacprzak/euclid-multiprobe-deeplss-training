"""Dataset statistics command for DeepLSS training records."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from euclid_multiprobe_deeplss_training.dataloaders import OntheflyPipeline
from euclid_multiprobe_deeplss_training.networks.smoothing import NestChannelScalecut

from .training import load_physics_model_class
from .utils.config import Config, ConfigPaths, config_paths, load_config, load_pixel_file
from .utils.logger import get_logger

LOGGER = get_logger(__file__)

@dataclass(slots=True)
class BatchChannelStats:
    """Per-feature summary values for one input batch."""

    split: str
    count: torch.Tensor
    minimum: torch.Tensor
    maximum: torch.Tensor
    total: torch.Tensor
    sum_squares: torch.Tensor
    feature_names: list[str] | None = None


def datastats(config_or_path: ConfigPaths | Mapping[str, Any] | Config) -> list[BatchChannelStats]:
    """Print per-channel input-map and per-label statistics for one full training epoch."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    LOGGER.info(f'Using device: {device}')
    config = _coerce_config(config_or_path)

    physics_model_class = load_physics_model_class(config.training['physics_model'])
    physics_model = physics_model_class(config.forward_model,
                        scalers=True,
                        device=device,
                        nside=config.forward_model["analysis"]["n_side"],
                        indices_pixels=load_pixel_file(config.forward_model)[0],
                        **config.training.get('physics_model_args', {})).to(device)

    smoothing_model = NestChannelScalecut(nside=config.forward_model["analysis"]["n_side"],
                        nside_base=config.forward_model["analysis"]["n_side_down"],
                        nside_lower=[min(512, config.forward_model["analysis"]["n_side"])] * physics_model.num_channels,
                        operator="mean").to(device)

    loader = OntheflyPipeline(
        webds_pattern=config.training['records_pattern'],
        batch_size=config.training['batch_size'],
        physics_model=physics_model,
        smoother=smoothing_model,
        num_workers=config.training['num_workers'],
        device=device,
    )

    batch_stats: list[BatchChannelStats] = []
    batch_label_stats: list[BatchChannelStats] = []
    LOGGER.info('Collecting stats for training loader')
    map_stats, label_stats = _collect_loader_stats(loader, split="train")
    batch_stats.extend(map_stats)
    batch_label_stats.extend(label_stats)
    print("Map channel statistics:")
    _print_feature_stats(_combine_batch_stats(batch_stats), feature_name="channel")
    print("Label statistics:")
    _print_feature_stats(_combine_batch_stats(batch_label_stats), feature_name="label")

    return batch_stats


def datastats_from_config(config_path: ConfigPaths) -> list[BatchChannelStats]:
    """Run datastats from a YAML config file."""
    paths = config_paths(config_path)
    raw_config = load_config(paths)
    return datastats(raw_config)


def _collect_loader_stats(dataloader: Iterable, *, split: str) -> tuple[list[BatchChannelStats], list[BatchChannelStats]]:
    map_stats = []
    label_stats = []
    batch_count = 0

    from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

    data_iter = iter(dataloader)
    try:
        maps, _weights, labels, inds = next(data_iter)
    except StopIteration:
        return map_stats, label_stats

    channels = list(maps.unbind(dim=-1)) if isinstance(maps, torch.Tensor) else maps
    LOGGER.debug(f'Batch {batch_count} map shapes={[tuple(m.shape) for m in channels]}')
    LOGGER.debug(f'Batch {batch_count} labels shape={labels.shape} size={labels.numel()*labels.itemsize/1024**2:.2f} MB')
    LOGGER.debug(f'Batch {batch_count} inds shape={inds.shape} size={inds.numel()*inds.itemsize/1024**2:.2f} MB')

    map_stats.append(_summarize_maps(maps, split=split))
    label_stats.append(_summarize_labels(labels, split=split))
    batch_count += 1

    print('maps devices =', [m.device for m in channels])
    print('labels.device =', labels.device)

    fname = 'maps_batch_1.npz'
    np.savez(fname, **{f'channel_{i}': m.detach().cpu().numpy() for i, m in enumerate(channels)})
    LOGGER.info(f'Saved maps to {fname}')

    prof_schedule = schedule(
        wait=2,
        warmup=2,
        active=5,
        repeat=1,
    )

    profiler_activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        profiler_activities.append(ProfilerActivity.CUDA)

    with profile(
        activities=profiler_activities,
        schedule=prof_schedule,
        on_trace_ready=tensorboard_trace_handler("./torch_profiler_logs"),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:

        time_start = time.time()
        for maps, _weights, labels, _inds in data_iter:

            channels = list(maps.unbind(dim=-1)) if isinstance(maps, torch.Tensor) else maps
            LOGGER.debug(f'Batch {batch_count:>4d} map shapes={[tuple(m.shape) for m in channels]}')
            LOGGER.debug(f'Batch {batch_count:>4d} labels shape={labels.shape} size={labels.numel()*labels.itemsize/1024**2:.2f} MB')

            if batch_count % 10 == 0:

                time_diff = time.time() - time_start
                LOGGER.info(f'Batch {batch_count:>4d}, num_examples_per_second: {batch_count * dataloader.batch_size / time_diff:.2f}')

            map_stats.append(_summarize_maps(maps, split=split))
            label_stats.append(_summarize_labels(labels, split=split))
            batch_count += 1

            if any(m.is_cuda for m in channels):
                torch.cuda.synchronize()
            prof.step()

    print_profiler_stats(prof)

    return map_stats, label_stats


def print_profiler_stats(prof: Any, num_rows=20):

    events = prof.key_averages()

    def ms(us):
        return us / 1000.0


    def event_attr(evt, name, default=0):
        return getattr(evt, name, default)

    events = list(prof.key_averages())

    events = sorted(
        events,
        key=lambda e: event_attr(e, "self_device_time_total", 0),
        reverse=True,
    )

    total_self_device = sum(
        event_attr(e, "self_device_time_total", 0)
        for e in events
    )

    for i, evt in enumerate(events[:num_rows], start=1):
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


def _summarize_maps(maps: torch.Tensor | list[torch.Tensor], *, split: str) -> BatchChannelStats:
    """Summarize each channel independently, separating real/imaginary parts."""

    channels = maps.unbind(dim=-1) if isinstance(maps, torch.Tensor) else maps
    summaries = []
    names = []
    for index, channel in enumerate(channels):
        if channel.is_complex():
            components = ((f"{index}_real", channel.real), (f"{index}_imag", channel.imag))
        else:
            components = ((str(index), channel),)
        for name, values in components:
            summaries.append(_summarize_feature_values(values.reshape(1, -1), split=split))
            names.append(name)
    return BatchChannelStats(
        split=split,
        **{
            field: torch.cat([getattr(item, field) for item in summaries])
            for field in ("count", "minimum", "maximum", "total", "sum_squares")
        },
        feature_names=names,
    )


def _summarize_labels(labels: torch.Tensor, *, split: str) -> BatchChannelStats:

    label_values = _flatten_by_final_dimension(labels)
    return _summarize_feature_values(label_values, split=split)


def _summarize_feature_values(feature_values: torch.Tensor, *, split: str) -> BatchChannelStats:
    if feature_values.shape[1] == 0:
        raise ValueError("Cannot calculate statistics for empty feature vectors.")

    values = feature_values.to(torch.float64)
    feature_min = values.min(dim=1).values.detach().cpu()
    feature_max = values.max(dim=1).values.detach().cpu()
    feature_total = values.sum(dim=1).detach().cpu()
    feature_sum_squares = torch.sum(values * values, dim=1).detach().cpu()
    feature_count = torch.full((values.shape[0],), values.shape[1], dtype=torch.float64)

    return BatchChannelStats(
        split=split,
        count=feature_count,
        minimum=feature_min,
        maximum=feature_max,
        total=feature_total,
        sum_squares=feature_sum_squares,
    )


def _flatten_by_final_dimension(values: torch.Tensor) -> torch.Tensor:

    assert values.ndim >= 1, f'Unsupported number of dimensions: {values.ndim}'
    features_first = values.movedim(-1, 0)
    return features_first.reshape(features_first.shape[0], -1)


def _flatten_by_channel(maps: torch.Tensor) -> torch.Tensor:

    assert maps.ndim == 3, f'Unsupported number of dimensions: {maps.ndim}'
    return _flatten_by_final_dimension(maps)


def _combine_batch_stats(batch_stats: list[BatchChannelStats]) -> BatchChannelStats | None:
    if not batch_stats:
        return None
    return BatchChannelStats(
        split="all",
        count=torch.stack([item.count for item in batch_stats]).sum(dim=0),
        minimum=torch.stack([item.minimum for item in batch_stats]).min(dim=0).values,
        maximum=torch.stack([item.maximum for item in batch_stats]).max(dim=0).values,
        total=torch.stack([item.total for item in batch_stats]).sum(dim=0),
        sum_squares=torch.stack([item.sum_squares for item in batch_stats]).sum(dim=0),
        feature_names=batch_stats[0].feature_names,
    )


def _print_feature_stats(stats: BatchChannelStats | None, *, feature_name: str) -> None:
    if stats is None:
        print("No input batches found.")
        return

    mean = stats.total / stats.count
    variance = (stats.sum_squares / stats.count) - (mean * mean)
    std = torch.sqrt(torch.clamp(variance, min=0.0))

    for feature in range(stats.count.numel()):
        feature_label = stats.feature_names[feature] if stats.feature_names is not None else str(feature)
        print(
            f"{feature_name}={feature_label:>3s}, "
            f"min ={stats.minimum[feature].item(): 10.10e}, "
            f"max ={stats.maximum[feature].item(): 10.10e}, "
            f"mean={mean[feature].item(): 10.10e}, "
            f"std ={std[feature].item(): 10.10e}"
        )


def _print_channel_stats(stats: BatchChannelStats | None) -> None:
    _print_feature_stats(stats, feature_name="channel")


def _coerce_config(config_or_path: ConfigPaths | Mapping[str, Any] | Config) -> Config:
    if isinstance(config_or_path, Config):
        return config_or_path
    if not isinstance(config_or_path, Mapping):
        paths = config_paths(config_or_path)
        return Config.from_mapping(load_config(paths))
    return Config.from_mapping(config_or_path)
