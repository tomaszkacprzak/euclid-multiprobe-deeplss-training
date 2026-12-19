"""Train independent encoders on each batch from one shared physics pipeline.

Use ``train`` or ``train_from_config`` as in :mod:`.training`, with model
specifications in ``training.encoder_models``. Each specification has a unique
``name`` and encoder/loss/learning-rate settings. Epochs, steps, data, gradient
clipping, validation and checkpoint schedules come from the shared training
section. Models update sequentially on each batch, on the same device/rank.

Outputs live in ``<checkpoint_dir>/<tag>/<name>``; the physics model shares
``<checkpoint_dir>/<tag>/smoothers``. To resume all models, set
``resume_from_checkpoint`` to the group directory or a mapping from every
model name to its checkpoint file. All checkpoints must have the same step.
If the resume path or any model checkpoint is missing, a warning is logged
and all models start from scratch, using the normal fresh-run output cleanup.
As in the single-model trainer, ``max_steps`` counts steps in this invocation
and resuming does not restore the iterable dataset position. The train/validation
file split and the shard order come from ``training.seed``, so they are the
same in every invocation. Training-set diagnostics read from their own loader
so that they never touch the stream the training loop consumes.
Losses are averaged over reporting windows and across ranks every 10 global
steps. Windows span epochs; after resuming they contain only new steps, and
an unfinished final window is not recorded. Tensor statistics are logged at
reporting steps through step 100. Rank zero samples I/O every 100 steps and
gradient diagnostics every 1000 steps when W&B is active.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import wandb
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_

from . import training as single
from .networks.losses import MSEModel
from .optimizer_recipes import build_optimizer_scheduler, resolve_optimizer_config
from .utils.config import Config, ConfigPaths, config_paths, load_config
from .utils.logger import get_logger

LOGGER = get_logger(__file__)
TrainingConfig = Config

_LOSS_LOG_EVERY_STEPS = 20
_IO_STATS_EVERY_STEPS = 1000
_GRADIENT_STATS_EVERY_STEPS = 1000

_MODEL_KEYS = {
    "name", "encoder_name", "embed_dim", "encoder_args",
    "optimizer", "learning_rate", "loss_function", "loss_args",
}


def _coerce_config(config_or_path: ConfigPaths | Mapping[str, Any] | Config) -> Config:
    """Resolve configuration without changing the caller's mappings."""
    config = Config.from_mapping(asdict(single._coerce_config(config_or_path)))
    config.training.setdefault("grad_clip_max_norm", 1.0)
    config.training.setdefault("use_ddp", True)
    config.training.setdefault("ddp_backend", None)
    config.training.setdefault("num_validation_examples", 1000)
    config.training.setdefault("tag", "multi-model")
    resume = config.training.get("resume_from_checkpoint")
    if isinstance(resume, Path):
        config.training["resume_from_checkpoint"] = str(resume)
    elif isinstance(resume, Mapping):
        config.training["resume_from_checkpoint"] = {
            name: str(path) if isinstance(path, Path) else path for name, path in resume.items()
        }
    return config


def _model_configs(config: Config) -> dict[str, Config]:
    """Resolve model settings and resume paths before touching run outputs."""
    specifications = config.training.get("encoder_models")
    if not isinstance(specifications, list) or not specifications:
        raise ValueError("training.encoder_models must be a non-empty list of model specifications.")

    configs = {}
    for specification in specifications:
        if not isinstance(specification, Mapping):
            raise TypeError("Each encoder_models entry must be a mapping.")
        name = specification.get("name")
        if (
            not isinstance(name, str) or not name.strip()
            or name in {".", "..", "smoothers", "config.yaml"}
            or "/" in name or "\\" in name
        ):
            raise ValueError(f"Each encoder model needs a safe, non-empty directory name; got {name!r}.")
        if name in configs:
            raise ValueError(f"Duplicate encoder model name: {name!r}.")
        unsupported = set(specification) - _MODEL_KEYS
        if unsupported:
            raise ValueError(
                f"Unsupported settings for encoder model {name!r}: {sorted(unsupported)}. "
                "Data, physics and training schedules must be configured in the shared training section."
            )

        training = deepcopy(config.training)
        training.pop("encoder_models")
        training.update(deepcopy(dict(specification)))
        # Do not inherit encoder-specific arguments from a merged single-model
        # base config (e.g. nested-transformer arguments for a corrs encoder).
        for key in ("encoder_args", "loss_args"): # empth dict defaults
            training[key] = deepcopy(specification.get(key, {}))
            if not isinstance(training[key], Mapping):
                raise TypeError(f"{key} for encoder model {name!r} must be a mapping.")
        for key in ("encoder_name", "loss_function"): # required
            if training.get(key) is None:
                raise ValueError(f"Missing {key!r} for encoder model {name!r}.")
        # The optimizer block is per-model; fall back to the historical
        # learning_rate only when no optimizer block is supplied.
        optimizer_source = specification.get("optimizer")
        legacy_learning_rate = specification.get("learning_rate")
        if optimizer_source is not None:
            training["optimizer"] = resolve_optimizer_config(
                optimizer_source,
                context=f"encoder model {name!r}",
            )
        elif legacy_learning_rate is not None:
            training["optimizer"] = resolve_optimizer_config(
                None,
                legacy_learning_rate=legacy_learning_rate,
                context=f"encoder model {name!r}",
            )
        elif config.training.get("optimizer") is not None:
            training["optimizer"] = resolve_optimizer_config(
                config.training["optimizer"],
                context=f"encoder model {name!r}",
            )
        else:
            training["optimizer"] = resolve_optimizer_config(
                None,
                legacy_learning_rate=config.training.get("learning_rate"),
                context=f"encoder model {name!r}",
            )
        for key in ("embed_dim",): # optional, set to None
            training[key] = deepcopy(specification.get(key, None))
        training["tag"] = str(Path(config.training["tag"]) / name)
        if config.training.get("wandb_run_name"):
            training["wandb_run_name"] = f"{config.training['wandb_run_name']}/{name}"
        configs[name] = Config.from_mapping({
            "forward_model": deepcopy(config.forward_model),
            "training": training,
            "likelihood": deepcopy(config.likelihood),
        })

    resume = config.training.get("resume_from_checkpoint")
    if isinstance(resume, Mapping):
        if set(resume) != set(configs) or not all(resume.values()):
            raise ValueError("resume_from_checkpoint must provide a checkpoint for every encoder model.")
        paths = {name: Path(path) for name, path in resume.items()}
    elif resume:
        resume_path = Path(resume)
        if resume_path.is_dir():
            paths = {name: single._latest_checkpoint_path(resume_path / name) for name in configs}
        elif not resume_path.exists():
            LOGGER.warning(
                f"Resume checkpoint path does not exist: {resume_path}. "
                "Starting all encoder models from scratch."
            )
            paths = {}
        elif len(configs) == 1:
            paths = {next(iter(configs)): resume_path}
        else:
            raise ValueError(
                "For multiple encoders, resume_from_checkpoint must be a group directory "
                "or a mapping of model names to checkpoint files."
            )
    else:
        paths = {}

    missing = {name: path for name, path in paths.items() if not path.is_file()}
    if missing:
        missing_paths = ", ".join(f"{name!r}: {path}" for name, path in missing.items())
        LOGGER.warning(
            f"Resume checkpoints are missing ({missing_paths}). "
            "Starting all encoder models from scratch."
        )
        paths = {}
    if resume and not paths:
        config.training["resume_from_checkpoint"] = None

    for name, model_config in configs.items():
        path = paths.get(name)
        model_config.training["resume_from_checkpoint"] = str(path) if path is not None else None
    return configs


def init_wandb(config: Config, wandb_info: Mapping[str, Any] | None = None):
    """Create an independent run and keep every model's run active together."""
    settings = config.training
    if not settings.get("use_wandb", True) or settings.get("wandb_mode") == "disabled":
        return None
    info = dict(wandb_info or {})
    project = info.get("project") or settings.get("wandb_project")
    if not project:
        return None
    kwargs = {
        "project": project,
        "entity": info.get("entity") or settings.get("wandb_entity"),
        "name": settings.get("wandb_run_name") or settings["tag"],
        "mode": settings.get("wandb_mode") or "offline",
        "config": asdict(config),
        "reinit": "create_new",
        "settings": wandb.Settings(x_stats_sampling_interval=0.5),
    }
    if info.get("id") is not None:
        kwargs.update(id=info["id"], resume="allow")
        if info.get("name") is not None and not settings.get("wandb_run_name"):
            kwargs["name"] = info["name"]
    return wandb.init(**kwargs)


@torch.no_grad()
def evaluate(
    models: Mapping[str, nn.Module],
    dataloader,
    device: torch.device | str,
    num_examples: int = 10000,
    predictions_paths: Mapping[str, str | Path | None] | None = None,
) -> dict[str, dict[str, Any] | None]:
    """Evaluate all models on the same physics realizations in one stream pass.

    Each model's metrics include ``residual_std``, one standard deviation of the
    target-minus-prediction residuals per target parameter.
    """
    models = {name: single._unwrap_parallel_module(model) for name, model in models.items()}
    if not models:
        return {}
    for model in models.values():
        model.eval()
    losses = {name: [] for name in models}
    prediction_losses = {name: [] for name in models}
    prediction_batches = {name: [] for name in models}
    target_batches = []
    examples_seen = 0
    for inputs, weights, targets, _indices in dataloader:
        inputs = single.move_to_device(inputs, device)
        weights = single.move_to_device(weights, device)
        targets = targets.to(device=device, dtype=torch.float32)
        for name, model in models.items():
            # Rebuild containers for every call: preprocessing may replace
            # channel-list entries. Tensor storage and channel dtypes stay shared.
            if type(model) is not MSEModel:
                # Other losses (including subclasses with custom forward logic)
                # still need their configured loss pass before prediction.
                loss = float(model(
                    single.move_to_device(inputs, device), single.move_to_device(weights, device), targets,
                ).detach().cpu())
            predictions = model.predict(single.move_to_device(inputs, device), single.move_to_device(weights, device))
            prediction_loss = float(F.mse_loss(predictions, targets).detach().cpu())
            if type(model) is MSEModel:
                loss = prediction_loss
            losses[name].append(loss)
            prediction_losses[name].append(prediction_loss)
            prediction_batches[name].append(predictions.detach().cpu())
        target_batches.append(targets.detach().cpu())
        examples_seen += targets.shape[0]
        if examples_seen >= num_examples:
            break

    metrics = {}
    for name in models:
        if not losses[name]:
            metrics[name] = None
            continue
        LOGGER.debug(f"Evaluation statistics for {name}")
        single._print_evaluation_statistics(target_batches, prediction_batches[name])
        path = (predictions_paths or {}).get(name)
        if path is not None:
            single._save_evaluation_predictions(path, target_batches, prediction_batches[name])
        metrics[name] = {
            "loss": sum(losses[name]) / len(losses[name]),
            "prediction_loss": sum(prediction_losses[name]) / len(prediction_losses[name]),
            "residual_std": single._residual_standard_deviations(target_batches, prediction_batches[name]),
        }
    return metrics


@dataclass
class _ModelState:
    config: Config
    encoder: nn.Module
    model_loss: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler | None
    checkpoint_dir: Path | None
    train_losses: list[float] = field(default_factory=list)
    validation_losses: list[float] = field(default_factory=list)
    run: Any = None
    wandb_info: dict[str, Any] | None = None


def _exclude_static_ddp_buffers(model: nn.Module) -> set[str]:
    """Exclude fixed Nestcorr geometry from DDP broadcasts, keeping checkpoint keys.

    Nestcorr's buffers describe geometry loaded identically on every rank.
    BatchNorm and running-median buffers outside the correlator remain under
    DDP's normal synchronization. Match tensor identities to handle aliases
    and modules registered at more than one path.
    """
    from nestcorr.nestcorr import NestcorrBase

    geometry_buffer_ids = {
        id(buffer)
        for module in model.modules()
        if isinstance(module, NestcorrBase)
        for buffer in module.buffers()
    }
    names = {name for name, buffer in model.named_buffers() if id(buffer) in geometry_buffer_ids}
    if names:
        ignored = set(getattr(model, "_ddp_params_and_buffers_to_ignore", ()))
        # PyTorch exposes selective exclusion through this internal helper;
        # disabling all buffer broadcasts would also affect running statistics.
        DDP._set_params_and_buffers_to_ignore_for_model(model, ignored | names)
    return names


def _save_checkpoints(states: Mapping[str, _ModelState], step: int, *, include_step: bool) -> None:
    for state in states.values():
        if state.checkpoint_dir is None:
            continue
        paths = [single._latest_checkpoint_path(state.checkpoint_dir)]
        if include_step:
            paths.append(single._step_checkpoint_path(state.checkpoint_dir, step))
        for path in paths:
            single.save_checkpoint(
                path, state.model_loss, state.optimizer, step, state.config,
                state.train_losses, state.validation_losses, state.wandb_info,
                scheduler=state.scheduler,
            )
        if state.run is not None:
            state.run.log({"Checkpoint/saved": 1, "Checkpoint/path": str(paths[-1]), "step": step}, step=step)


def _validate_models(states, loader_validation, loader_training_eval, physics_model, device, step, num_examples):
    """Run shared validation and the optional W&B training diagnostics.

    ``loader_training_eval`` must not be the loader the training loop iterates:
    with persistent workers, iterating a DataLoader again resets its one shared
    iterator, which would restart the training stream at every validation.
    """
    validation_paths = {
        name: single._evaluation_predictions_path(state.config, step) if state.checkpoint_dir is not None else None
        for name, state in states.items()
    }
    metrics = evaluate(
        {name: state.model_loss for name, state in states.items()}, loader_validation, device,
        num_examples=num_examples, predictions_paths=validation_paths,
    )
    logged_states = {
        name: state for name, state in states.items()
        if state.run is not None and metrics[name] is not None
    }
    training_paths = {
        name: single._training_evaluation_predictions_path(state.config, step) if state.checkpoint_dir is not None else None
        for name, state in logged_states.items()
    }
    if logged_states:
        evaluate(
            {name: state.model_loss for name, state in logged_states.items()}, loader_training_eval, device,
            num_examples=num_examples, predictions_paths=training_paths,
        )
    for name, state in states.items():
        model_metrics = metrics[name]
        if model_metrics is None:
            continue
        state.validation_losses.append(model_metrics["loss"])
        if state.run is None:
            continue
        validation_log: dict[str, Any] = {
            "Validation/loss": model_metrics["loss"],
            "Validation/prediction_loss": model_metrics["prediction_loss"],
            "step": step,
            "learning_rate": state.optimizer.param_groups[0]["lr"],
        }
        for parameter_name, residual_std in zip(
            single.parameter_names_from_physics_model(physics_model), model_metrics["residual_std"], strict=True,
        ):
            validation_log[f"Validation/residual_std_{parameter_name}"] = residual_std
        state.run.log(validation_log, step=step)
        plots = {}
        for key, path, plotter in (
            ("Plots/targets_vs_predictions", validation_paths[name], single.plot_evaluation_file),
            ("Plots/targets_vs_predictions_training", training_paths[name], single.plot_evaluation_file),
            ("Plots/prediction_differences", validation_paths[name], single.plot_difference_file),
            ("Plots/prediction_differences_training", training_paths[name], single.plot_difference_file),
        ):
            if path is not None and path.exists():
                import matplotlib.pyplot as plt

                figure = plotter(path, single.parameter_names_from_physics_model(physics_model))
                try:
                    plots[key] = wandb.Image(figure)
                finally:
                    plt.close(figure)
        if plots:
            state.run.log(plots, step=step)


def train(
    config_or_path: ConfigPaths | Mapping[str, Any] | Config,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Train every encoder in lockstep, returning independent results by name."""
    from .loaders.dataloaders import OntheflyPipeline
    from .networks.builder import build_encoder, build_loss

    config = _coerce_config(config_or_path)
    configs = _model_configs(config)
    settings = config.training
    ddp_enabled, rank, world_size, local_rank, device = single._setup_ddp(
        config, device if device is not None else settings.get("device"),
    )
    states: dict[str, _ModelState] = {}
    try:
        LOGGER.info(f"Tag: {settings['tag']}; models: {list(configs)}; device: {device}")
        LOGGER.info(f"DDP enabled: {ddp_enabled}, rank={rank}, local_rank={local_rank}, world_size={world_size}")
        checkpoint_dir = Path(settings["checkpoint_dir"]) / settings["tag"] if settings["checkpoint_dir"] else None
        if single._is_main_process():
            single._prepare_checkpoint_dir(config)
            single._write_reproducibility_config(checkpoint_dir, config)
            for model_config in configs.values():
                model_dir = single._prepare_checkpoint_dir(model_config)
                single._write_reproducibility_config(model_dir, model_config)
        single._ddp_barrier()

        LOGGER.info(f"CUDA available: {torch.cuda.is_available()}; device count: {torch.cuda.device_count()}")
        for index in range(torch.cuda.device_count()):
            LOGGER.info(f"Device {index}: {torch.cuda.get_device_name(index)}")
        torch.set_float32_matmul_precision("high")
        LOGGER.info(f"Matmul precision: {torch.get_float32_matmul_precision()}")

        indices_pixels, _, _, _ = single.load_pixel_file(config.forward_model)
        nside = config.forward_model["analysis"]["n_side"]
        physics_class = single.load_physics_model_class(settings["physics_model"])
        physics_args = dict(settings.get("physics_model_args", {}))
        if settings["physics_model"] == "onthefly_linear_shear":
            physics_args["smoothers_dir"] = checkpoint_dir / "smoothers" if checkpoint_dir is not None else None
        
        # Match the single-model trainer's stochastic physics seed.
        physics_model = physics_class(
            config.forward_model, 
            device=device, 
            seed=int(time.time()),
            nside=nside, 
            indices_pixels=indices_pixels, 
            **physics_args,
        ).to(device)
        
        loader_kwargs = {
            "webds_pattern": settings["records_pattern"],
            "batch_size": settings["batch_size"],
            "physics_model": physics_model,
            "device": device,
            "num_workers": settings["num_workers"],
            # One seed for every loader: the training and validation loaders
            # then draw the same file permutation (disjoint split), and every
            # rank and every resumed invocation sees the same split and order.
            "seed": settings.get("seed"),
        }
        loader_training = OntheflyPipeline(**loader_kwargs)
        loader_validation = OntheflyPipeline(**loader_kwargs, validation=True)
        # Separate loader for training-set diagnostics. Its workers start only
        # when it is first iterated, so it costs nothing if W&B is off.
        loader_training_eval = OntheflyPipeline(**loader_kwargs, infer_shapes=False)

        restored_steps = {}
        for name, model_config in configs.items():
            model_settings = model_config.training

            #
            # encoder
            #

            encoder = build_encoder(
                model_settings["encoder_name"], 
                num_input_maps=physics_model.num_maps,
                embed_dim=model_settings["embed_dim"], 
                num_pixels=loader_training.num_pixels,
                nside=nside, 
                nside_down=int(config.forward_model["analysis"]["n_side_down"]),
                encoder_args=model_settings["encoder_args"], 
                batch_size=settings["batch_size"],
                indices=indices_pixels, 
                physics_model=physics_model, 
                device=device,
            ).to(device)
            
            single.torchinfo.summary(
                encoder.trainable_sequence, 
                input_size=encoder.trainable_input_shape,
                col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds", "trainable"],
                col_width=40,
            )

            #
            # loss
            #

            model_loss = build_loss(
                model_settings["loss_function"], 
                encoder=encoder, 
                num_targets=physics_model.num_targets,
                embed_dim=model_settings["embed_dim"], 
                batch_size=settings["batch_size"],
                loss_args=model_settings["loss_args"],
            ).to(device)

            if ddp_enabled and any(parameter.requires_grad for parameter in model_loss.parameters()):
                ignored_buffers = _exclude_static_ddp_buffers(model_loss)
                # Sparse buffers (e.g. deepsphere ``sparse_L``/``sparse_kernel``)
                # cannot be broadcast by DDP, so exclude only those; dense
                # running-stat scalers stay synchronized.
                ignored_buffers |= single._exclude_sparse_ddp_buffers(model_loss)
                if ignored_buffers:
                    LOGGER.info(f"Model {name}: excluded {len(ignored_buffers)} fixed/sparse buffers from DDP synchronization")
                kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
                model_loss = DDP(model_loss, **kwargs)

            #
            # optimizer
            #

            optimizer_config = resolve_optimizer_config(
                model_settings["optimizer"],
                context=f"encoder model {name!r}",
            )
            optimizer, scheduler = build_optimizer_scheduler(
                optimizer_config["recipe"],
                optimizer_config["recipe_args"],
                model_loss.parameters(),
            )

            #
            # state
            #
           
            LOGGER.info(
                f"Model {name}: encoder={model_settings['encoder_name']}, "
                f"loss={model_settings['loss_function']}\n{optimizer}\n{scheduler}"
            )
            state = _ModelState(
                config=model_config, encoder=encoder, model_loss=model_loss,
                optimizer=optimizer, scheduler=scheduler,
                checkpoint_dir=checkpoint_dir / name if checkpoint_dir is not None else None,
            )
            states[name] = state
            restored_steps[name] = 0
            if model_settings["resume_from_checkpoint"]:
                restored_steps[name], state.train_losses, state.validation_losses = single.load_checkpoint(
                    model_settings["resume_from_checkpoint"], model_loss, optimizer, device,
                    scheduler=scheduler,
                )
                state.wandb_info = single._wandb_info_from_checkpoint(model_settings["resume_from_checkpoint"])

        #
        # initialize session
        #

        if len(set(restored_steps.values())) != 1:
            raise ValueError(f"All encoder checkpoints must have the same step; got {restored_steps}.")
        step = next(iter(restored_steps.values()))
        session_step = 0
        single._ddp_barrier()
        if single._is_main_process():
            for state in states.values():
                state.run = init_wandb(state.config, state.wandb_info)
                state.wandb_info = single._wandb_info_from_run(state.run) or state.wandb_info

        train_examples_seen = 0
        train_timer = single.Timer()
        loss_sums = None
        loss_window_steps = 0
        has_wandb = single._is_main_process() and any(state.run is not None for state in states.values())
        if has_wandb:
            previous_read, previous_write = single.tree_io_counters()
            previous_io_time = time.perf_counter()
        LOGGER.info(f"Training loop starting with num_epochs={settings['num_epochs']} batch_size={settings['batch_size']}")

        #
        # main training loop
        #

        for epoch in range(settings["num_epochs"] or 10**12):
            with torch.profiler.record_function("training_loop"):
                LOGGER.timer.start("10steps")
                train_timer.start()

                #
                # loop over single epoch
                #

                for maps, weights, labels, _indices in loader_training:
                    step += 1
                    session_step += 1
                    batch_losses = []

                    #
                    # update multiple models
                    #

                    for name, state in states.items():
                        state.model_loss.train()
                        state.optimizer.zero_grad(set_to_none=True)
                        loss = state.model_loss(
                            single.move_to_device(maps, device), single.move_to_device(weights, device), labels,
                        )
                        if not loss.requires_grad:
                            raise RuntimeError(
                                f"The training loss for {name!r} is detached from the model parameters; "
                                "check the forward pass for torch.no_grad(), detach(), or non-PyTorch conversions."
                            )
                        loss.backward()
                        clip_grad_norm_(state.model_loss.parameters(), settings["grad_clip_max_norm"])
                        state.optimizer.step()
                        if state.scheduler is not None:
                            state.scheduler.step()
                        batch_losses.append(loss.detach())
                        if step < 10:
                            single._validate_gradient_flow(state.model_loss)

                    # No metric collectives or CPU scalar transfers between
                    # reports. Keep every model's loss in one device vector.
                    batch_losses = torch.stack(batch_losses)
                    if loss_sums is None:
                        loss_sums = batch_losses
                    else:
                        loss_sums.add_(batch_losses)
                    loss_window_steps += 1
                    train_examples_seen += labels.shape[0]
                    train_timer.stop()

                    #
                    # fine-grained logging
                    #

                    if step % _LOSS_LOG_EVERY_STEPS == 0:
                        # Every rank participates, even when only rank zero has
                        # W&B runs. Gradients continue synchronizing each step.

                        # mean losses
                        mean_losses = single.reduce_mean(loss_sums / loss_window_steps).cpu().tolist()
                        loss_sums.zero_()
                        loss_window_steps = 0
                        shared_logs = {}

                        # wandb logging
                        if has_wandb:
                            shared_logs.update(single.get_examples_stats(train_examples_seen, train_timer.elapsed()))
                            if step % _IO_STATS_EVERY_STEPS == 0:
                                current_read, current_write = single.tree_io_counters()
                                current_time = time.perf_counter()
                                shared_logs.update(single.get_io_stats(
                                    current_read - previous_read, current_write - previous_write,
                                    current_time - previous_io_time,
                                ))
                                previous_read, previous_write = current_read, current_write
                                previous_io_time = current_time
                            if step <= 100:
                                shared_logs.update(single.get_tensor_stats(maps, "maps"))
                                shared_logs.update(single.get_tensor_stats(labels, "labels"))

                        # loop over models
                        for (name, state), mean_loss in zip(states.items(), mean_losses, strict=True):
                            state.train_losses.append(mean_loss)
                            if has_wandb and state.run is not None:
                                state.run.log({
                                    "Train/loss": mean_loss, "step": step,
                                    "learning_rate": state.optimizer.param_groups[0]["lr"], **shared_logs,
                                }, step=step)
                                if step % _GRADIENT_STATS_EVERY_STEPS == 0:
                                    state.run.log({
                                        **single.get_gradient_stats(state.encoder, log_per_parameter=False),
                                        **single.log_selected_gradient_histograms(state.encoder),
                                    }, step=step)
                            LOGGER.info(
                                f"Train {name:>10s} epoch={epoch:>3d} step={step:>5d} loss={mean_loss: .8e} "
                                f"time_elapsed={LOGGER.timer.elapsed('10steps')}",
                            )
                        LOGGER.timer.reset("10steps")

                    if (
                        single._is_main_process() and checkpoint_dir is not None
                        and settings["checkpoint_every_steps"] and step % settings["checkpoint_every_steps"] == 0
                    ):
                        _save_checkpoints(states, step, include_step=True)
                    if settings["validation_every_steps"] and step % settings["validation_every_steps"] == 0:
                        if single._is_main_process():
                            _validate_models(
                                states, loader_validation, loader_training_eval, physics_model, device,
                                step, settings["num_validation_examples"],
                            )
                        # Other ranks must not start DDP forwards while rank zero
                        # is evaluating unwrapped modules on its local streams.
                        single._ddp_barrier()

                    if settings["max_steps"] is not None and session_step >= settings["max_steps"]:
                        break
                    train_timer.start()
                if settings["max_steps"] is not None and session_step >= settings["max_steps"]:
                    break
            LOGGER.info(f"Epoch {epoch} completed")

        LOGGER.info(f"Training completed with {step} steps for each encoder")
        if single._is_main_process():
            _save_checkpoints(states, step, include_step=False)
        single._ddp_barrier()

        #
        # output
        #
        
        return {
            "step": step,
            "models": {
                name: {
                    "encoder": state.encoder, "model_loss": single._unwrap_parallel_module(state.model_loss),
                    "optimizer": state.optimizer, "scheduler": state.scheduler, "step": step,
                    "train_losses": state.train_losses,
                    "validation_losses": state.validation_losses, "checkpoint_dir": state.checkpoint_dir,
                }
                for name, state in states.items()
            },
        }

    finally:
        try:
            for name, state in states.items():
                if state.run is not None:
                    try:
                        state.run.finish()
                    except Exception:
                        LOGGER.exception(f"Could not finish W&B run for {name}")
        finally:
            if ddp_enabled and dist.is_initialized():
                dist.destroy_process_group()


def train_from_config(
    config_path: ConfigPaths,
    *,
    testmode: bool = False,
    resume_from_checkpoint: str | Path | Mapping[str, str | Path] | None = None,
    checkpoint_dir: str | None = None,
    max_steps: int | None = None,
    device: torch.device | str | None = None,
    wandb_mode: str | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    """Train from merged YAML files with the single-model trainer's overrides.

    ``testmode`` shrinks the validation, checkpoint and logging schedules and
    the validation set so the pipeline can be smoke-tested quickly.
    """
    raw_config = load_config(config_paths(config_path))
    settings = raw_config.setdefault("training", {})
    if not isinstance(settings, dict):
        raise TypeError("The 'training' configuration section must be a mapping.")
    if testmode:
        single._apply_testmode(settings, globals(), LOGGER)
    overrides = {
        "resume_from_checkpoint": resume_from_checkpoint,
        "checkpoint_dir": checkpoint_dir,
        "max_steps": max_steps,
        "wandb_mode": wandb_mode,
        "tag": tag,
    }
    settings.update({key: value for key, value in overrides.items() if value is not None})
    return train(raw_config, device=device)
