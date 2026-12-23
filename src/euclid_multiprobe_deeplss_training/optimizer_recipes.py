"""Reusable optimizer and learning-rate scheduler recipes for training.

A recipe receives the model parameters and its ``recipe_args`` mapping and
returns an ``(optimizer, scheduler)`` pair.  Training code creates optimizers
through :func:`build_optimizer_scheduler`, which makes it possible to switch
recipes from configuration without changing the training loops.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

OptimizerRecipe = Callable[
    [Iterable[torch.nn.Parameter], Mapping[str, Any]],
    tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler],
]

_DEFAULT_WEIGHT_DECAY = 1e-4
_MISSING = object()

from .utils.logger import get_logger
LOGGER = get_logger(__file__)


def _constant_schedule(_step: int) -> float:
    """Return a constant multiplicative factor of one for every step."""
    return 1.0


def _validated_args(recipe: str, recipe_args: Mapping[str, Any] | None, allowed: set[str]) -> dict[str, Any]:
    if recipe_args is None:
        args: dict[str, Any] = {}
    elif isinstance(recipe_args, Mapping):
        args = dict(recipe_args)
    else:
        raise TypeError(f"recipe_args for optimizer recipe {recipe!r} must be a mapping.")
    unknown = set(args) - allowed
    if unknown:
        raise ValueError(
            f"Unsupported recipe_args for optimizer recipe {recipe!r}: {sorted(unknown)}. "
            f"Supported arguments: {sorted(allowed)}."
        )
    return args


def _optimizer_args(args: Mapping[str, Any], recipe: str) -> tuple[float, float]:
    if "learning_rate" not in args:
        raise ValueError(f"Optimizer recipe {recipe!r} requires 'learning_rate' in recipe_args.")
    learning_rate = float(args["learning_rate"])
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError(f"learning_rate for optimizer recipe {recipe!r} must be positive.")

    weight_decay = float(args.get("weight_decay", _DEFAULT_WEIGHT_DECAY))
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(f"weight_decay for optimizer recipe {recipe!r} must be non-negative.")
    return learning_rate, weight_decay


def _resolve_alias(args: Mapping[str, Any], names: tuple[str, ...], recipe: str) -> Any:
    present = [name for name in names if name in args]
    if len(present) > 1:
        raise ValueError(
            f"Optimizer recipe {recipe!r} received conflicting arguments {present}; "
            f"use only {names[0]!r}."
        )
    return args[present[0]] if present else _MISSING


def _positive_int(value: Any, name: str, recipe: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} for optimizer recipe {recipe!r} must be a positive integer.")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError(f"{name} for optimizer recipe {recipe!r} must be a positive integer.")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} for optimizer recipe {recipe!r} must be positive.")
    return result


class WarmupCosineLR(torch.optim.lr_scheduler.LRScheduler):
    """Linear learning-rate warmup followed by cosine annealing.

    During the first ``warmup_steps`` scheduler steps the learning rate rises
    linearly from ``learning_rate / warmup_steps`` to ``learning_rate``.  It
    then decays following a cosine curve from ``learning_rate`` to ``eta_min``
    over the remaining steps up to ``total_steps``.  Afterwards, if
    ``oscillate`` is ``False`` (the default), it stays at ``eta_min``; if
    ``oscillate`` is ``True``, the cosine keeps running and the learning rate
    oscillates between ``eta_min`` and ``learning_rate`` like
    ``CosineAnnealingLR``.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int | None = None,
        eta_min: float = 0.0,
        last_epoch: int = -1,
        *,
        oscillate: bool = False,
        t_max: int | None = None,
        max_steps: int | None = None,
        T_max: int | None = None,
        min_lr: float | None = None,
        min_learning_rate: float | None = None,
    ) -> None:
        total_candidates = [
            (name, value)
            for name, value in (
                ("total_steps", total_steps),
                ("t_max", t_max),
                ("max_steps", max_steps),
                ("T_max", T_max),
            )
            if value is not None
        ]
        if not total_candidates:
            raise ValueError(
                "WarmupCosineLR requires 'total_steps' (or an equivalent alias such as 't_max')."
            )
        if len(total_candidates) > 1:
            raise ValueError(
                "WarmupCosineLR received conflicting total-step arguments "
                f"{[name for name, _ in total_candidates]}; use only one of them."
            )
        total_steps = total_candidates[0][1]

        min_lr_candidates = [
            (name, value)
            for name, value in (
                ("eta_min", eta_min if eta_min != 0.0 else None),
                ("min_lr", min_lr),
                ("min_learning_rate", min_learning_rate),
            )
            if value is not None
        ]
        if len(min_lr_candidates) > 1:
            raise ValueError(
                "WarmupCosineLR received conflicting minimum-learning-rate arguments "
                f"{[name for name, _ in min_lr_candidates]}; use only one of them."
            )
        if min_lr_candidates:
            eta_min = min_lr_candidates[0][1]

        self.warmup_steps = _positive_int(warmup_steps, "warmup_steps", "warmup_cosine")
        self.total_steps = _positive_int(total_steps, "total_steps", "warmup_cosine")
        if self.warmup_steps >= self.total_steps:
            raise ValueError(
                "warmup_steps for WarmupCosineLR must be smaller than total_steps."
            )
        self.eta_min = float(eta_min)
        if not math.isfinite(self.eta_min) or self.eta_min < 0.0:
            raise ValueError("eta_min for WarmupCosineLR must be non-negative.")
        if not isinstance(oscillate, bool):
            raise TypeError("oscillate for WarmupCosineLR must be a boolean.")
        self.oscillate = oscillate

        super().__init__(optimizer, last_epoch=last_epoch)

        if any(self.eta_min > float(base_lr) for base_lr in self.base_lrs):
            raise ValueError("eta_min for WarmupCosineLR cannot exceed the initial learning rate.")

    def get_lr(self) -> list[float]:
        if not self._get_lr_called_within_step:
            LOGGER.warning(
                "To get the last learning rate computed by the scheduler, "
                "please use `get_last_lr()`."
            )

        step = self.last_epoch
        learning_rates = []
        for base_lr in self.base_lrs:
            base_lr = float(base_lr)
            if step < self.warmup_steps:
                learning_rate = base_lr * (step + 1) / self.warmup_steps
            else:
                progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
                progress = max(progress, 0.0)
                if not self.oscillate:
                    progress = min(progress, 1.0)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                learning_rate = self.eta_min + (base_lr - self.eta_min) * cosine
            learning_rates.append(learning_rate)
        return learning_rates


def _basic_recipe(
    parameters: Iterable[torch.nn.Parameter],
    recipe_args: Mapping[str, Any] | None,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """AdamW with a constant learning rate, matching the original trainer."""
    args = _validated_args("basic", recipe_args, {"learning_rate", "weight_decay"})
    learning_rate, weight_decay = _optimizer_args(args, "basic")
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_constant_schedule)

    LOGGER.info(f"Basic scheduler created with constant learning_rate={learning_rate}, weight_decay={weight_decay}")

    return optimizer, scheduler


def _cosine_schedule_recipe(
    parameters: Iterable[torch.nn.Parameter],
    recipe_args: Mapping[str, Any] | None,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """AdamW with a cosine-annealing learning-rate schedule.

    ``t_max`` is the number of optimizer steps over which the learning rate
    decays from ``learning_rate`` to ``eta_min`` (default zero).  ``max_steps``,
    ``total_steps`` and ``T_max`` are accepted as aliases for ``t_max``;
    ``min_learning_rate`` and ``min_lr`` are accepted as aliases for ``eta_min``.
    """
    allowed = {
        "learning_rate", "weight_decay",
        "t_max", "max_steps", "total_steps", "T_max",
        "eta_min", "min_learning_rate", "min_lr",
    }
    args = _validated_args("cosine_schedule", recipe_args, allowed)
    learning_rate, weight_decay = _optimizer_args(args, "cosine_schedule")

    t_max_value = _resolve_alias(args, ("t_max", "max_steps", "total_steps", "T_max"), "cosine_schedule")
    if t_max_value is _MISSING:
        raise ValueError(
            "Optimizer recipe 'cosine_schedule' requires 't_max' in recipe_args "
            "(the number of steps for the cosine decay)."
        )
    t_max = _positive_int(t_max_value, "t_max", "cosine_schedule")

    eta_min_value = _resolve_alias(
        args, ("eta_min", "min_learning_rate", "min_lr"), "cosine_schedule",
    )
    eta_min = 0.0 if eta_min_value is _MISSING else float(eta_min_value)
    if not math.isfinite(eta_min) or eta_min < 0.0:
        raise ValueError("eta_min for optimizer recipe 'cosine_schedule' must be non-negative.")
    if eta_min > learning_rate:
        raise ValueError("eta_min for optimizer recipe 'cosine_schedule' cannot exceed learning_rate.")

    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t_max, eta_min=eta_min,
    )

    LOGGER.info(f"CosineAnnealingLR scheduler created with t_max={t_max}, eta_min={eta_min}, learning_rate={learning_rate}, weight_decay={weight_decay}")

    return optimizer, scheduler


def _warmup_cosine_recipe(
    parameters: Iterable[torch.nn.Parameter],
    recipe_args: Mapping[str, Any] | None,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """AdamW with a linear warmup followed by cosine-annealing schedule.

    ``warmup_steps`` is the number of optimizer steps used to linearly ramp the
    learning rate up to ``learning_rate``.  ``total_steps`` (with aliases
    ``t_max``, ``max_steps`` and ``T_max``) is the total number of steps after
    which the learning rate reaches ``eta_min`` (aliases ``min_lr`` and
    ``min_learning_rate``; default zero).  With ``oscillate=True`` the cosine
    repeats after ``total_steps`` instead of holding at ``eta_min``.
    """
    allowed = {
        "learning_rate", "weight_decay",
        "warmup_steps", "warmup_step", "warmup_iters", "warmup",
        "total_steps", "t_max", "max_steps", "T_max",
        "eta_min", "min_learning_rate", "min_lr",
        "oscillate",
    }
    args = _validated_args("warmup_cosine", recipe_args, allowed)
    learning_rate, weight_decay = _optimizer_args(args, "warmup_cosine")

    warmup_value = _resolve_alias(
        args, ("warmup_steps", "warmup_step", "warmup_iters", "warmup"), "warmup_cosine",
    )
    if warmup_value is _MISSING:
        raise ValueError(
            "Optimizer recipe 'warmup_cosine' requires 'warmup_steps' in recipe_args."
        )
    warmup_steps = _positive_int(warmup_value, "warmup_steps", "warmup_cosine")

    total_value = _resolve_alias(
        args, ("total_steps", "t_max", "max_steps", "T_max"), "warmup_cosine",
    )
    if total_value is _MISSING:
        raise ValueError(
            "Optimizer recipe 'warmup_cosine' requires 'total_steps' in recipe_args "
            "(the total number of steps for the warmup and cosine decay)."
        )
    total_steps = _positive_int(total_value, "total_steps", "warmup_cosine")
    if warmup_steps >= total_steps:
        raise ValueError(
            "warmup_steps for optimizer recipe 'warmup_cosine' must be smaller than total_steps."
        )

    eta_min_value = _resolve_alias(
        args, ("eta_min", "min_learning_rate", "min_lr"), "warmup_cosine",
    )
    eta_min = 0.0 if eta_min_value is _MISSING else float(eta_min_value)
    if not math.isfinite(eta_min) or eta_min < 0.0:
        raise ValueError("eta_min for optimizer recipe 'warmup_cosine' must be non-negative.")
    if eta_min > learning_rate:
        raise ValueError("eta_min for optimizer recipe 'warmup_cosine' cannot exceed learning_rate.")
    oscillate = args.get("oscillate", False)
    if not isinstance(oscillate, bool):
        raise TypeError("oscillate for optimizer recipe 'warmup_cosine' must be a boolean.")

    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    scheduler = WarmupCosineLR(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        eta_min=eta_min,
        oscillate=oscillate,
    )

    LOGGER.info(
        f"WarmupCosineLR scheduler created with warmup_steps={warmup_steps}, "
        f"total_steps={total_steps}, eta_min={eta_min}, oscillate={oscillate}, "
        f"learning_rate={learning_rate}, weight_decay={weight_decay}"
    )

    return optimizer, scheduler


OPTIMIZER_RECIPES: dict[str, OptimizerRecipe] = {
    "basic": _basic_recipe,
    "cosine_schedule": _cosine_schedule_recipe,
    "warmup_cosine": _warmup_cosine_recipe,
}

_OPTIMIZER_CONFIG_KEYS = {"recipe", "recipe_args"}


def resolve_optimizer_config(
    optimizer: Mapping[str, Any] | None,
    *,
    legacy_learning_rate: Any = None,
    legacy_weight_decay: float = _DEFAULT_WEIGHT_DECAY,
    context: str = "training",
) -> dict[str, Any]:
    """Normalize a configured optimizer block, including legacy learning rates.

    The preferred form is ``{"recipe": ..., "recipe_args": {...}}``.  A bare
    ``learning_rate`` is still accepted for older configs and maps to the
    ``basic`` recipe with the historical weight decay.
    """
    if optimizer is None:
        if legacy_learning_rate is None:
            raise ValueError(
                f"Missing optimizer configuration for {context}: provide 'optimizer' with "
                "'recipe' and 'recipe_args' (or a legacy 'learning_rate')."
            )
        return {
            "recipe": "basic",
            "recipe_args": {
                "learning_rate": legacy_learning_rate,
                "weight_decay": legacy_weight_decay,
            },
        }

    if not isinstance(optimizer, Mapping):
        raise TypeError(f"'optimizer' for {context} must be a mapping.")
    unknown = set(optimizer) - _OPTIMIZER_CONFIG_KEYS
    if unknown:
        raise ValueError(
            f"Unsupported optimizer settings for {context}: {sorted(unknown)}. "
            f"Supported settings: {sorted(_OPTIMIZER_CONFIG_KEYS)}."
        )

    recipe = optimizer.get("recipe")
    if not isinstance(recipe, str) or not recipe.strip():
        raise ValueError(f"'optimizer.recipe' for {context} must be a non-empty string.")
    recipe = recipe.strip()
    if recipe not in OPTIMIZER_RECIPES:
        raise ValueError(
            f"Unknown optimizer recipe {recipe!r} for {context}. "
            f"Available recipes: {sorted(OPTIMIZER_RECIPES)}."
        )

    recipe_args = optimizer.get("recipe_args", {})
    if recipe_args is None:
        recipe_args = {}
    if not isinstance(recipe_args, Mapping):
        raise TypeError(f"'optimizer.recipe_args' for {context} must be a mapping.")
    return {"recipe": recipe, "recipe_args": dict(recipe_args)}


def build_optimizer_scheduler(
    recipe: str,
    recipe_args: Mapping[str, Any] | None,
    parameters: Iterable[torch.nn.Parameter],
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Create an optimizer and scheduler for the named recipe."""
    if not isinstance(recipe, str) or not recipe.strip():
        raise ValueError("optimizer recipe must be a non-empty string.")
    recipe = recipe.strip()
    if recipe not in OPTIMIZER_RECIPES:
        raise ValueError(
            f"Unknown optimizer recipe {recipe!r}. "
            f"Available recipes: {sorted(OPTIMIZER_RECIPES)}."
        )
    return OPTIMIZER_RECIPES[recipe](parameters, recipe_args)
