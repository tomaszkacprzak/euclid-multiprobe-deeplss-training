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


OPTIMIZER_RECIPES: dict[str, OptimizerRecipe] = {
    "basic": _basic_recipe,
    "cosine_schedule": _cosine_schedule_recipe,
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
