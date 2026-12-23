"""Tests for optimizer/scheduler recipes and their checkpoint state."""

from __future__ import annotations

import pytest
import torch

from euclid_multiprobe_deeplss_training.optimizer_recipes import (
    WarmupCosineLR,
    build_optimizer_scheduler,
    resolve_optimizer_config,
)


def _trainable_parameters() -> list[torch.nn.Parameter]:
    return [torch.nn.Parameter(torch.ones(2))]


def test_basic_recipe_matches_legacy_optimizer_and_keeps_constant_lr() -> None:
    optimizer, scheduler = build_optimizer_scheduler(
        "basic", {"learning_rate": 1e-4, "weight_decay": 2e-4}, _trainable_parameters(),
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(2e-4)
    for _ in range(5):
        optimizer.step()
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)


def test_basic_recipe_defaults_to_historical_weight_decay() -> None:
    optimizer, _scheduler = build_optimizer_scheduler(
        "basic", {"learning_rate": 1e-4}, _trainable_parameters(),
    )

    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(1e-4)


def test_cosine_schedule_recipe_decays_learning_rate() -> None:
    optimizer, scheduler = build_optimizer_scheduler(
        "cosine_schedule",
        {"learning_rate": 1e-3, "weight_decay": 1e-4, "t_max": 10, "eta_min": 1e-5},
        _trainable_parameters(),
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    learning_rates = []
    for _ in range(10):
        optimizer.step()
        scheduler.step()
        learning_rates.append(optimizer.param_groups[0]["lr"])
    assert learning_rates[0] < 1e-3
    assert learning_rates[-1] == pytest.approx(1e-5, abs=1e-10)
    assert all(
        next_lr <= current_lr + 1e-12
        for current_lr, next_lr in zip(learning_rates, learning_rates[1:], strict=False)
    )


def test_warmup_cosine_recipe_warms_up_then_decays_to_eta_min() -> None:
    optimizer, scheduler = build_optimizer_scheduler(
        "warmup_cosine",
        {
            "learning_rate": 1e-3,
            "weight_decay": 2e-4,
            "warmup_steps": 5,
            "total_steps": 15,
            "eta_min": 1e-5,
        },
        _trainable_parameters(),
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert isinstance(scheduler, WarmupCosineLR)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(2e-4)
    learning_rates = []
    for _ in range(15):
        optimizer.step()
        scheduler.step()
        learning_rates.append(optimizer.param_groups[0]["lr"])
    assert learning_rates[:5] == sorted(learning_rates[:5])
    assert learning_rates[4] == pytest.approx(1e-3)
    assert learning_rates[-1] == pytest.approx(1e-5, abs=1e-12)
    assert all(
        next_lr <= current_lr + 1e-12
        for current_lr, next_lr in zip(learning_rates[4:], learning_rates[5:], strict=False)
    )


def test_warmup_cosine_recipe_holds_at_eta_min_by_default() -> None:
    optimizer, scheduler = build_optimizer_scheduler(
        "warmup_cosine",
        {
            "learning_rate": 1e-3,
            "warmup_steps": 5,
            "total_steps": 15,
            "eta_min": 1e-5,
        },
        _trainable_parameters(),
    )
    assert scheduler.oscillate is False

    for _ in range(40):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-5, abs=1e-12)


def test_warmup_cosine_recipe_oscillate_true_matches_cosine_annealing_lr() -> None:
    optimizer, scheduler = build_optimizer_scheduler(
        "warmup_cosine",
        {
            "learning_rate": 1e-3,
            "warmup_steps": 5,
            "total_steps": 15,
            "eta_min": 1e-5,
            "oscillate": True,
        },
        _trainable_parameters(),
    )
    reference_optimizer, reference_scheduler = build_optimizer_scheduler(
        "cosine_schedule",
        {"learning_rate": 1e-3, "t_max": 10, "eta_min": 1e-5},
        _trainable_parameters(),
    )
    assert isinstance(scheduler, WarmupCosineLR)
    assert scheduler.oscillate is True

    learning_rates = []
    for _ in range(5):
        optimizer.step()
        scheduler.step()
    for _ in range(35):
        optimizer.step()
        scheduler.step()
        reference_optimizer.step()
        reference_scheduler.step()
        learning_rates.append(optimizer.param_groups[0]["lr"])
        assert learning_rates[-1] == pytest.approx(
            reference_optimizer.param_groups[0]["lr"], abs=1e-12,
        )
    # Two full cycles after warmup: min at total_steps, max at 2*total_steps-warmup_steps.
    assert learning_rates[9] == pytest.approx(1e-5, abs=1e-12)
    assert learning_rates[19] == pytest.approx(1e-3, abs=1e-12)
    assert learning_rates[29] == pytest.approx(1e-5, abs=1e-12)


@pytest.mark.parametrize(
    "recipe_args",
    [
        {"learning_rate": 1e-3},
        {"learning_rate": 1e-3, "t_max": 10},
        {"learning_rate": 1e-3, "warmup_steps": 0, "t_max": 10},
        {"learning_rate": 1e-3, "warmup_steps": 10, "t_max": 10},
        {"learning_rate": 1e-3, "warmup_steps": 5, "t_max": 10, "eta_min": 1e-2},
        {"learning_rate": 1e-3, "warmup_steps": 5, "t_max": 10, "oscillate": "yes"},
        {"learning_rate": 1e-3, "warmup_steps": 5, "t_max": 10, "unknown": 1},
    ],
)
def test_warmup_cosine_recipe_arg_validation_rejects_bad_configurations(recipe_args) -> None:
    with pytest.raises((TypeError, ValueError)):
        build_optimizer_scheduler("warmup_cosine", recipe_args, _trainable_parameters())


@pytest.mark.parametrize(
    "recipe_args",
    [
        {"learning_rate": 1e-3},
        {"learning_rate": 1e-3, "t_max": 0},
        {"learning_rate": 1e-3, "t_max": 10, "eta_min": 1e-2},
        {"learning_rate": -1e-3, "t_max": 10},
        {"learning_rate": 1e-3, "t_max": 10, "unknown": 1},
    ],
)
def test_recipe_arg_validation_rejects_bad_configurations(recipe_args) -> None:
    with pytest.raises((TypeError, ValueError)):
        build_optimizer_scheduler("cosine_schedule", recipe_args, _trainable_parameters())


def test_unknown_recipe_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown optimizer recipe"):
        build_optimizer_scheduler("missing", {"learning_rate": 1e-4}, _trainable_parameters())


def test_resolve_optimizer_config_supports_new_and_legacy_forms() -> None:
    optimizer_config = {"recipe": "basic", "recipe_args": {"learning_rate": 1e-4, "weight_decay": 1e-4}}
    assert resolve_optimizer_config(optimizer_config) == optimizer_config

    assert resolve_optimizer_config(None, legacy_learning_rate=2e-4) == {
        "recipe": "basic",
        "recipe_args": {"learning_rate": 2e-4, "weight_decay": 1e-4},
    }

    with pytest.raises(ValueError, match="Missing optimizer configuration"):
        resolve_optimizer_config(None)

    with pytest.raises(ValueError, match="Unknown optimizer recipe"):
        resolve_optimizer_config({"recipe": "missing", "recipe_args": {}})


def test_multi_model_configs_resolve_new_optimizer_blocks_and_legacy_rates() -> None:
    from euclid_multiprobe_deeplss_training import training_multi

    config = training_multi._coerce_config(
        {
            "training": {
                "tag": "multi",
                "encoder_models": [
                    {
                        "name": "new",
                        "encoder_name": "first",
                        "loss_function": "mse",
                        "optimizer": {
                            "recipe": "cosine_schedule",
                            "recipe_args": {"learning_rate": 1e-4, "weight_decay": 1e-4, "t_max": 10},
                        },
                    },
                    {
                        "name": "legacy",
                        "encoder_name": "second",
                        "loss_function": "mse",
                        "learning_rate": 2e-4,
                    },
                ],
            }
        }
    )

    configs = training_multi._model_configs(config)

    assert configs["new"].training["optimizer"] == {
        "recipe": "cosine_schedule",
        "recipe_args": {"learning_rate": 1e-4, "weight_decay": 1e-4, "t_max": 10},
    }
    assert configs["legacy"].training["optimizer"] == {
        "recipe": "basic",
        "recipe_args": {"learning_rate": 2e-4, "weight_decay": 1e-4},
    }


def test_checkpoint_saves_and_restores_scheduler_state(tmp_path) -> None:
    from euclid_multiprobe_deeplss_training import training

    model = torch.nn.Linear(2, 2)
    optimizer, scheduler = build_optimizer_scheduler(
        "cosine_schedule",
        {"learning_rate": 1e-2, "t_max": 20, "eta_min": 1e-4},
        model.parameters(),
    )
    for _ in range(5):
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

    checkpoint_path = tmp_path / "checkpoint.pt"
    training.save_checkpoint(
        checkpoint_path, model, optimizer, 5, {"training": {}}, [], [], scheduler=scheduler,
    )
    saved = torch.load(checkpoint_path, weights_only=False)
    assert saved["scheduler_state_dict"] == scheduler.state_dict()

    restored_model = torch.nn.Linear(2, 2)
    restored_optimizer, restored_scheduler = build_optimizer_scheduler(
        "cosine_schedule",
        {"learning_rate": 1e-2, "t_max": 20, "eta_min": 1e-4},
        restored_model.parameters(),
    )
    step, _train_losses, _val_losses = training.load_checkpoint(
        checkpoint_path, restored_model, restored_optimizer, "cpu", scheduler=restored_scheduler,
    )

    assert step == 5
    assert restored_optimizer.param_groups[0]["lr"] == pytest.approx(
        optimizer.param_groups[0]["lr"]
    )
    assert restored_scheduler.state_dict() == scheduler.state_dict()

    restored_model(torch.ones(1, 2)).sum().backward()
    restored_optimizer.step()
    restored_scheduler.step()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    assert restored_optimizer.param_groups[0]["lr"] == pytest.approx(
        optimizer.param_groups[0]["lr"]
    )
