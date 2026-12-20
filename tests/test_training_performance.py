"""Regression coverage for single-model reporting windows and diagnostics."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from euclid_multiprobe_deeplss_training import training
from euclid_multiprobe_deeplss_training.loaders import dataloaders
from euclid_multiprobe_deeplss_training.networks import builder


class _PersistentWorkerStream:
    """Batch indices 0, 1, 2, ... served like a loader with persistent workers.

    Such a loader has one iterator, and a new pass resets it: a pass that is
    still running continues from the restarted stream. test_dataloaders checks
    this against OntheflyPipeline itself.
    """

    def __init__(self, length=1200):
        self.length = length
        self.position = 0

    def __iter__(self):
        self.position = 0
        while self.position < self.length:
            self.position += 1
            yield self.position - 1


@pytest.fixture
def training_harness(monkeypatch):
    """Exercise the actual loop, AdamW and MSE without survey data or W&B."""
    torch.manual_seed(73)
    records = SimpleNamespace(
        step=0, runs=[], physics=[], loaders=[], losses=[], reductions=[], logs=[],
        io_steps=[], tensor_steps=[], gradient_steps=[], histogram_steps=[],
    )

    class Physics(nn.Module):
        num_maps = 1
        num_targets = 1
        params = ["target_a"]
        maps_spins = torch.tensor([2])

        def __init__(self, _config, **_kwargs):
            super().__init__()
            records.physics.append(self)

        def forward(self, batch_index):
            values = torch.tensor([[1.0, 2.0], [3.0, 4.0]]) + (batch_index % 3) * 0.1
            return [torch.complex(values, values / 4)], [torch.ones_like(values)], torch.tensor([[0.2], [0.7]])

    class Pipeline:
        num_pixels = 2

        def __init__(self, *, physics_model, validation=False, infer_shapes=True, **_kwargs):
            self.physics_model = physics_model
            # The trainer builds the training stream, the validation loader and
            # a training-split loader for the W&B diagnostics, the only one that
            # skips shape inference. Only the training stream counts steps.
            self.role = "validation" if validation else "training" if infer_shapes else "training_eval"
            self.batches = _PersistentWorkerStream()
            self.batch_indices = []
            records.loaders.append(self)

        def __iter__(self):
            for batch_index in self.batches:
                self.batch_indices.append(batch_index)
                if self.role == "training":
                    records.step += 1
                with torch.no_grad():
                    maps, weights, targets = self.physics_model(batch_index)
                yield maps, weights, targets, torch.tensor([batch_index])

    class Encoder(nn.Module):
        def __init__(self, _name, **kwargs):
            super().__init__()
            self.trainable_sequence = nn.Linear(2, kwargs["embed_dim"])
            self.trainable_input_shape = (2, 2)
            self.initial_parameters = [parameter.detach().clone() for parameter in self.parameters()]

        def forward(self, maps, weights):
            assert maps[0].dtype == torch.complex64
            return self.trainable_sequence(maps[0].real * weights[0])

    build_loss = builder.build_loss

    def tracked_loss(*args, **kwargs):
        model = build_loss(*args, **kwargs)

        def record_loss(module, _inputs, output):
            if module.training:
                records.losses.append(float(output.detach()))

        model.register_forward_hook(record_loss)
        return model

    class Run:
        def __init__(self):
            self.logs = []
            self.finished = False

        def log(self, data, step):
            self.logs.append((dict(data), step))

        def finish(self):
            self.finished = True

    def init_run(config, _wandb_info=None):
        if not config.training.get("use_wandb", True):
            return None
        run = Run()
        records.runs.append(run)
        return run

    def log(data, step):
        records.logs.append((dict(data), step))

    def reduce_mean(losses):
        records.reductions.append((records.step, losses.detach().clone()))
        assert not losses.requires_grad
        return losses.detach().clone()

    def io_counters():
        records.io_steps.append(records.step)
        return records.step * 100, records.step * 20

    def tensor_stats(_tensor, name):
        records.tensor_steps.append((records.step, name))
        return {f"Batch/{name}/mean": 0.0}

    def gradient_stats(_encoder, **_kwargs):
        records.gradient_steps.append(records.step)
        return {"grad_norm_total": 1.0}

    def histograms(_encoder):
        records.histogram_steps.append(records.step)
        return {"grad_hist_head": "histogram"}

    monkeypatch.setattr(training, "load_physics_model_class", lambda _name: Physics)
    monkeypatch.setattr(training, "load_pixel_file", lambda _config: ([0, 1], None, None, None))
    monkeypatch.setattr(training.torchinfo, "summary", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(training, "reduce_mean", reduce_mean)
    monkeypatch.setattr(training, "tree_io_counters", io_counters)
    monkeypatch.setattr(training, "get_tensor_stats", tensor_stats)
    monkeypatch.setattr(training, "get_gradient_stats", gradient_stats)
    monkeypatch.setattr(training, "log_selected_gradient_histograms", histograms)
    monkeypatch.setattr(training, "init_wandb", init_run)
    monkeypatch.setattr(training.wandb, "log", log)
    monkeypatch.setattr(training.LOGGER, "disabled", True)
    monkeypatch.setattr(dataloaders, "OntheflyPipeline", Pipeline)
    monkeypatch.setattr(builder, "build_encoder", Encoder)
    monkeypatch.setattr(builder, "build_loss", tracked_loss)

    config = {
        "forward_model": {"analysis": {"n_side": 2, "n_side_down": 1}},
        "training": {
            "tag": "performance", "records_pattern": "unused.tar",
            "physics_model": "onthefly_linear_shear", "physics_model_args": {},
            "encoder_name": "nested_transformer", "embed_dim": 2, "learning_rate": 0.001,
            "loss_function": "mse", "loss_args": {},
            "batch_size": 2, "num_workers": 0, "num_epochs": 1, "max_steps": 105,
            "seed": 42, "device": "cpu", "use_ddp": False, "ddp_backend": "gloo",
            "grad_clip_max_norm": 1.0, "validation_every_steps": 0,
            "num_validation_examples": 2, "checkpoint_dir": None,
            "checkpoint_every_steps": 0, "resume_from_checkpoint": None,
            "use_wandb": True, "wandb_mode": "offline",
        },
    }
    return records, config


def test_reports_window_mean_loss_at_the_logging_cadence(training_harness):
    records, config = training_harness
    result = training.train(config, device="cpu")

    loss_every = training._LOSS_LOG_EVERY_STEPS
    report_steps = list(range(loss_every, 101, loss_every))
    assert result["step"] == 105
    assert [step for step, _values in records.reductions] == report_steps
    expected = [
        sum(records.losses[start:start + loss_every]) / loss_every
        for start in range(0, loss_every * len(report_steps), loss_every)
    ]
    assert result["train_losses"] == pytest.approx(expected, rel=1e-5)

    run = records.runs[0]
    logged = [(data["Train/loss"], step) for data, step in records.logs if "Train/loss" in data]
    assert [step for _value, step in logged] == report_steps
    assert [value for value, _step in logged] == pytest.approx(expected, rel=1e-5)
    assert run.finished
    assert [loader.role for loader in records.loaders] == ["training", "validation", "training_eval"]


def test_training_diagnostics_do_not_restart_the_training_stream(training_harness):
    """Validation must not restart the stream the training loop consumes.

    The W&B training-set diagnostics used to evaluate on the training loader.
    With persistent workers that reset its iterator at every validation, so
    each job trained on the start of the stream again and again.
    """
    records, config = training_harness
    config["training"].update(validation_every_steps=5, max_steps=23, num_validation_examples=4)

    result = training.train(config, device="cpu")

    loaders = {loader.role: loader for loader in records.loaders}
    assert result["step"] == 23
    # The training loop reads one unbroken pass ...
    assert loaders["training"].batch_indices == list(range(23))
    # ... while the diagnostics read two batches at each of the four validations.
    assert loaders["training_eval"].batch_indices == [0, 1] * 4


def test_logs_per_parameter_residual_std_at_validation(training_harness):
    records, config = training_harness
    config["training"].update(validation_every_steps=20, max_steps=45)
    training.train(config, device="cpu")

    validation_logs = [data for data, _step in records.logs if "Validation/loss" in data]
    assert validation_logs
    for data in validation_logs:
        residual_keys = [key for key in data if key.startswith("Validation/residual_std_")]
        assert residual_keys == ["Validation/residual_std_target_a"]
        assert isinstance(data["Validation/residual_std_target_a"], float)


def test_samples_diagnostics_at_the_configured_cadence(training_harness):
    records, config = training_harness
    config["training"].update(max_steps=1005)
    training.train(config, device="cpu")

    loss_every = training._LOSS_LOG_EVERY_STEPS
    assert records.io_steps == [0, training._IO_STATS_EVERY_STEPS]
    assert records.gradient_steps == [training._GRADIENT_STATS_EVERY_STEPS]
    assert records.histogram_steps == [training._GRADIENT_STATS_EVERY_STEPS]
    assert records.tensor_steps == [
        (step, kind) for step in range(loss_every, 101, loss_every) for kind in ("maps", "labels")
    ]


def test_diagnostics_are_skipped_without_a_logging_run(training_harness):
    records, config = training_harness
    config["training"].update(max_steps=105, use_wandb=False)
    result = training.train(config, device="cpu")

    assert result["step"] == 105
    assert not records.runs
    assert not records.io_steps
    assert not records.tensor_steps
    assert not records.gradient_steps
    assert not records.histogram_steps
    # Reporting reductions still follow the shared schedule without W&B.
    loss_every = training._LOSS_LOG_EVERY_STEPS
    assert [step for step, _values in records.reductions] == list(range(loss_every, 101, loss_every))
