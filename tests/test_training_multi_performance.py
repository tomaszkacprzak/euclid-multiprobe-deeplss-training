"""Regression coverage for multi-model reporting and evaluation overhead."""

from __future__ import annotations

from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from euclid_multiprobe_deeplss_training import training_multi
from euclid_multiprobe_deeplss_training.loaders import dataloaders
from euclid_multiprobe_deeplss_training.networks import builder
from euclid_multiprobe_deeplss_training.networks.losses import MSEModel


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
def training_harness(monkeypatch, tmp_path):
    """Exercise the actual loop, AdamW and MSE without survey data or W&B."""
    torch.manual_seed(73)
    records = SimpleNamespace(
        step=0, runs=[], physics=[], loaders=[], losses={}, reductions=[],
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
        def __init__(self, name, **kwargs):
            super().__init__()
            self.name = name
            self.embed_dim = kwargs["embed_dim"]
            self.trainable_sequence = nn.Linear(2, self.embed_dim)
            self.trainable_input_shape = (2, 2)
            self.initial_parameters = [parameter.detach().clone() for parameter in self.parameters()]

        def forward(self, maps, weights):
            assert maps[0].dtype == torch.complex64
            assert weights[0].dtype == torch.float32
            return self.trainable_sequence(maps[0].real * weights[0])

    build_loss = builder.build_loss

    def tracked_loss(*args, **kwargs):
        model = build_loss(*args, **kwargs)
        values = records.losses.setdefault(kwargs["encoder"].name, [])

        def record_loss(module, _inputs, output):
            if module.training:
                values.append(float(output.detach()))

        model.register_forward_hook(record_loss)
        return model

    class Run:
        def __init__(self, name):
            self.name = name
            self.logs = []
            self.finished = False

        def log(self, data, step):
            self.logs.append((dict(data), step))

        def finish(self):
            self.finished = True

    def init_run(config, _wandb_info=None):
        if not config.training.get("use_wandb", True):
            return None
        run = Run(config.training["name"])
        records.runs.append(run)
        return run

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

    def gradient_stats(encoder, **_kwargs):
        records.gradient_steps.append((records.step, encoder.name))
        return {"grad_norm_total": 1.0}

    def histograms(encoder):
        records.histogram_steps.append((records.step, encoder.name))
        return {"grad_hist_head": "histogram"}

    monkeypatch.setattr(training_multi.single, "load_physics_model_class", lambda _name: Physics)
    monkeypatch.setattr(training_multi.single, "load_pixel_file", lambda _config: ([0, 1], None, None, None))
    monkeypatch.setattr(training_multi.single.torchinfo, "summary", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(training_multi.single, "reduce_mean", reduce_mean)
    monkeypatch.setattr(training_multi.single, "tree_io_counters", io_counters)
    monkeypatch.setattr(training_multi.single, "get_tensor_stats", tensor_stats)
    monkeypatch.setattr(training_multi.single, "get_gradient_stats", gradient_stats)
    monkeypatch.setattr(training_multi.single, "log_selected_gradient_histograms", histograms)
    monkeypatch.setattr(training_multi, "init_wandb", init_run)
    monkeypatch.setattr(training_multi.LOGGER, "disabled", True)
    # The cadences these expectations count in; testmode overrides them alike.
    monkeypatch.setattr(training_multi, "_LOSS_LOG_EVERY_STEPS", 10)
    monkeypatch.setattr(training_multi, "_IO_STATS_EVERY_STEPS", 100)
    monkeypatch.setattr(training_multi, "_GRADIENT_STATS_EVERY_STEPS", 1000)
    monkeypatch.setattr(dataloaders, "OntheflyPipeline", Pipeline)
    monkeypatch.setattr(builder, "build_encoder", Encoder)
    monkeypatch.setattr(builder, "build_loss", tracked_loss)
    config = {
        "forward_model": {"analysis": {"n_side": 2, "n_side_down": 1}},
        "training": {
            "tag": "performance", "records_pattern": "unused.tar",
            "physics_model": "onthefly_linear_shear", "physics_model_args": {},
            "encoder_models": [
                {"name": "first", "encoder_name": "first", "embed_dim": 2, "loss_function": "mse", "learning_rate": 0.001},
                {"name": "second", "encoder_name": "second", "embed_dim": 2, "loss_function": "mse", "learning_rate": 0.002},
            ],
            "batch_size": 2, "num_workers": 0, "num_epochs": 1, "max_steps": 105,
            "seed": 42, "device": "cpu", "use_ddp": False, "ddp_backend": "gloo",
            "grad_clip_max_norm": 1.0, "validation_every_steps": 0,
            "num_validation_examples": 2, "checkpoint_dir": str(tmp_path),
            "checkpoint_every_steps": 0, "resume_from_checkpoint": None,
            "use_wandb": True, "wandb_mode": "offline",
        },
    }
    return records, config


def _loss_logs(run):
    return [(data["Train/loss"], step) for data, step in run.logs if "Train/loss" in data]


def test_logs_per_parameter_residual_std_at_validation(training_harness):
    records, config = training_harness
    # Without a checkpoint dir no prediction files (and thus no plots) are written,
    # so this focuses on the numerical validation logging.
    config["training"].update(validation_every_steps=20, max_steps=45, checkpoint_dir=None)
    training_multi.train(config, device="cpu")

    assert records.runs
    for run in records.runs:
        validation_logs = [data for data, _step in run.logs if "Validation/loss" in data]
        assert validation_logs
        for data in validation_logs:
            residual_keys = [key for key in data if key.startswith("Validation/residual_std_")]
            assert residual_keys == ["Validation/residual_std_target_a"]
            assert isinstance(data["Validation/residual_std_target_a"], float)


def test_training_diagnostics_do_not_restart_the_training_stream(training_harness):
    """Validation must not restart the stream the training loop consumes.

    The W&B training-set diagnostics used to evaluate on the training loader.
    With persistent workers that reset its iterator at every validation, so
    each job trained on the start of the stream again and again.
    """
    records, config = training_harness
    config["training"].update(
        validation_every_steps=5, max_steps=23, num_validation_examples=4, checkpoint_dir=None,
    )

    result = training_multi.train(config, device="cpu")

    loaders = {loader.role: loader for loader in records.loaders}
    assert result["step"] == 23
    # The training loop reads one unbroken pass ...
    assert loaders["training"].batch_indices == list(range(23))
    # ... while the diagnostics read two batches at each of the four validations.
    assert loaders["training_eval"].batch_indices == [0, 1] * 4


def test_reports_one_vector_of_window_means_every_ten_steps(training_harness):
    records, config = training_harness
    result = training_multi.train(config, device="cpu")

    assert result["step"] == 105
    assert len(records.physics) == 1
    assert [loader.role for loader in records.loaders] == ["training", "validation", "training_eval"]
    assert [step for step, _values in records.reductions] == list(range(10, 101, 10))
    assert all(values.shape == (2,) for _step, values in records.reductions)
    for name, run in zip(("first", "second"), records.runs, strict=True):
        expected = [sum(records.losses[name][start:start + 10]) / 10 for start in range(0, 100, 10)]
        logged_losses = _loss_logs(run)
        assert [step for _value, step in logged_losses] == list(range(10, 101, 10))
        assert [value for value, _step in logged_losses] == pytest.approx(expected, rel=1e-5)
        state = result["models"][name]
        assert len(state["train_losses"]) == 10
        assert state["train_losses"] == pytest.approx(expected, rel=1e-5)
        checkpoint = torch.load(Path(state["checkpoint_dir"]) / "checkpoint-latest.pt", weights_only=False)
        assert checkpoint["step"] == 105
        assert checkpoint["train_losses"] == pytest.approx(expected, rel=1e-5)
        assert all(int(value["step"]) == 105 for value in state["optimizer"].state.values())
        assert any(
            not torch.equal(before, after)
            for before, after in zip(state["encoder"].initial_parameters, state["encoder"].parameters(), strict=True)
        )
        assert run.finished
    assert records.tensor_steps == [(step, kind) for step in range(10, 101, 10) for kind in ("maps", "labels")]


def test_diagnostics_are_sampled_and_skipped_after_warmup(training_harness):
    records, config = training_harness
    config["training"].update(max_steps=1005, checkpoint_dir=None)
    training_multi.train(config, device="cpu")

    # An initial baseline is permitted for interval I/O rates; no per-step polling.
    assert len(records.io_steps) <= 11
    assert set(records.io_steps) <= {0, *range(100, 1001, 100)}
    assert set(range(100, 1001, 100)) <= set(records.io_steps)
    assert records.gradient_steps == [(1000, "first"), (1000, "second")]
    assert records.histogram_steps == [(1000, "first"), (1000, "second")]
    assert records.tensor_steps == [(step, kind) for step in range(10, 101, 10) for kind in ("maps", "labels")]


@pytest.mark.parametrize("main_process,use_wandb", [(True, False), (False, True)])
def test_diagnostics_do_not_run_without_a_logging_run(training_harness, monkeypatch, main_process, use_wandb):
    records, config = training_harness
    config["training"].update(max_steps=105, checkpoint_dir=None, use_wandb=use_wandb)
    monkeypatch.setattr(training_multi.single, "_is_main_process", lambda: main_process)

    result = training_multi.train(config, device="cpu")

    assert result["step"] == 105
    assert not records.runs
    assert not records.io_steps
    assert not records.tensor_steps
    assert not records.gradient_steps
    assert not records.histogram_steps
    # Reporting reductions still follow the shared schedule on nonlogging ranks.
    assert [step for step, _values in records.reductions] == list(range(10, 101, 10))


def test_resume_uses_global_reporting_steps_and_fresh_window_counts(training_harness):
    records, config = training_harness
    first = training_multi.train(config, device="cpu")
    config["training"].update(
        max_steps=15,
        resume_from_checkpoint=str(Path(first["models"]["first"]["checkpoint_dir"]).parent),
    )
    resumed = training_multi.train(config, device="cpu")

    assert resumed["step"] == 120
    assert [step for step, _values in records.reductions][-2:] == [110, 120]
    assert len(records.tensor_steps) == 20
    for name, run in zip(("first", "second"), records.runs[2:], strict=True):
        values = records.losses[name]
        expected = [sum(values[105:110]) / 5, sum(values[110:120]) / 10]
        assert [step for _value, step in _loss_logs(run)] == [110, 120]
        assert [value for value, _step in _loss_logs(run)] == pytest.approx(expected, rel=1e-5)
        assert len(resumed["models"][name]["train_losses"]) == 12
        assert resumed["models"][name]["train_losses"][:10] == first["models"][name]["train_losses"]
        assert all(int(value["step"]) == 120 for value in resumed["models"][name]["optimizer"].state.values())


def test_loss_windows_span_short_epochs(training_harness, monkeypatch):
    records, config = training_harness
    original_iterator = dataloaders.OntheflyPipeline.__iter__

    def three_batches(loader):
        yield from islice(original_iterator(loader), 3)

    monkeypatch.setattr(dataloaders.OntheflyPipeline, "__iter__", three_batches)
    config["training"].update(num_epochs=4, max_steps=None, checkpoint_dir=None)

    result = training_multi.train(config, device="cpu")

    assert result["step"] == 12
    assert [step for step, _values in records.reductions] == [10]
    for name, run in zip(("first", "second"), records.runs, strict=True):
        expected = sum(records.losses[name][:10]) / 10
        assert _loss_logs(run)[0][1] == 10
        assert _loss_logs(run)[0][0] == pytest.approx(expected, rel=1e-5)
        assert result["models"][name]["train_losses"] == pytest.approx([expected], rel=1e-5)


class _CountingEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, inputs, weights):
        self.calls += 1
        values = inputs[0] * weights[0]
        return torch.stack((values.real.mean(dim=1), values.imag.mean(dim=1)), dim=1)


def test_mse_evaluation_encodes_once_and_preserves_metrics_and_predictions(tmp_path):
    encoder = _CountingEncoder()
    model = MSEModel(encoder, embed_dim=2, num_targets=1)
    with torch.no_grad():
        model.loss.linear.weight.copy_(torch.tensor([[2.0, -1.0]]))
        model.loss.linear.bias.fill_(0.5)
    batches = []
    expected_predictions = []
    for offset in (0.0, 0.2):
        real = torch.tensor([[1.0, 2.0], [3.0, 4.0]]) + offset
        imaginary = real / 4
        weights = torch.tensor([[1.0, 0.0], [0.5, 1.0]])
        targets = torch.tensor([[0.1], [0.9]])
        batches.append(([torch.complex(real, imaginary)], [weights], targets, torch.zeros(2)))
        expected_predictions.append((2 * (real * weights).mean(1) - (imaginary * weights).mean(1) + 0.5).unsqueeze(1))
    output = tmp_path / "mse.h5"

    metrics = training_multi.evaluate({"mse": model}, batches, "cpu", num_examples=4, predictions_paths={"mse": output})

    assert encoder.calls == 2
    expected_loss = sum(float(F.mse_loss(prediction, batch[2])) for prediction, batch in zip(expected_predictions, batches, strict=True)) / 2
    expected_residuals = torch.cat(
        [batch[2] - prediction for prediction, batch in zip(expected_predictions, batches, strict=True)]
    ).to(torch.float64)
    assert metrics["mse"]["loss"] == pytest.approx(expected_loss)
    assert metrics["mse"]["prediction_loss"] == pytest.approx(expected_loss)
    assert metrics["mse"]["residual_std"] == pytest.approx(expected_residuals.std(dim=0, unbiased=False).tolist())
    with h5py.File(output) as saved:
        torch.testing.assert_close(torch.from_numpy(saved["predictions"][:]), torch.cat(expected_predictions))
        torch.testing.assert_close(torch.from_numpy(saved["targets"][:]), torch.cat([batch[2] for batch in batches]))


def test_non_mse_evaluation_preserves_custom_loss_and_fresh_input_containers():
    original = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    calls = []

    class CustomLoss(nn.Module):
        def forward(self, inputs, _weights, _targets):
            calls.append("loss")
            inputs[0] = torch.zeros_like(inputs[0])
            return torch.tensor(7.25)

        def predict(self, inputs, _weights):
            calls.append("predict")
            torch.testing.assert_close(inputs[0], original)
            return inputs[0].mean(dim=1, keepdim=True)

    targets = torch.zeros(2, 1)
    metrics = training_multi.evaluate(
        {"custom": CustomLoss()}, [([original], [torch.ones_like(original)], targets, torch.zeros(2))], "cpu",
    )

    expected_residuals = (targets - original.mean(dim=1, keepdim=True)).to(torch.float64)
    assert calls == ["loss", "predict"]
    assert metrics["custom"]["loss"] == pytest.approx(7.25)
    assert metrics["custom"]["prediction_loss"] == pytest.approx(
        float(F.mse_loss(original.mean(dim=1, keepdim=True), targets))
    )
    assert metrics["custom"]["residual_std"] == pytest.approx(expected_residuals.std(dim=0, unbiased=False).tolist())


def test_mse_subclasses_keep_their_overridden_loss():
    class PenalizedMSE(MSEModel):
        def forward(self, inputs, weights, targets):
            return super().forward(inputs, weights, targets) + 3.0

    encoder = _CountingEncoder()
    model = PenalizedMSE(encoder, embed_dim=2, num_targets=1)
    real = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    batch = ([torch.complex(real, real / 4)], [torch.ones_like(real)], torch.zeros(2, 1), torch.zeros(2))

    metrics = training_multi.evaluate({"custom_mse": model}, [batch], "cpu")

    assert encoder.calls == 2
    assert metrics["custom_mse"]["loss"] == pytest.approx(metrics["custom_mse"]["prediction_loss"] + 3.0)


def test_ddp_excludes_only_geometry_buffers_and_preserves_checkpoint_state():
    from nestcorr.nestcorr import NestcorrBase

    def make_model():
        # Keep the real correlator type but use tiny buffers instead of loading
        # survey-scale pair geometry, which is irrelevant to DDP registration.
        correlator = NestcorrBase.__new__(NestcorrBase)
        nn.Module.__init__(correlator)
        correlator.register_buffer("pair_indices", torch.arange(4))
        level = nn.Module()
        level.register_buffer("pair_alignment", torch.ones(2, dtype=torch.complex64))
        correlator.levels = nn.ModuleList([level])
        model = nn.Module()
        model.encoder = nn.Module()
        model.encoder.correlator = correlator
        model.encoder.geometry_second_path = correlator
        model.encoder.norm = nn.BatchNorm1d(2)
        model.encoder.register_buffer("running_median", torch.tensor([1.0, 2.0]))
        # Root buffers precede child buffers in named_buffers(), so this alias
        # tests exclusion by identity rather than a correlator path prefix.
        model.register_buffer("geometry_alias", correlator.pair_indices)
        model.register_buffer("already_ignored", torch.tensor(1.0))
        model._ddp_params_and_buffers_to_ignore = {"already_ignored"}
        return model

    model = make_model()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    excluded = training_multi._exclude_static_ddp_buffers(model)

    assert excluded == {"geometry_alias", "encoder.correlator.levels.0.pair_alignment"}
    assert model._ddp_params_and_buffers_to_ignore == excluded | {"already_ignored"}
    assert "encoder.norm.running_mean" not in excluded
    assert "encoder.norm.running_var" not in excluded
    assert "encoder.norm.num_batches_tracked" not in excluded
    assert "encoder.running_median" not in excluded
    assert model.state_dict().keys() == before.keys()
    assert "encoder.geometry_second_path.pair_indices" in before
    restored = make_model()
    restored.load_state_dict(model.state_dict(), strict=True)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, before[name])
