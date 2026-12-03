from __future__ import annotations

import sys
import types

import pytest

from euclid_multiprobe_deeplss_training.cli import main


def test_info_command_prints_package_name(capsys) -> None:
    exit_code = main(["info"])

    captured = capsys.readouterr()

    assert exit_code == 0
    assert "euclid-multiprobe-deeplss-training" in captured.out


def test_train_command_passes_cli_overrides(monkeypatch) -> None:
    calls = []
    fake_training = types.ModuleType("euclid_multiprobe_deeplss_training.training")

    def fake_train_from_config(config_path, **kwargs):
        calls.append((config_path, kwargs))
        return {"step": 0}

    fake_training.train_from_config = fake_train_from_config
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.training", fake_training)

    exit_code = main(
        [
            "--config",
            "configs/example.yaml",
            "train",
            "--resume-from-checkpoint",
            "checkpoint.pt",
            "--checkpoint-dir",
            "checkpoints",
            "--max-steps",
            "10",
            "--device",
            "cpu",
            "--wandb-mode",
            "disabled",
        ]
    )

    assert exit_code == 0
    assert calls == [
        (
            "configs/example.yaml",
            {
                "resume_from_checkpoint": "checkpoint.pt",
                "checkpoint_dir": "checkpoints",
                "max_steps": 10,
                "device": "cpu",
                "wandb_mode": "disabled",
                "tag": "test-run",
                "testmode": False,
            },
        )
    ]


def test_train_command_passes_testmode(monkeypatch) -> None:
    calls = []
    fake_training = types.ModuleType("euclid_multiprobe_deeplss_training.training")
    fake_training.train_from_config = lambda config_path, **kwargs: calls.append((config_path, kwargs))
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.training", fake_training)

    assert main(["--config", "configs/example.yaml", "train", "--testmode"]) == 0
    assert calls[0][0] == "configs/example.yaml"
    assert calls[0][1]["testmode"] is True


def test_train_multi_command_passes_testmode(monkeypatch) -> None:
    calls = []
    fake_training = types.ModuleType("euclid_multiprobe_deeplss_training.training_multi")
    fake_training.train_from_config = lambda config_path, **kwargs: calls.append((config_path, kwargs))
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.training_multi", fake_training)

    assert main(["--config", "configs/example.yaml", "train_multi", "--testmode"]) == 0
    assert calls[0][0] == "configs/example.yaml"
    assert calls[0][1]["testmode"] is True


def test_train_command_passes_multiple_configs(monkeypatch) -> None:
    calls = []
    fake_training = types.ModuleType("euclid_multiprobe_deeplss_training.training")
    fake_training.train_from_config = lambda config_path, **_kwargs: calls.append(config_path)
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.training", fake_training)

    assert main(["--config", "base.yaml", "override.yaml", "train"]) == 0
    assert calls == [["base.yaml", "override.yaml"]]


def test_webdataset_command_passes_config_and_overrides(monkeypatch) -> None:
    calls = []
    fake_webdataset = types.ModuleType("euclid_multiprobe_deeplss_training.webdataset")

    def fake_webdataset_from_config(config_path, **kwargs):
        calls.append((config_path, kwargs))

    fake_webdataset.webdataset_from_config = fake_webdataset_from_config
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.webdataset", fake_webdataset)

    assert main([
        "--config", "base.yaml", "override.yaml", "webdataset",
        "--output-dir", "records", "--indices", "3>5", "--max-sleep", "0",
    ]) == 0
    assert calls == [
        (["base.yaml", "override.yaml"], {
            "input_dir": None,
            "output_dir": "records",
            "indices": "3>5",
            "cosmogrid_version": None,
            "file_suffix": None,
            "max_sleep": 0.0,
            "n_cosmos_per_file": None,
            "debug": None,
        })
    ]


def test_predict_command_passes_cli_arguments(monkeypatch) -> None:
    calls = []
    fake_prediction = types.ModuleType("euclid_multiprobe_deeplss_training.prediction")

    def fake_predict_from_config(config_path, **kwargs):
        calls.append((config_path, kwargs))

    fake_prediction.predict_from_config = fake_predict_from_config
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.prediction", fake_prediction)

    exit_code = main(
        [
            "--config",
            "config.yaml",
            "predict",
            "--checkpoint",
            "model.pt",
            "--output-file",
            "predictions.h5",
            "--batch-size",
            "64",
            "--device",
            "cpu",
        ]
    )

    assert exit_code == 0
    assert calls == [
        (
            "config.yaml",
            {
                "checkpoint": "model.pt",
                "output_file": "predictions.h5",
                "batch_size": 64,
                "device": "cpu",
            },
        )
    ]


def test_predict_command_requires_config() -> None:
    with pytest.raises(ValueError, match="predict command requires --config"):
        main(["predict", "--checkpoint", "model.pt", "--output-file", "predictions.h5"])


def test_likelihood_command_passes_files_and_device(monkeypatch) -> None:
    calls = []
    fake_module = types.ModuleType("euclid_multiprobe_deeplss_training.likelihood.training")
    fake_module.train_likelihood_from_config = lambda config, **kwargs: calls.append((config, kwargs))
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.likelihood.training", fake_module)

    assert main([
        "--config", "config.yaml", "likelihood", "--input-file", "predictions.h5",
        "--output-file", "likelihood.pt", "--device", "cpu",
    ]) == 0
    assert calls == [("config.yaml", {
        "input_file": "predictions.h5", "output_file": "likelihood.pt", "device": "cpu",
    })]


def test_train_from_config_reads_master_config_sections(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("wandb")

    from euclid_multiprobe_deeplss_training import training

    config_path = tmp_path / "training.yaml"
    config_path.write_text(
        "\n".join(
            [
                "forward_model:",
                "  survey: euclid",
                "  params:",
                "    omega_m: 0.3",
                "training:",
                "  records_pattern: records/*.tar",
                "  max_steps: 0",
                "  use_wandb: false",
            ]
        ),
        encoding="utf-8",
    )

    captured = {}

    def fake_train(config_or_path, *, device=None):
        captured["config"] = config_or_path
        captured["device"] = device
        return {"step": 0}

    monkeypatch.setattr(training, "train", fake_train)

    result = training.train_from_config(config_path, device="cpu")

    assert result == {"step": 0}
    assert captured["device"] == "cpu"
    assert captured["config"]["forward_model"] == {"survey": "euclid", "params": {"omega_m": 0.3}}
    assert captured["config"]["training"]["records_pattern"] == "records/*.tar"


def test_train_from_config_merges_comma_separated_config_paths(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("wandb")

    from euclid_multiprobe_deeplss_training import training

    base = tmp_path / "base.yaml"
    override = tmp_path / "override.yaml"
    base.write_text(
        "training:\n  batch_size: 32\n  model:\n    width: 64\n    depth: 2\n",
        encoding="utf-8",
    )
    override.write_text(
        "training:\n  batch_size: 8\n  model:\n    depth: 4\n",
        encoding="utf-8",
    )
    captured = {}

    def fake_train(config_or_path, *, device=None):
        captured["config"] = config_or_path
        return {"step": 0}

    monkeypatch.setattr(training, "train", fake_train)

    result = training.train_from_config(f"{base},{override}")

    assert result == {"step": 0}
    assert captured["config"]["training"] == {
        "batch_size": 8,
        "model": {"width": 64, "depth": 4},
    }


def test_apply_testmode_overrides_schedule_and_logs_changes() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("wandb")

    from euclid_multiprobe_deeplss_training import training

    config = {
        "validation_every_steps": 1000,
        "checkpoint_every_steps": 10000,
        "num_validation_examples": 1000,
    }
    constants = {
        "_LOSS_LOG_EVERY_STEPS": 20,
        "_IO_STATS_EVERY_STEPS": 1000,
        "_GRADIENT_STATS_EVERY_STEPS": 1000,
    }
    messages: list[str] = []

    training._apply_testmode(config, constants, types.SimpleNamespace(warning=messages.append))

    assert config == {
        "validation_every_steps": 10,
        "checkpoint_every_steps": 20,
        "num_validation_examples": 10,
    }
    assert constants == {
        "_LOSS_LOG_EVERY_STEPS": 10,
        "_IO_STATS_EVERY_STEPS": 20,
        "_GRADIENT_STATS_EVERY_STEPS": 20,
    }
    logged = "\n".join(messages)
    assert "TESTMODE" in logged
    assert "training.validation_every_steps: 1000 -> 10" in logged
    assert "training.checkpoint_every_steps: 10000 -> 20" in logged
    assert "training.num_validation_examples: 1000 -> 10" in logged
    assert "_LOSS_LOG_EVERY_STEPS: 20 -> 10" in logged
    assert "_IO_STATS_EVERY_STEPS: 1000 -> 20" in logged
    assert "_GRADIENT_STATS_EVERY_STEPS: 1000 -> 20" in logged


def _testmode_config_file(tmp_path):
    config_path = tmp_path / "training.yaml"
    config_path.write_text(
        "training:\n"
        "  validation_every_steps: 1000\n"
        "  checkpoint_every_steps: 10000\n"
        "  num_validation_examples: 1000\n",
        encoding="utf-8",
    )
    return config_path


def test_train_from_config_testmode_uses_fast_schedule(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("wandb")

    from euclid_multiprobe_deeplss_training import training

    captured = {}
    monkeypatch.setattr(training, "train", lambda cfg, *, device=None: captured.update(config=cfg) or {"step": 0})
    for name in ("_LOSS_LOG_EVERY_STEPS", "_IO_STATS_EVERY_STEPS", "_GRADIENT_STATS_EVERY_STEPS"):
        monkeypatch.setattr(training, name, getattr(training, name))

    training.train_from_config(_testmode_config_file(tmp_path), testmode=True)

    settings = captured["config"]["training"]
    assert settings["validation_every_steps"] == 10
    assert settings["checkpoint_every_steps"] == 20
    assert settings["num_validation_examples"] == 10
    assert training._LOSS_LOG_EVERY_STEPS == 10
    assert training._IO_STATS_EVERY_STEPS == 20
    assert training._GRADIENT_STATS_EVERY_STEPS == 20


def test_train_multi_from_config_testmode_uses_fast_schedule(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("wandb")

    from euclid_multiprobe_deeplss_training import training_multi

    captured = {}
    monkeypatch.setattr(training_multi, "train", lambda cfg, *, device=None: captured.update(config=cfg) or {"step": 0})
    for name in ("_LOSS_LOG_EVERY_STEPS", "_IO_STATS_EVERY_STEPS", "_GRADIENT_STATS_EVERY_STEPS"):
        monkeypatch.setattr(training_multi, name, getattr(training_multi, name))

    training_multi.train_from_config(_testmode_config_file(tmp_path), testmode=True)

    settings = captured["config"]["training"]
    assert settings["validation_every_steps"] == 10
    assert settings["checkpoint_every_steps"] == 20
    assert settings["num_validation_examples"] == 10
    assert training_multi._LOSS_LOG_EVERY_STEPS == 10
    assert training_multi._IO_STATS_EVERY_STEPS == 20
    assert training_multi._GRADIENT_STATS_EVERY_STEPS == 20


def test_reduce_mean_without_initialized_process_group_returns_local_copy() -> None:
    torch = pytest.importorskip("torch")

    from euclid_multiprobe_deeplss_training import training

    value = torch.tensor(3.5, requires_grad=True)

    reduced = training.reduce_mean(value)

    assert reduced.item() == pytest.approx(3.5)
    assert reduced is not value
    assert not reduced.requires_grad


def test_train_passes_forward_model_to_onthefly_pipeline(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("wandb")

    from euclid_multiprobe_deeplss_training import training

    calls = []

    class FakePhysicsModel:
        def __init__(self, forward_model):
            self.forward_model = forward_model

    class FakePipeline:
        def __init__(self, records_pattern, physics_model, *, batch_size, num_workers):
            calls.append((records_pattern, physics_model.forward_model, batch_size, num_workers))

        def __iter__(self):
            yield torch.tensor([[1.0, 2.0]]), torch.tensor([[0.5]])

    monkeypatch.setattr(training, "OntheflyPhysicsModelLinear", FakePhysicsModel)
    monkeypatch.setattr(training, "OntheflyPipeline", FakePipeline)

    training.train(
        {
            "records_pattern": "records/*.tar",
            "forward_model": {"survey": "euclid"},
            "max_steps": 1,
            "validation_fraction": 0.0,
            "use_wandb": False,
            "num_targets": 1,
            "hidden_channels": 2,
            "num_blocks": 1,
        },
        device="cpu",
    )

    assert calls == [("records/*.tar", {"survey": "euclid"}, 32, 0)]


def test_datastats_command_requires_config() -> None:
    with pytest.raises(ValueError, match="datastats command requires --config"):
        main(["datastats"])


def test_datastats_command_passes_config(monkeypatch) -> None:
    calls = []
    fake_datastats = types.ModuleType("euclid_multiprobe_deeplss_training.datastats")

    def fake_datastats_from_config(config_path):
        calls.append(config_path)
        return []

    fake_datastats.datastats_from_config = fake_datastats_from_config
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.datastats", fake_datastats)

    exit_code = main(["--config", "configs/example.yaml", "datastats"])

    assert exit_code == 0
    assert calls == ["configs/example.yaml"]


def test_modelprofile_command_requires_config() -> None:
    with pytest.raises(ValueError, match="modelprofile command requires --config"):
        main(["modelprofile"])


def test_modelprofile_command_passes_config(monkeypatch) -> None:
    calls = []
    fake_modelprofile = types.ModuleType("euclid_multiprobe_deeplss_training.modelprofile")

    def fake_modelprofile_from_config(config_path, **kwargs):
        calls.append((config_path, kwargs))
        return None

    fake_modelprofile.modelprofile_from_config = fake_modelprofile_from_config
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.modelprofile", fake_modelprofile)

    exit_code = main(["--config", "configs/example.yaml", "modelprofile"])

    assert exit_code == 0
    assert calls == [("configs/example.yaml", {})]


def test_calccls_command_requires_config() -> None:
    with pytest.raises(ValueError, match="calccls command requires --config"):
        main(["calccls"])


def test_calccls_command_passes_config(monkeypatch) -> None:
    calls = []
    fake_calccls = types.ModuleType("euclid_multiprobe_deeplss_training.calccls")

    def fake_calccls_from_config(config_path, **kwargs):
        calls.append((config_path, kwargs))

    fake_calccls.calccls_from_config = fake_calccls_from_config
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.calccls", fake_calccls)

    exit_code = main(["--config", "configs/example.yaml", "calccls", "--output-path", "spectra/results.h5"])

    assert exit_code == 0
    assert calls == [("configs/example.yaml", {"output_path": "spectra/results.h5"})]


def test_calccorrs_command_requires_config() -> None:
    with pytest.raises(ValueError, match="calccorrs command requires --config"):
        main(["calccorrs"])


def test_calccorrs_command_passes_device_and_output_options(monkeypatch) -> None:
    calls = []
    fake_calccorrs = types.ModuleType("euclid_multiprobe_deeplss_training.calccorrs")

    def fake_calccorrs_from_config(config_path, **kwargs):
        calls.append((config_path, kwargs))

    fake_calccorrs.calccorrs_from_config = fake_calccorrs_from_config
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.calccorrs", fake_calccorrs)

    exit_code = main(
        [
            "--config",
            "configs/example.yaml",
            "calccorrs",
            "--device",
            "cpu",
            "--output-dir",
            "correlations",
            "--num-batches-per-file",
            "4",
            "--file-index",
            "3",
            "--dataset-split",
            "validation",
        ]
    )

    assert exit_code == 0
    assert calls == [
        (
            "configs/example.yaml",
            {
                "output_dir": "correlations",
                "num_batches_per_file": 4,
                "file_index": 3,
                "dataset_split": "validation",
                "device": "cpu",
            },
        )
    ]


def test_calccorrs_command_preserves_configured_cache_and_device(monkeypatch) -> None:
    calls = []
    fake_calccorrs = types.ModuleType("euclid_multiprobe_deeplss_training.calccorrs")
    fake_calccorrs.calccorrs_from_config = lambda config, **kwargs: calls.append((config, kwargs))
    monkeypatch.setitem(sys.modules, "euclid_multiprobe_deeplss_training.calccorrs", fake_calccorrs)

    assert main(["--config", "base.yaml", "local.yaml", "calccorrs"]) == 0

    assert calls == [
        (["base.yaml", "local.yaml"], {
            "output_dir": "corrs", "num_batches_per_file": 100, "file_index": 0, "dataset_split": "training",
        })
    ]


def test_calccorrs_help_describes_cached_bins_and_hdf5(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["calccorrs", "--help"])

    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--pairs" not in help_text
    assert "calccorrs.pairs_filename" in help_text
    assert "saved output bins" in " ".join(help_text.split())
    assert "HDF5" in help_text
    assert "tar shard" not in help_text


def test_calccorrs_rejects_pairs_cli_option(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--config", "config.yaml", "calccorrs", "--pairs", "pairs.h5"])

    assert exc.value.code == 2
    assert "unrecognized arguments: --pairs" in capsys.readouterr().err
