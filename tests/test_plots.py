from __future__ import annotations

import re

import pytest

np = pytest.importorskip("numpy")

_RESIDUAL_STD_TITLE = re.compile(r"^std\(residual\) = -?\d\.\d{3}e[+-]\d{2}$")


def test_parameter_names_from_physics_model_uses_all_params() -> None:
    from euclid_multiprobe_deeplss_training.plots import parameter_names_from_physics_model

    class PhysicsModel:
        params = ["omega_m", "sigma8"]

    assert parameter_names_from_physics_model(PhysicsModel()) == ["omega_m", "sigma8"]


def test_plot_targets_vs_predictions_labels_panels() -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from euclid_multiprobe_deeplss_training.plots import plot_targets_vs_predictions

    targets = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    predictions = np.array([[0.1, 0.25], [0.35, 0.45], [0.45, 0.65]])

    fig = plot_targets_vs_predictions(targets, predictions, ["omega_m", "sigma8"])

    assert fig.axes[0].get_xlabel() == "Target: omega_m"
    assert fig.axes[0].get_ylabel() == "Prediction: omega_m"
    assert fig.axes[1].get_xlabel() == "Target: sigma8"
    assert fig.axes[1].get_ylabel() == "Prediction: sigma8"
    assert _RESIDUAL_STD_TITLE.match(fig.axes[0].get_title())
    assert _RESIDUAL_STD_TITLE.match(fig.axes[1].get_title())
    plt.close(fig)


def test_plot_prediction_differences_labels_panels() -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from euclid_multiprobe_deeplss_training.plots import plot_prediction_differences

    targets = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
    predictions = np.array([[0.1, 0.25], [0.35, 0.45], [0.45, 0.65], [0.65, 0.85]])

    fig = plot_prediction_differences(targets, predictions, ["omega_m", "sigma8"])

    assert fig.axes[0].get_xlabel() == "Difference: omega_m"
    assert fig.axes[0].get_ylabel() == "Count"
    assert fig.axes[1].get_xlabel() == "Difference: sigma8"
    assert fig.axes[1].get_ylabel() == "Count"
    assert _RESIDUAL_STD_TITLE.match(fig.axes[0].get_title())
    assert _RESIDUAL_STD_TITLE.match(fig.axes[1].get_title())
    # Each populated panel holds a histogram.
    assert len(fig.axes[0].patches) > 0
    assert len(fig.axes[1].patches) > 0
    plt.close(fig)
