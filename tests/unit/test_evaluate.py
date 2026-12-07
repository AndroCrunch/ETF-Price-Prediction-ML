
import numpy as np
import pytest

from src.evaluate import calculate_metrics


# Verify metrics for perfect predictions
def test_perfect_predictions():

    y_true = np.array([0.01, -0.02, 0.03])
    y_pred = y_true.copy()

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["r2"] == pytest.approx(1.0)
    assert metrics["directional_accuracy"] == pytest.approx(1.0)


# Verify mean absolute error
def test_mae():

    y_true = np.array([0.01, -0.02])
    y_pred = np.array([0.02, 0.01])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(0.02)


# Verify root mean squared error
def test_rmse():

    y_true = np.array([0.01, -0.02])
    y_pred = np.array([0.02, 0.01])

    metrics = calculate_metrics(y_true, y_pred)

    expected = np.sqrt(
        (0.01 ** 2 + 0.03 ** 2) / 2
    )

    assert metrics["rmse"] == pytest.approx(expected)


# Verify the coefficient of determination
def test_r2():

    y_true = np.array([-0.01, 0.0, 0.01])
    y_pred = np.array([0.0, 0.0, 0.0])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["r2"] == pytest.approx(0.0)


# Verify partially correct directional predictions
def test_directional_accuracy():

    y_true = np.array([0.01, -0.02, 0.03, -0.01])
    y_pred = np.array([0.02, -0.01, -0.01, 0.02])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["directional_accuracy"] == pytest.approx(0.5)


# Verify the zero-return benchmark
def test_zero_return_baseline():

    y_true = np.array([0.01, -0.02, 0.03])
    y_pred = np.zeros_like(y_true)

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(0.02)

    assert metrics["rmse"] == pytest.approx(
        np.sqrt(np.mean(y_true ** 2))
    )

    assert metrics["directional_accuracy"] == pytest.approx(0.0)


# Verify predictions with completely incorrect directions
def test_incorrect_directions():

    y_true = np.array([0.01, -0.02, 0.03])
    y_pred = -y_true

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["directional_accuracy"] == pytest.approx(0.0)


# Verify that a poor model can produce negative R-squared
def test_negative_r2():

    y_true = np.array([-0.01, 0.0, 0.01])
    y_pred = np.array([0.1, 0.1, 0.1])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["r2"] < 0
