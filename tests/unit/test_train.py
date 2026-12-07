
import numpy as np
import pytest

from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from src.train import (
    get_feature_columns,
    create_model,
    calculate_metrics,
)

from src.transform_data import create_features


# Provide a lightweight model configuration for testing
@pytest.fixture
def model_config():
    return {
        "n_estimators": 10,
        "max_depth": 2,
        "learning_rate": 0.1,
        "random_state": 42,
        "n_jobs": 1,
    }


# Prepare labelled training observations
@pytest.fixture
def training_data(sample_data, feature_config):

    df = create_features(
        sample_data,
        feature_config,
    )

    features = get_feature_columns(feature_config)

    df = df.dropna(
        subset=features + ["target"]
    )

    return df[features], df["target"]


# Verify the expected feature schema
def test_feature_selection(feature_config):

    features = get_feature_columns(feature_config)

    expected = [
        "ret_1",
        "ret_5",
        "ret_10",
        "vol_5",
        "vol_20",
        "sma_ratio_5",
        "sma_ratio_20",
    ]

    assert features == expected


# Verify model type and hyperparameters
def test_model_initialization(model_config):

    model = create_model(model_config)

    assert isinstance(model, XGBRegressor)

    for name, value in model_config.items():
        assert model.get_params()[name] == value


# Verify that the model can be fitted
def test_model_training(training_data, model_config):

    X, y = training_data

    model = create_model(model_config)
    model.fit(X, y)

    assert model.get_booster() is not None


# Verify the number of generated predictions
def test_prediction_shape(training_data, model_config):

    X, y = training_data

    model = create_model(model_config)
    model.fit(X, y)

    predictions = model.predict(X.tail(10))

    assert predictions.shape == (10,)


# Verify that predictions contain valid numerical values
def test_prediction_values(training_data, model_config):

    X, y = training_data

    model = create_model(model_config)
    model.fit(X, y)

    predictions = model.predict(X)

    assert np.isfinite(predictions).all()


# Verify reproducibility with a fixed random seed
def test_model_reproducibility(
    training_data,
    model_config,
):

    X, y = training_data

    model_a = create_model(model_config)
    model_b = create_model(model_config)

    model_a.fit(X, y)
    model_b.fit(X, y)

    np.testing.assert_allclose(
        model_a.predict(X),
        model_b.predict(X),
        rtol=1e-6,
        atol=1e-8,
    )


# Verify rolling-window chronology and temporal gaps
def test_rolling_window_validation(training_data):

    X, _ = training_data

    cv = TimeSeriesSplit(
        n_splits=5,
        max_train_size=100,
        test_size=10,
        gap=1,
    )

    splits = list(cv.split(X))

    assert len(splits) == 5

    for train_idx, val_idx in splits:

        assert len(train_idx) <= 100
        assert len(val_idx) == 10

        assert train_idx.max() < val_idx.min()

        gap = val_idx.min() - train_idx.max() - 1

        assert gap == 1

        assert set(train_idx).isdisjoint(val_idx)


# Verify metrics for perfect predictions
def test_perfect_training_metrics():

    y_true = np.array([0.01, -0.02, 0.03])
    y_pred = y_true.copy()

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["directional_accuracy"] == pytest.approx(1.0)


# Verify metrics for imperfect predictions
def test_training_metric_calculation():

    y_true = np.array([0.01, -0.02])
    y_pred = np.array([0.02, 0.01])

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(0.02)

    assert metrics["rmse"] == pytest.approx(
        np.sqrt(0.0005)
    )

    assert metrics["directional_accuracy"] == pytest.approx(0.5)
