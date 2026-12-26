
import joblib
import numpy as np
import pandas as pd
import pytest

from src.validate_data import validate_data
from src.transform_data import create_features
from src.split_data import split_data
from src.train import create_model, get_feature_columns
from src.evaluate import calculate_metrics
from src.predict import generate_predictions


# Prepare datasets and train a lightweight XGBoost model
@pytest.fixture
def trained_pipeline(
    sample_data,
    validation_config,
    feature_config,
    split_config,
):

    errors = validate_data(
        sample_data,
        validation_config,
        "BBUS",
    )

    assert not errors

    df = create_features(
        sample_data,
        feature_config,
    )

    features = get_feature_columns(feature_config)

    df = df.dropna(
        subset=features
    ).reset_index(drop=True)

    train, test, inference = split_data(
        df,
        split_config,
    )

    model_config = {
        "n_estimators": 10,
        "max_depth": 2,
        "learning_rate": 0.1,
        "random_state": 42,
        "n_jobs": 1,
    }

    model = create_model(model_config)

    final_train = train.tail(100)

    model.fit(
        final_train[features],
        final_train["target"],
    )

    model_bundle = {
        "model": model,
        "features": features,
        "training_end": str(
            final_train["date"].max()
        ),
        "hyperparameters": model_config,
    }

    return model_bundle, test, inference


# Verify that serialization preserves model predictions
def test_model_serialization(
    trained_pipeline,
    tmp_path,
):

    model_bundle, test, _ = trained_pipeline

    path = tmp_path / "xgboost.joblib"

    joblib.dump(model_bundle, path)

    loaded_bundle = joblib.load(path)

    features = model_bundle["features"]

    original_predictions = model_bundle["model"].predict(
        test[features]
    )

    loaded_predictions = loaded_bundle["model"].predict(
        test[features]
    )

    np.testing.assert_allclose(
        original_predictions,
        loaded_predictions,
        rtol=1e-6,
        atol=1e-8,
    )

    assert loaded_bundle["features"] == features

    assert loaded_bundle["training_end"] == (
        model_bundle["training_end"]
    )


# Verify compatibility between training and evaluation
def test_model_evaluation(trained_pipeline):

    model_bundle, test, _ = trained_pipeline

    features = model_bundle["features"]

    predictions = model_bundle["model"].predict(
        test[features]
    )

    metrics = calculate_metrics(
        test["target"].to_numpy(),
        predictions,
    )

    assert np.isfinite(
        list(metrics.values())
    ).all()

    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0

    assert 0 <= metrics["directional_accuracy"] <= 1

    assert len(predictions) == len(test)


# Verify independent inference using a saved model
def test_saved_model_inference(
    trained_pipeline,
    tmp_path,
):

    model_bundle, _, inference = trained_pipeline

    path = tmp_path / "xgboost.joblib"

    joblib.dump(model_bundle, path)

    loaded_bundle = joblib.load(path)

    predictions = generate_predictions(
        inference,
        loaded_bundle,
    )

    assert len(predictions) == len(inference)

    assert np.isfinite(
        predictions["predicted_return"]
    ).all()

    assert np.isfinite(
        predictions["predicted_next_close"]
    ).all()

    expected_prices = (
        predictions["current_close"]
        * (1 + predictions["predicted_return"])
    )

    np.testing.assert_allclose(
        predictions["predicted_next_close"],
        expected_prices,
    )


# Verify that inference preserves the trained model
def test_inference_model_immutability(
    trained_pipeline,
):

    model_bundle, _, inference = trained_pipeline

    model = model_bundle["model"]

    before = bytes(
        model.get_booster().save_raw()
    )

    generate_predictions(
        inference,
        model_bundle,
    )

    after = bytes(
        model.get_booster().save_raw()
    )

    assert before == after


# Verify prediction compatibility with Parquet storage
def test_prediction_storage(
    trained_pipeline,
    tmp_path,
):

    model_bundle, _, inference = trained_pipeline

    predictions = generate_predictions(
        inference,
        model_bundle,
    )

    path = tmp_path / "predictions.parquet"

    predictions.to_parquet(path, index=False)

    loaded_predictions = pd.read_parquet(path)

    pd.testing.assert_frame_equal(
        predictions,
        loaded_predictions,
    )
