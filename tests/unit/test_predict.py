
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.predict import generate_predictions
from src.transform_data import create_features


# Prepare synthetic inference observations
@pytest.fixture
def inference_data(sample_data, feature_config):

    df = create_features(
        sample_data,
        feature_config,
    )

    return df.tail(5).reset_index(drop=True)


# Simulate a previously trained model
@pytest.fixture
def model_bundle():

    model = Mock()

    model.predict.side_effect = (
        lambda X: np.full(len(X), 0.02)
    )

    return {
        "model": model,
        "features": [
            "ret_1",
            "ret_5",
            "ret_10",
            "vol_5",
            "vol_20",
            "sma_ratio_5",
            "sma_ratio_20",
        ],
        "training_end": "2025-08-01",
    }


# Verify the number of predictions
def test_prediction_count(
    inference_data,
    model_bundle,
):

    result = generate_predictions(
        inference_data,
        model_bundle,
    )

    assert len(result) == len(inference_data)


# Verify the prediction output schema
def test_prediction_columns(
    inference_data,
    model_bundle,
):

    result = generate_predictions(
        inference_data,
        model_bundle,
    )

    expected_columns = [
        "observation_date",
        "ticker",
        "current_close",
        "predicted_return",
        "predicted_next_close",
        "model_training_end",
    ]

    assert list(result.columns) == expected_columns


# Verify predicted return values
def test_predicted_returns(
    inference_data,
    model_bundle,
):

    result = generate_predictions(
        inference_data,
        model_bundle,
    )

    np.testing.assert_allclose(
        result["predicted_return"],
        0.02,
    )


# Verify conversion from predicted returns to prices
def test_predicted_next_close(
    inference_data,
    model_bundle,
):

    result = generate_predictions(
        inference_data,
        model_bundle,
    )

    expected = inference_data["close"] * 1.02

    np.testing.assert_allclose(
        result["predicted_next_close"],
        expected,
    )


# Verify that features follow the trained model's schema
def test_feature_order(
    inference_data,
    model_bundle,
):

    shuffled = inference_data[
        list(reversed(inference_data.columns))
    ]

    generate_predictions(
        shuffled,
        model_bundle,
    )

    model_input = (
        model_bundle["model"]
        .predict.call_args.args[0]
    )

    assert list(model_input.columns) == (
        model_bundle["features"]
    )


# Verify that inference never retrains the model
def test_no_retraining(
    inference_data,
    model_bundle,
):

    generate_predictions(
        inference_data,
        model_bundle,
    )

    model_bundle["model"].fit.assert_not_called()

    model_bundle["model"].predict.assert_called_once()


# Verify rejection of empty inference datasets
def test_empty_inference_data(
    inference_data,
    model_bundle,
):

    empty_data = inference_data.iloc[0:0]

    with pytest.raises(
        ValueError,
        match="Inference dataset is empty",
    ):

        generate_predictions(
            empty_data,
            model_bundle,
        )


# Verify rejection of missing input features
def test_missing_features(
    inference_data,
    model_bundle,
):

    invalid_data = inference_data.drop(
        columns=["ret_1"]
    )

    with pytest.raises(
        ValueError,
        match="Missing required features",
    ):

        generate_predictions(
            invalid_data,
            model_bundle,
        )


# Verify rejection of missing feature values
def test_missing_values(
    inference_data,
    model_bundle,
):

    invalid_data = inference_data.copy()

    invalid_data.loc[0, "ret_1"] = np.nan

    with pytest.raises(
        ValueError,
        match="missing values",
    ):

        generate_predictions(
            invalid_data,
            model_bundle,
        )


# Verify rejection of infinite feature values
def test_infinite_values(
    inference_data,
    model_bundle,
):

    invalid_data = inference_data.copy()

    invalid_data.loc[0, "ret_1"] = np.inf

    with pytest.raises(
        ValueError,
        match="infinite values",
    ):

        generate_predictions(
            invalid_data,
            model_bundle,
        )


# Verify rejection of invalid model predictions
def test_invalid_predictions(
    inference_data,
    model_bundle,
):

    model_bundle["model"].predict.side_effect = (
        lambda X: np.full(len(X), np.nan)
    )

    with pytest.raises(
        ValueError,
        match="invalid predictions",
    ):

        generate_predictions(
            inference_data,
            model_bundle,
        )


# Verify chronological prediction ordering
def test_prediction_order(
    inference_data,
    model_bundle,
):

    shuffled = inference_data.sample(
        frac=1,
        random_state=42,
    )

    result = generate_predictions(
        shuffled,
        model_bundle,
    )

    assert result[
        "observation_date"
    ].is_monotonic_increasing


# Verify preservation of model training metadata
def test_model_metadata(
    inference_data,
    model_bundle,
):

    result = generate_predictions(
        inference_data,
        model_bundle,
    )

    assert (
        result["model_training_end"]
        == model_bundle["training_end"]
    ).all()
