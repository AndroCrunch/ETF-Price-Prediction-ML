
import numpy as np
import pandas as pd

from src.transform_data import create_features


# Verify that all expected features are generated
def test_feature_columns(sample_data, feature_config):

    result = create_features(
        sample_data,
        feature_config,
    )

    expected_columns = [
        "ret_1",
        "ret_5",
        "ret_10",
        "vol_5",
        "vol_20",
        "sma_ratio_5",
        "sma_ratio_20",
        "target",
    ]

    for column in expected_columns:
        assert column in result.columns


# Verify daily return calculations
def test_daily_return(sample_data, feature_config):

    result = create_features(
        sample_data,
        feature_config,
    )

    expected = (
        sample_data["close"].iloc[1]
        / sample_data["close"].iloc[0]
        - 1
    )

    assert np.isclose(
        result["ret_1"].iloc[1],
        expected,
    )


# Verify five-day return calculations
def test_five_day_return(sample_data, feature_config):

    result = create_features(
        sample_data,
        feature_config,
    )

    expected = (
        sample_data["close"].iloc[5]
        / sample_data["close"].iloc[0]
        - 1
    )

    assert np.isclose(
        result["ret_5"].iloc[5],
        expected,
    )


# Verify rolling volatility calculations
def test_rolling_volatility(sample_data, feature_config):

    result = create_features(
        sample_data,
        feature_config,
    )

    expected = (
        sample_data["close"]
        .pct_change()
        .rolling(5)
        .std()
    )

    np.testing.assert_allclose(
        result["vol_5"].to_numpy(),
        expected.to_numpy(),
        equal_nan=True,
    )


# Verify moving-average ratio calculations
def test_sma_ratio(sample_data, feature_config):

    result = create_features(
        sample_data,
        feature_config,
    )

    expected = (
        sample_data["close"]
        / sample_data["close"].rolling(5).mean()
        - 1
    )

    np.testing.assert_allclose(
        result["sma_ratio_5"].to_numpy(),
        expected.to_numpy(),
        equal_nan=True,
    )


# Verify that the target represents the next day's return
def test_target_calculation(sample_data, feature_config):

    result = create_features(
        sample_data,
        feature_config,
    )

    expected = (
        sample_data["close"].shift(-1)
        / sample_data["close"]
        - 1
    )

    np.testing.assert_allclose(
        result["target"].to_numpy(),
        expected.to_numpy(),
        equal_nan=True,
    )


# Verify that the latest observation has no known target
def test_last_target_is_missing(
    sample_data,
    feature_config,
):

    result = create_features(
        sample_data,
        feature_config,
    )

    assert pd.isna(result["target"].iloc[-1])


# Verify that observations are sorted chronologically
def test_chronological_order(
    sample_data,
    feature_config,
):

    shuffled = sample_data.sample(
        frac=1,
        random_state=42,
    )

    result = create_features(
        shuffled,
        feature_config,
    )

    assert result["date"].is_monotonic_increasing


# Verify that future prices cannot affect historical features
def test_no_future_data_leakage(
    sample_data,
    feature_config,
):

    cutoff = 100

    original = create_features(
        sample_data.copy(),
        feature_config,
    )

    modified_data = sample_data.copy()

    modified_data.loc[
        cutoff:, "close"
    ] *= 2

    modified = create_features(
        modified_data,
        feature_config,
    )

    feature_columns = [
        "ret_1",
        "ret_5",
        "ret_10",
        "vol_5",
        "vol_20",
        "sma_ratio_5",
        "sma_ratio_20",
    ]

    np.testing.assert_allclose(
        original[feature_columns]
        .iloc[:cutoff]
        .to_numpy(),

        modified[feature_columns]
        .iloc[:cutoff]
        .to_numpy(),

        equal_nan=True,
    )
