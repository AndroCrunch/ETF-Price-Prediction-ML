
import numpy as np
import pandas as pd

from src.validate_data import validate_data


# Verify acceptance of valid historical data
def test_valid_data(sample_data, validation_config):

    errors = validate_data(
        sample_data,
        validation_config,
        "BBUS",
    )

    assert errors == []


# Verify rejection of empty datasets
def test_empty_dataset(sample_data, validation_config):

    df = sample_data.iloc[0:0]

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert "Dataset is empty." in errors


# Verify rejection of missing columns
def test_missing_columns(sample_data, validation_config):

    df = sample_data.drop(columns=["close"])

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert any(
        "Missing required columns" in error
        for error in errors
    )


# Verify rejection of insufficient historical data
def test_insufficient_observations(
    sample_data,
    validation_config,
):

    df = sample_data.head(50)

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert any(
        "Insufficient observations" in error
        for error in errors
    )


# Verify rejection of missing values
def test_missing_values(sample_data, validation_config):

    df = sample_data.copy()

    df.loc[10, "close"] = np.nan

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert "Dataset contains missing values." in errors


# Verify rejection of duplicate dates
def test_duplicate_dates(sample_data, validation_config):

    df = sample_data.copy()

    df.loc[10, "date"] = df.loc[9, "date"]

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert "Dataset contains duplicate dates." in errors


# Verify rejection of invalid dates
def test_invalid_dates(sample_data, validation_config):

    df = sample_data.copy()

    df["date"] = df["date"].astype(str)
    df.loc[10, "date"] = "invalid-date"

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert "Dataset contains invalid dates." in errors


# Verify chronological ordering
def test_unsorted_dates(sample_data, validation_config):

    df = sample_data.sample(
        frac=1,
        random_state=42,
    )

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert "Dates are not chronologically sorted." in errors


# Verify rejection of incorrect numerical types
def test_invalid_data_types(
    sample_data,
    validation_config,
):

    df = sample_data.copy()

    df["close"] = df["close"].astype(str)

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert any(
        "Invalid numerical data types" in error
        for error in errors
    )


# Verify rejection of infinite values
def test_infinite_values(sample_data, validation_config):

    df = sample_data.copy()

    df.loc[10, "close"] = np.inf

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert "Dataset contains infinite values." in errors


# Verify rejection of non-positive prices
def test_invalid_prices(sample_data, validation_config):

    df = sample_data.copy()

    df.loc[10, "close"] = -100

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert "Dataset contains non-positive prices." in errors


# Verify rejection of negative trading volume
def test_negative_volume(sample_data, validation_config):

    df = sample_data.copy()

    df.loc[10, "volume"] = -1000

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert "Dataset contains negative volume." in errors


# Verify rejection of inconsistent OHLC prices
def test_invalid_ohlc(sample_data, validation_config):

    df = sample_data.copy()

    df.loc[10, "high"] = df.loc[10, "low"] - 1

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert (
        "Dataset contains inconsistent OHLC prices."
        in errors
    )


# Verify rejection of unexpected ETF tickers
def test_unexpected_ticker(
    sample_data,
    validation_config,
):

    df = sample_data.copy()

    df.loc[10, "ticker"] = "SPY"

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert any(
        "unexpected ticker" in error
        for error in errors
    )


# Verify that multiple validation errors are reported
def test_multiple_errors(sample_data, validation_config):

    df = sample_data.copy()

    df.loc[10, "volume"] = -100
    df.loc[20, "close"] = np.nan
    df.loc[30, "ticker"] = "SPY"

    errors = validate_data(
        df,
        validation_config,
        "BBUS",
    )

    assert len(errors) >= 3
