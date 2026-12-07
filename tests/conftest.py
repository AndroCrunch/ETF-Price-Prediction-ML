
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_data():

    rng = np.random.default_rng(42)

    n_observations = 250

    dates = pd.bdate_range(
        start="2025-01-01",
        periods=n_observations,
    )

    daily_returns = rng.normal(
        loc=0.0005,
        scale=0.01,
        size=n_observations,
    )

    close = 100 * np.cumprod(1 + daily_returns)

    df = pd.DataFrame({
        "date": dates,
        "open": close * 0.999,
        "high": close * 1.005,
        "low": close * 0.995,
        "close": close,
        "volume": rng.integers(
            100000,
            1000000,
            size=n_observations,
        ),
        "ticker": "BBUS",
    })

    return df


@pytest.fixture
def feature_config():

    return {
        "return_windows": [1, 5, 10],
        "volatility_windows": [5, 20],
        "sma_windows": [5, 20],
        "forecast_horizon": 1,
    }


@pytest.fixture
def split_config():

    return {
        "test_size": 0.2,
        "gap": 1,
    }


# Provide reusable configuration for historical data validation
@pytest.fixture
def validation_config():

    return {
        "min_observations": 200,
        "required_columns": [
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "ticker",
        ],
    }
