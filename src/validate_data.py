
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_params():
    with open(ROOT / "params.yaml", "r") as file:
        return yaml.safe_load(file)


def validate_data(df, config, expected_ticker):

    errors = []

    required_columns = config["required_columns"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        errors.append(
            f"Missing required columns: {missing_columns}"
        )

        return errors

    if df.empty:
        errors.append("Dataset is empty.")
        return errors

    if len(df) < config["min_observations"]:
        errors.append(
            f"Insufficient observations: {len(df)}"
        )

    if df[required_columns].isna().any().any():
        errors.append("Dataset contains missing values.")

    dates = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    if dates.isna().any():
        errors.append("Dataset contains invalid dates.")

    if dates.duplicated().any():
        errors.append("Dataset contains duplicate dates.")

    if not dates.is_monotonic_increasing:
        errors.append("Dates are not chronologically sorted.")

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    invalid_types = [
        column for column in numeric_columns
        if not pd.api.types.is_numeric_dtype(df[column])
        or pd.api.types.is_bool_dtype(df[column])
        or pd.api.types.is_complex_dtype(df[column])
    ]

    if invalid_types:
        errors.append(
            f"Invalid numerical data types: {invalid_types}"
        )

    else:

        numeric_values = df[numeric_columns].to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        if np.isinf(numeric_values).any():
            errors.append(
                "Dataset contains infinite values."
            )

        price_columns = [
            "open",
            "high",
            "low",
            "close",
        ]

        if (df[price_columns] <= 0).any().any():
            errors.append(
                "Dataset contains non-positive prices."
            )

        if (df["volume"] < 0).any():
            errors.append(
                "Dataset contains negative volume."
            )

        invalid_ohlc = (
            (df["high"] < df["low"])
            | (df["high"] < df["open"])
            | (df["high"] < df["close"])
            | (df["low"] > df["open"])
            | (df["low"] > df["close"])
        )

        if invalid_ohlc.any():
            errors.append(
                "Dataset contains inconsistent OHLC prices."
            )

    if not df["ticker"].eq(expected_ticker).fillna(False).all():
        errors.append(
            f"Dataset contains an unexpected ticker. "
            f"Expected: {expected_ticker}"
        )

    return errors


def main():

    params = load_params()

    paths = params["paths"]
    config = params["data_validation"]
    expected_ticker = params["data"]["ticker"]

    df = pd.read_parquet(
        ROOT / paths["raw_data"]
    )

    errors = validate_data(
        df,
        config,
        expected_ticker,
    )

    report = {
        "status": "failed" if errors else "passed",
        "ticker": expected_ticker,
        "observations": len(df),
        "number_of_errors": len(errors),
        "errors": errors,
    }

    output_path = ROOT / paths["validation_report"]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(output_path, "w") as file:
        json.dump(report, file, indent=4)

    print(json.dumps(report, indent=4))

    if errors:
        raise ValueError(
            "Data validation failed. "
            "See the validation report for details."
        )

    logger.info("Data validation passed successfully.")


if __name__ == "__main__":
    main()
