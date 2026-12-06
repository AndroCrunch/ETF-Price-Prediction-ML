
import logging
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def load_params():
    with open(ROOT / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def create_features(df, config):
    df = df.sort_values("date").reset_index(drop=True).copy()

    # Historical returns
    for window in config["return_windows"]:
        df[f"ret_{window}"] = df["close"].pct_change(window)

    # Rolling volatility
    daily_returns = df["close"].pct_change()

    for window in config["volatility_windows"]:
        df[f"vol_{window}"] = (
            daily_returns.rolling(window).std()
        )

    # Price relative to moving average
    for window in config["sma_windows"]:
        sma = df["close"].rolling(window).mean()

        df[f"sma_ratio_{window}"] = (
            df["close"] / sma - 1
        )

    # Future return: training target only
    horizon = config["forecast_horizon"]

    df["target"] = (
        df["close"].shift(-horizon) / df["close"] - 1
    )

    return df


def main():
    params = load_params()

    input_path = ROOT / params["paths"]["raw_data"]
    output_path = ROOT / params["paths"]["processed_data"]

    logger.info("Loading raw dataset")

    df = pd.read_parquet(input_path)

    logger.info("Raw dataset shape: %s", df.shape)

    df = create_features(df, params["features"])

    # Remove rows without sufficient historical features.
    # Preserve the final row for future inference.
    feature_columns = [
        column for column in df.columns
        if column.startswith(("ret_", "vol_", "sma_ratio_"))
    ]

    df = df.dropna(subset=feature_columns)
    df = df.reset_index(drop=True)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(output_path, index=False)

    logger.info("Processed dataset shape: %s", df.shape)
    logger.info("Dataset saved to %s", output_path)

    print(df.tail())
    print("\nFeatures:", feature_columns)


if __name__ == "__main__":
    main()
