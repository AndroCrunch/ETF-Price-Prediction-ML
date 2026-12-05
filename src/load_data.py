
import logging
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf


ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def load_params():
    with open(ROOT / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def download_data(config):
    logger.info("Downloading %s historical data", config["ticker"])

    df = yf.download(
        tickers=config["ticker"],
        period=config["period"],
        interval=config["interval"],
        auto_adjust=config["auto_adjust"],
        multi_level_index=False,
        progress=False,
    )

    if df.empty:
        raise ValueError("No historical data returned")

    df = df.reset_index()

    df.columns = [
        str(column).lower().replace(" ", "_")
        for column in df.columns
    ]

    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = config["ticker"]

    df = df.sort_values("date").reset_index(drop=True)

    required = [
        "date", "open", "high",
        "low", "close", "volume"
    ]

    if df[required].isna().any().any():
        raise ValueError("Missing values detected")

    if df["date"].duplicated().any():
        raise ValueError("Duplicate trading dates")

    logger.info("Downloaded %d observations", len(df))

    return df


def save_data(df, config):
    output_path = ROOT / config["output_path"]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(output_path, index=False)

    logger.info("Dataset saved to %s", output_path)


def main():
    params = load_params()
    config = params["data"]

    df = download_data(config)
    save_data(df, config)

    print("\nFirst five observations:")
    print(df.head())

    print("\nLast five observations:")
    print(df.tail())

    print("\nDataset shape:", df.shape)
    print("Start date:", df["date"].min())
    print("End date:", df["date"].max())


if __name__ == "__main__":
    main()
