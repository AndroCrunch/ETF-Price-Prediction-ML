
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


def split_data(df, config):
    df = df.sort_values("date").reset_index(drop=True)

    # Rows without known targets are reserved for inference.
    inference = df[df["target"].isna()].copy()

    # Only labelled observations can be used for training/testing.
    labelled = df.dropna(subset=["target"]).reset_index(drop=True)

    test_size = config["test_size"]
    gap = config["gap"]

    split_index = int(len(labelled) * (1 - test_size))

    if split_index <= gap or split_index >= len(labelled):
        raise ValueError("Insufficient data for chronological split")

    train = labelled.iloc[:split_index - gap].copy()
    test = labelled.iloc[split_index:].copy()

    if train["date"].max() >= test["date"].min():
        raise ValueError("Invalid chronological split")

    return train, test, inference


def save_dataset(df, path):
    output_path = ROOT / path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(output_path, index=False)

    logger.info(
        "Saved %d observations to %s",
        len(df),
        output_path,
    )


def main():
    params = load_params()

    df = pd.read_parquet(
        ROOT / params["paths"]["processed_data"]
    )

    train, test, inference = split_data(
        df,
        params["split"],
    )

    save_dataset(train, params["paths"]["train_data"])
    save_dataset(test, params["paths"]["test_data"])
    save_dataset(inference, params["paths"]["inference_data"])

    logger.info("Training observations: %d", len(train))
    logger.info("Testing observations: %d", len(test))
    logger.info("Inference observations: %d", len(inference))

    logger.info(
        "Training period: %s to %s",
        train["date"].min(),
        train["date"].max(),
    )

    logger.info(
        "Testing period: %s to %s",
        test["date"].min(),
        test["date"].max(),
    )


if __name__ == "__main__":
    main()
