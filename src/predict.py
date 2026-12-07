
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_params():
    with open(ROOT / "params.yaml", "r") as file:
        return yaml.safe_load(file)


# Separate prediction logic from file handling
def generate_predictions(df, model_bundle):

    model = model_bundle["model"]
    features = model_bundle["features"]

    if df.empty:
        raise ValueError("Inference dataset is empty.")

    # Validate that all required model features exist
    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    df = df.sort_values("date").reset_index(drop=True)

    X = df[features]

    if X.isna().any().any():
        raise ValueError("Inference features contain missing values.")

    # Reject infinite input values
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Inference features contain infinite values.")

    predicted_returns = model.predict(X)

    # Validate model output before calculating prices
    if not np.isfinite(predicted_returns).all():
        raise ValueError("Model produced invalid predictions.")

    predictions = pd.DataFrame({
        "observation_date": df["date"],
        "ticker": df["ticker"],
        "current_close": df["close"],
        "predicted_return": predicted_returns,
        "predicted_next_close": (
            df["close"] * (1 + predicted_returns)
        ),
        "model_training_end": model_bundle["training_end"],
    })

    return predictions


def main():

    params = load_params()
    paths = params["paths"]

    model_bundle = joblib.load(
        ROOT / paths["model"]
    )

    df = pd.read_parquet(
        ROOT / paths["inference_data"]
    )

    # Generate predictions using the independently testable function
    predictions = generate_predictions(
        df,
        model_bundle,
    )

    output_path = ROOT / paths["predictions"]
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_parquet(
        output_path,
        index=False,
    )

    logger.info(
        "Predictions saved to %s",
        output_path,
    )

    print(predictions.to_string(index=False))


if __name__ == "__main__":
    main()
