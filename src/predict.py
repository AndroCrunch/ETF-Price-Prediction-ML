
import logging
from pathlib import Path

import joblib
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


def main():
    params = load_params()
    paths = params["paths"]

    # Load the saved model artifact.
    artifact = joblib.load(ROOT / paths["model"])

    model = artifact["model"]
    features = artifact["features"]

    # Load inference data.
    df = pd.read_parquet(
        ROOT / paths["inference_data"]
    )

    if df.empty:
        raise ValueError("Inference dataset is empty")

    df = df.sort_values("date").reset_index(drop=True)

    X = df[features]

    if X.isna().any().any():
        raise ValueError("Missing inference features")

    # Predict without retraining.
    predicted_returns = model.predict(X)

    results = pd.DataFrame({
        "observation_date": df["date"],
        "ticker": df["ticker"],
        "current_close": df["close"],
        "predicted_return": predicted_returns,
        "predicted_next_close": (
            df["close"] * (1 + predicted_returns)
        ),
        "model_training_end": artifact["training_end"],
    })

    output_path = ROOT / paths["predictions"]
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_parquet(
        output_path,
        index=False,
    )

    logger.info(
        "Generated %d predictions",
        len(results),
    )

    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
