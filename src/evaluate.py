
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def load_params():
    with open(ROOT / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def calculate_metrics(y_true, y_pred):
    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "r2": float(
            r2_score(y_true, y_pred)
        ),
        "directional_accuracy": float(
            np.mean(
                np.sign(y_true) == np.sign(y_pred)
            )
        ),
    }


def main():
    params = load_params()
    paths = params["paths"]

    # Load the existing trained model.
    artifact = joblib.load(ROOT / paths["model"])

    model = artifact["model"]
    features = artifact["features"]

    # Load the untouched test dataset.
    df = pd.read_parquet(ROOT / paths["test_data"])
    df = df.sort_values("date").reset_index(drop=True)

    X = df[features]
    y = df["target"].to_numpy()

    # Generate predictions without retraining.
    predictions = model.predict(X)

    # Baseline: tomorrow's return is zero.
    baseline = np.zeros(len(y))

    model_metrics = calculate_metrics(y, predictions)
    baseline_metrics = calculate_metrics(y, baseline)

    baseline_mae = baseline_metrics["mae"]

    improvement = (
        1 - model_metrics["mae"] / baseline_mae
        if baseline_mae > 0
        else None
    )

    metrics = {
        "test_observations": len(df),
        "test_start": str(df["date"].min()),
        "test_end": str(df["date"].max()),
        "model": model_metrics,
        "baseline": baseline_metrics,
        "mae_improvement": improvement,
    }

    # Save individual predictions.
    results = pd.DataFrame({
        "date": df["date"],
        "close": df["close"],
        "actual_return": y,
        "predicted_return": predictions,
        "baseline_return": baseline,
        "actual_next_close": df["close"] * (1 + y),
        "predicted_next_close": (
            df["close"] * (1 + predictions)
        ),
    })

    results["absolute_error"] = (
        results["actual_return"]
        - results["predicted_return"]
    ).abs()

    predictions_path = ROOT / paths["test_predictions"]
    predictions_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_parquet(
        predictions_path,
        index=False,
    )

    metrics_path = ROOT / paths["test_metrics"]
    metrics_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    logger.info("Evaluation completed")

    print(json.dumps(metrics, indent=4))
    print(results.head())


if __name__ == "__main__":
    main()
