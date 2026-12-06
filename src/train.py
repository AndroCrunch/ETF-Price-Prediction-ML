
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def load_params():
    with open(ROOT / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_feature_columns(config):
    return (
        [f"ret_{w}" for w in config["return_windows"]]
        + [f"vol_{w}" for w in config["volatility_windows"]]
        + [f"sma_ratio_{w}" for w in config["sma_windows"]]
    )


def create_model(config):
    return XGBRegressor(
        objective="reg:squarederror",
        **config,
    )


def calculate_metrics(y_true, y_pred):
    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "directional_accuracy": float(
            np.mean(np.sign(y_true) == np.sign(y_pred))
        ),
    }


def cross_validate(X, y, dates, params):
    splitter = TimeSeriesSplit(
        **params["validation"]
    )

    results = []

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(X), start=1
    ):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        model = create_model(params["train"])

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)
        baseline = np.zeros(len(y_val))

        metrics = calculate_metrics(
            y_val.to_numpy(),
            predictions,
        )

        baseline_metrics = calculate_metrics(
            y_val.to_numpy(),
            baseline,
        )

        results.append({
            "fold": fold,
            "train_size": len(train_idx),
            "validation_size": len(val_idx),
            "train_start": str(dates.iloc[train_idx[0]]),
            "train_end": str(dates.iloc[train_idx[-1]]),
            "validation_start": str(dates.iloc[val_idx[0]]),
            "validation_end": str(dates.iloc[val_idx[-1]]),
            **metrics,
            "baseline_mae": baseline_metrics["mae"],
            "baseline_rmse": baseline_metrics["rmse"],
        })

        logger.info(
            "Fold %d | MAE: %.6f | RMSE: %.6f",
            fold,
            metrics["mae"],
            metrics["rmse"],
        )

    summary = {
        "cv_mae": float(
            np.mean([r["mae"] for r in results])
        ),
        "cv_rmse": float(
            np.mean([r["rmse"] for r in results])
        ),
        "cv_directional_accuracy": float(
            np.mean([
                r["directional_accuracy"]
                for r in results
            ])
        ),
        "baseline_mae": float(
            np.mean([r["baseline_mae"] for r in results])
        ),
        "baseline_rmse": float(
            np.mean([r["baseline_rmse"] for r in results])
        ),
        "folds": results,
    }

    return summary


def main():
    params = load_params()

    df = pd.read_parquet(
        ROOT / params["paths"]["train_data"]
    )

    df = df.sort_values("date").reset_index(drop=True)

    features = get_feature_columns(params["features"])

    X = df[features]
    y = df["target"]

    logger.info("Training dataset shape: %s", X.shape)
    logger.info("Features: %s", features)

    # Rolling-window cross-validation
    metrics = cross_validate(
        X,
        y,
        df["date"],
        params,
    )

    # Final model: use the same rolling-window size
    # as during cross-validation.
    window = params["validation"]["max_train_size"]

    X_final = X.tail(window)
    y_final = y.tail(window)

    model = create_model(params["train"])

    model.fit(X_final, y_final)

    model_path = ROOT / params["paths"]["model"]
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "features": features,
            "training_end": str(df["date"].iloc[-1]),
        },
        model_path,
    )

    metrics_path = ROOT / params["paths"]["cv_metrics"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    logger.info("Model saved to %s", model_path)
    logger.info("Metrics saved to %s", metrics_path)

    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    main()
