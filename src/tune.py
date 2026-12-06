
import json
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
import yaml

from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]


def load_params():
    with open(ROOT / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_feature_columns(config):
    return (
        [f"ret_{w}" for w in config["return_windows"]]
        + [f"vol_{w}" for w in config["volatility_windows"]]
        + [f"sma_ratio_{w}" for w in config["sma_windows"]]
    )


def main():
    params = load_params()

    paths = params["paths"]
    optimization = params["optimization"]
    search = optimization["search_space"]
    mlflow_config = params["mlflow"]

    # Load development data only.
    df = pd.read_parquet(ROOT / paths["train_data"])
    df = df.sort_values("date").reset_index(drop=True)

    features = get_feature_columns(params["features"])

    X = df[features]
    y = df["target"]

    cv = TimeSeriesSplit(**params["validation"])

    mlflow.set_tracking_uri(
        mlflow_config["tracking_uri"]
    )

    mlflow.set_experiment(
        mlflow_config["experiment_name"]
    )

    def objective(trial):

        trial_params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", *search["n_estimators"]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", *search["max_depth"]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                *search["learning_rate"],
                log=True,
            ),
            "subsample": trial.suggest_float(
                "subsample", *search["subsample"]
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                *search["colsample_bytree"],
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha",
                *search["reg_alpha"],
                log=True,
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda",
                *search["reg_lambda"],
                log=True,
            ),
        }

        model_params = {
            **params["train"],
            **trial_params,
        }

        fold_scores = []

        with mlflow.start_run(
            run_name=f"trial-{trial.number}",
            nested=True,
        ):

            mlflow.log_params(model_params)
            mlflow.log_param("trial_number", trial.number)

            for fold, (train_idx, val_idx) in enumerate(
                cv.split(X)
            ):

                X_train = X.iloc[train_idx]
                y_train = y.iloc[train_idx]

                X_val = X.iloc[val_idx]
                y_val = y.iloc[val_idx]

                model = XGBRegressor(
                    objective="reg:squarederror",
                    **model_params,
                )

                model.fit(X_train, y_train)

                predictions = model.predict(X_val)

                mae = mean_absolute_error(
                    y_val, predictions
                )

                fold_scores.append(mae)

                mlflow.log_metric(
                    "fold_mae",
                    float(mae),
                    step=fold,
                )

            mean_mae = float(np.mean(fold_scores))

            mlflow.log_metric("cv_mae", mean_mae)

            mlflow.log_metric(
                "cv_mae_std",
                float(np.std(fold_scores)),
            )

        return mean_mae

    sampler = optuna.samplers.TPESampler(
        seed=optimization["random_state"]
    )

    study = optuna.create_study(
        direction=optimization["direction"],
        sampler=sampler,
    )

    with mlflow.start_run(
        run_name="xgboost-hyperparameter-tuning"
    ):

        mlflow.log_param(
            "n_trials", optimization["n_trials"]
        )

        mlflow.log_param(
            "n_splits", params["validation"]["n_splits"]
        )

        mlflow.log_param(
            "optimization_metric", "mae"
        )

        mlflow.log_param(
            "training_observations", len(df)
        )

        study.optimize(
            objective,
            n_trials=optimization["n_trials"],
        )

        best_params = {
            **params["train"],
            **study.best_params,
        }

        tuning_metrics = {
            "best_cv_mae": float(study.best_value),
            "best_trial": study.best_trial.number,
            "n_trials": len(study.trials),
        }

        best_params_path = ROOT / paths["best_params"]
        metrics_path = ROOT / paths["tuning_metrics"]

        best_params_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        metrics_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        with open(
            best_params_path, "w", encoding="utf-8"
        ) as file:
            json.dump(best_params, file, indent=4)

        with open(
            metrics_path, "w", encoding="utf-8"
        ) as file:
            json.dump(tuning_metrics, file, indent=4)

        mlflow.log_params(best_params)
        mlflow.log_metrics(tuning_metrics)

        mlflow.log_artifact(str(best_params_path))
        mlflow.log_artifact(str(metrics_path))

    print("\nBest hyperparameters:")
    print(json.dumps(best_params, indent=4))

    print("\nTuning results:")
    print(json.dumps(tuning_metrics, indent=4))


if __name__ == "__main__":
    main()
