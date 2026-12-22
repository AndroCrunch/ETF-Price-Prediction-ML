# ETF Price Prediction with Machine Learning

An end-to-end machine learning project for forecasting the next-day
return of the **BBUS ETF** using historical market data. The project is
structured as a reproducible ML pipeline, with data validation, feature
engineering, time-aware model development, hyperparameter optimization,
experiment tracking, model evaluation, and inference.

The goal is to demonstrate how an ML workflow can be organized and
reproduced beyond a standalone model-training script.

## Project overview

The pipeline uses historical daily ETF data and an XGBoost regression
model to estimate the next trading day's return.

The target is defined as:

\[ `\text{target}`{=tex}\_t =
`\frac{\text{close}_{t+1}}{\text{close}_t}`{=tex} - 1 \]

The current configuration in `params.yaml` uses:

-   **Ticker:** BBUS
-   **Data period:** 1 year
-   **Frequency:** Daily
-   **Forecast horizon:** 1 trading observation ahead
-   **Model:** XGBoost Regressor
-   **Hyperparameter optimization:** Optuna
-   **Experiment tracking:** MLflow
-   **Pipeline orchestration and reproducibility:** DVC

All main settings, paths, and pipeline parameters are centralized in
`params.yaml`.

## Pipeline

DVC defines the workflow in `dvc.yaml`. Each stage declares its
dependencies, parameters, and outputs, allowing DVC to determine which
stages need to be rerun when inputs or configuration change.

``` mermaid
flowchart TD
    A[Historical ETF data] --> B[Data validation]
    B --> C[Feature engineering]
    C --> D[Chronological train / test / inference split]
    D --> E[Hyperparameter optimization]
    E --> F[Model training and time-series cross-validation]
    F --> G[Model evaluation]
    D --> H[Inference data]
    F --> H
    H --> I[Predictions]
    E -.-> J[MLflow tracking]
    F -.-> J
```

### 1. Data acquisition and validation

Historical market data is obtained using `yfinance` and stored in
Parquet format. Before feature engineering, the validation stage checks
the dataset for:

-   Required columns and a minimum number of observations
-   Missing values and invalid dates
-   Duplicate or incorrectly ordered dates
-   Invalid numerical values, non-positive prices, and negative volume
-   Inconsistent OHLC values
-   Unexpected ticker symbols

The validation result is written to `reports/data_validation.json`. The
pipeline stops if validation fails.

### 2. Feature engineering

The transformation stage creates features from historical closing
prices:

  -----------------------------------------------------------------------
  Feature                             Description
  ----------------------------------- -----------------------------------
  `ret_1`, `ret_5`, `ret_10`          Historical percentage returns over
                                      different windows

  `vol_5`, `vol_20`                   Rolling standard deviation of daily
                                      returns

  `sma_ratio_5`, `sma_ratio_20`       Current close relative to its
                                      rolling moving average
  -----------------------------------------------------------------------

The target is the forward return over the configured forecast horizon.
Rows without sufficient historical feature data are removed, while the
latest observation is retained for inference.

### 3. Time-aware data splitting

The dataset is split chronologically into training, test, and inference
datasets. The configured test size is 20%, with a one-observation gap.

Time-series cross-validation is used instead of random shuffling. This
preserves temporal order and helps prevent information from future
observations leaking into model development.

### 4. Hyperparameter optimization

Optuna searches for suitable XGBoost hyperparameters using a
Tree-structured Parzen Estimator (TPE) sampler.

The current configuration runs 30 trials and minimizes mean absolute
error (MAE) across time-series validation folds. The best parameters and
tuning metrics are saved under `reports/`.

### 5. Model training and experiment tracking

The training stage uses the best parameters selected during
optimization. It evaluates the model using time-series cross-validation
and then fits the final model on the latest configured training window.

MLflow records:

-   Hyperparameters and training configuration
-   Cross-validation metrics for individual folds and in aggregate
-   Training metadata and run identifiers
-   Model artifacts, input examples, and model signatures

The model is logged to MLflow and registered under the configured model
name. A local Joblib artifact is also saved for subsequent pipeline
stages.

### 6. Evaluation and inference

The evaluation stage assesses predictions on the held-out test dataset.
Reported metrics include:

-   **MAE:** Mean absolute error
-   **RMSE:** Root mean squared error
-   **Directional accuracy:** Share of predictions that correctly
    identify the direction of the return

The training workflow also compares performance with a zero-return
baseline.

The inference stage loads the saved model and generates predictions for
the latest prepared observation. Test predictions and inference
predictions are stored separately in Parquet format.

## Repository structure

``` text
ETF-Price-Prediction-ML/
│
├── data/
│   ├── raw/                 # Historical source data
│   └── processed/           # Features and dataset splits
│
├── models/                  # Saved model artifacts
├── predictions/             # Test and inference predictions
├── reports/                 # Validation, tuning, and evaluation metrics
│
├── src/
│   ├── validate_data.py     # Raw data quality checks
│   ├── transform_data.py    # Feature engineering
│   ├── split_data.py        # Chronological dataset splitting
│   ├── tune.py              # Optuna hyperparameter optimization
│   ├── train.py             # Model training and MLflow logging
│   ├── evaluate.py          # Held-out test evaluation
│   └── predict.py           # Inference
│
├── tests/                   # Automated tests
├── params.yaml              # Centralized configuration
├── dvc.yaml                 # Pipeline stage definitions
├── dvc.lock                 # Recorded pipeline dependencies and outputs
├── requirements.txt         # Python dependencies
└── .gitignore
```

## Tech stack

  Tool                   Purpose
  ---------------------- -----------------------------------------------------
  Python                 Pipeline implementation
  pandas and NumPy       Data manipulation
  yfinance               Historical market data retrieval
  Parquet / PyArrow      Efficient dataset storage
  scikit-learn           Time-series cross-validation and evaluation metrics
  XGBoost                Regression model
  Optuna                 Hyperparameter optimization
  MLflow                 Experiment tracking and model registry
  DVC                    Pipeline orchestration and data/model versioning
  Google Cloud Storage   Remote storage support for DVC
  pytest                 Automated testing
  Ruff                   Code quality and linting

## Getting started

### Prerequisites

-   Python 3.10 or later
-   Git
-   DVC
-   Access to the configured DVC remote, if using remote data or
    artifacts
-   An MLflow tracking server for experiment tracking

### 1. Clone the repository

``` bash
git clone https://github.com/AndroCrunch/ETF-Price-Prediction-ML.git
cd ETF-Price-Prediction-ML
```

### 2. Create and activate a virtual environment

``` bash
python -m venv .venv
```

Windows:

``` powershell
.venv\Scripts\activate
```

macOS / Linux:

``` bash
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Configure DVC

Initialize DVC if it has not already been initialized in your local
checkout:

``` bash
dvc init
```

If the project uses a configured remote, pull the tracked data and
artifacts:

``` bash
dvc pull
```

For a Google Cloud Storage remote, make sure your Google Cloud
credentials and access permissions are configured before pulling.

### 5. Configure MLflow

The default tracking URI in `params.yaml` is:

``` yaml
mlflow:
  tracking_uri: http://127.0.0.1:5000
```

Start an MLflow tracking server in a separate terminal if one is not
already running and accessible at that address:

``` bash
mlflow server --host 127.0.0.1 --port 5000
```

The tracking URI can be changed in `params.yaml` to point to another
MLflow server.

### 6. Run the pipeline

``` bash
dvc repro
```

DVC executes the stages in dependency order and reuses cached results
when their dependencies and parameters have not changed.

To inspect the pipeline:

``` bash
dvc dag
```

To compare tracked metrics:

``` bash
dvc metrics show
```

### 7. View experiments

Open the MLflow tracking UI at:

``` text
http://127.0.0.1:5000
```

The configured experiment is `BBUS-Return-Prediction`.

## Configuration

The main project settings are maintained in `params.yaml`. This
includes:

-   Data ticker, period, and sampling interval
-   Feature windows and forecast horizon
-   Dataset split and time-series cross-validation settings
-   XGBoost training configuration
-   Optuna search space and number of trials
-   MLflow tracking URI, experiment, and registered model name
-   Input and output paths

This makes it possible to adjust the experiment without changing the
pipeline implementation.

## Outputs

Depending on the stages executed, the pipeline generates:

  ----------------------------------------------------------------------------
  Output                                   Description
  ---------------------------------------- -----------------------------------
  `data/raw/bbus.parquet`                  Historical source data

  `data/processed/features.parquet`        Engineered features and target

  `data/processed/train.parquet`           Training dataset

  `data/processed/test.parquet`            Held-out test dataset

  `data/processed/inference.parquet`       Latest data prepared for inference

  `models/xgboost.joblib`                  Serialized model artifact and
                                           metadata

  `predictions/test_predictions.parquet`   Predictions on the test dataset

  `predictions/predictions.parquet`        Inference predictions

  `reports/data_validation.json`           Data validation results

  `reports/best_params.json`               Best Optuna hyperparameters

  `reports/tuning_metrics.json`            Hyperparameter tuning results

  `reports/cv_metrics.json`                Cross-validation metrics

  `reports/test_metrics.json`              Held-out test metrics
  ----------------------------------------------------------------------------

## Important note

This repository is an experimental machine learning project for
exploring financial time-series forecasting and reproducible ML
workflows. It is not a financial product or investment recommendation.
Model predictions are uncertain, and historical market data does not
guarantee future performance.

## Future improvements

Potential next steps include:

-   Extending the pipeline to support multiple ETFs and configurable
    forecast horizons
-   Adding more robust market and macroeconomic features
-   Comparing XGBoost against statistical and other machine learning
    baselines
-   Adding automated pipeline execution and monitoring
-   Introducing model performance and data drift monitoring
-   Integrating automated tests and pipeline checks into CI/CD

------------------------------------------------------------------------

**Author:** [AndroCrunch](https://github.com/AndroCrunch)
