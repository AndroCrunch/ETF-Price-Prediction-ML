
import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment("BBUS-Return-Prediction")

with mlflow.start_run(run_name="connection-test"):

    mlflow.log_param("model", "XGBoost")
    mlflow.log_param("ticker", "BBUS")

    mlflow.log_metric("test_metric", 0.123)

    mlflow.log_dict(
        {"status": "connection successful"},
        "connection_test.json",
    )

    print("Tracking URI:", mlflow.get_tracking_uri())
    print("Artifact URI:", mlflow.get_artifact_uri())

print("MLflow connection test completed.")
