"""Train and register a PyTorch credit-default classifier from Delta Lake gold features."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch
from deltalake import DeltaTable
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from apps.modeling.torch_model import TorchCreditRiskModel, dense_float32, raw_feature_name
from apps.monitoring.metrics import JobMetrics


MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////shared/mlflow/mlflow.db")
MLFLOW_ARTIFACT_ROOT = os.environ.get("MLFLOW_ARTIFACT_ROOT", "file:///shared/mlartifacts")
MODEL_NAME = "mlops-production-model"
GOLD_PATH = Path(os.environ.get("GOLD_FEATURES_PATH", "/shared/lake/gold/credit_risk_features"))
REPORT_ROOT = Path(os.environ.get("MODEL_REPORT_ROOT", "/shared/model_reports"))
REFERENCE_FEATURES_PATH = REPORT_ROOT / "reference_features.parquet"
ATTRIBUTION_SUMMARY_PATH = REPORT_ROOT / "feature_attributions.csv"
TARGET_COLUMN = "defaulted"
SENSITIVE_COLUMNS = ["gender", "age_group"]
NUMERIC_FEATURES = [
    "bureau_score", "open_accounts", "delinquencies_2y", "inquiries_6m",
    "revolving_utilization", "debt_to_income", "annual_income", "years_employed",
    "loan_amount", "loan_term_months", "interest_rate", "requested_payment",
    "loan_to_income", "installment_to_income", "payments_late_12m",
    "late_payment_rate_12m", "months_since_last_late", "previous_defaults",
    "credit_history_risk_score",
]
CATEGORICAL_FEATURES = ["employment_status", "housing_status", "purpose"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_training_data(path: Path = GOLD_PATH) -> tuple[pd.DataFrame, int]:
    if not path.exists():
        raise FileNotFoundError("No credit-risk gold Delta table found; run feature engineering first.")
    table = DeltaTable(str(path))
    dataset = table.to_pandas()
    required = set(FEATURE_COLUMNS + SENSITIVE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required.difference(dataset.columns))
    if missing:
        raise ValueError(f"Gold table is missing required columns: {missing}")
    dataset = dataset.dropna(subset=FEATURE_COLUMNS + SENSITIVE_COLUMNS + [TARGET_COLUMN]).copy()
    if dataset[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Training target must contain both classes.")
    return dataset, table.version()


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def train_network(
    matrix: np.ndarray,
    labels: np.ndarray,
    epochs: int = 160,
    learning_rate: float = 0.03,
    weight_decay: float = 0.001,
) -> nn.Linear:
    torch.manual_seed(42)
    torch.set_num_threads(1)
    network = nn.Linear(matrix.shape[1], 1)
    features = torch.from_numpy(matrix)
    targets = torch.from_numpy(labels.astype(np.float32)).reshape(-1, 1)
    positives = float(targets.sum().item())
    negatives = float(len(labels) - positives)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives]))
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
    network.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(network(features), targets)
        loss.backward()
        optimizer.step()
    network.eval()
    return network


def probabilities(network: nn.Linear, matrix: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        return torch.sigmoid(network(torch.from_numpy(matrix))).numpy().reshape(-1)


def score_model(y_test: pd.Series, scores: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    predictions = (scores >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(average_precision_score(y_test, scores)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
    }
    return metrics, predictions


def group_rates(frame: pd.DataFrame, group_column: str, predictions: np.ndarray) -> dict[str, dict[str, float]]:
    scored = frame[[group_column, TARGET_COLUMN]].copy()
    scored["prediction"] = predictions
    rates = {}
    for group, group_frame in scored.groupby(group_column):
        positives = group_frame[group_frame[TARGET_COLUMN] == 1]
        negatives = group_frame[group_frame[TARGET_COLUMN] == 0]
        rates[str(group)] = {
            "rows": float(len(group_frame)),
            "predicted_default_rate": float(group_frame["prediction"].mean()),
            "true_default_rate": float(group_frame[TARGET_COLUMN].mean()),
            "true_positive_rate": float(positives["prediction"].mean()) if len(positives) else 0.0,
            "false_positive_rate": float(negatives["prediction"].mean()) if len(negatives) else 0.0,
        }
    return rates


def build_fairness_report(frame: pd.DataFrame, predictions: np.ndarray) -> tuple[dict[str, object], dict[str, float]]:
    report: dict[str, object] = {}
    metrics: dict[str, float] = {}
    for column in SENSITIVE_COLUMNS:
        rates = group_rates(frame, column, predictions)
        report[column] = rates
        for metric_name, metric_key in [
            ("demographic_parity", "predicted_default_rate"),
            ("equal_opportunity", "true_positive_rate"),
        ]:
            values = [group[metric_key] for group in rates.values()]
            metrics[f"{metric_name}_{column}_diff"] = float(max(values) - min(values)) if values else 0.0
    return report, metrics


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def feature_defaults(dataset: pd.DataFrame) -> dict[str, object]:
    defaults: dict[str, object] = {}
    for column in NUMERIC_FEATURES:
        defaults[column] = float(dataset[column].median())
    for column in CATEGORICAL_FEATURES:
        defaults[column] = str(dataset[column].mode(dropna=True).iloc[0])
    return defaults


def write_attributions(
    network: nn.Linear,
    preprocessor: ColumnTransformer,
    train_matrix: np.ndarray,
    test_matrix: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    baseline = train_matrix.mean(axis=0)
    weights = network.weight.detach().numpy().reshape(-1)
    contributions = (test_matrix - baseline) * weights
    names = list(preprocessor.get_feature_names_out())
    summary = pd.DataFrame({
        "feature_name": names,
        "raw_feature": [raw_feature_name(name, CATEGORICAL_FEATURES) for name in names],
        "mean_abs_logit_contribution": np.abs(contributions).mean(axis=0),
        "mean_logit_contribution": contributions.mean(axis=0),
    }).sort_values("mean_abs_logit_contribution", ascending=False)
    summary.to_csv(ATTRIBUTION_SUMMARY_PATH, index=False)
    return summary, baseline


def ensure_experiment(client: mlflow.tracking.MlflowClient) -> None:
    if client.get_experiment_by_name("credit-risk") is None:
        client.create_experiment("credit-risk", artifact_location=MLFLOW_ARTIFACT_ROOT)


def ensure_registered_model(client: mlflow.tracking.MlflowClient) -> None:
    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException:
        client.create_registered_model(MODEL_NAME)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    job_metrics = JobMetrics("training")
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    if MLFLOW_URI.startswith("sqlite:"):
        Path("/shared/mlflow").mkdir(parents=True, exist_ok=True)
    if MLFLOW_ARTIFACT_ROOT.startswith("file://"):
        Path(MLFLOW_ARTIFACT_ROOT.removeprefix("file://")).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    try:
        dataset, gold_version = load_training_data()
        x_train, x_test, y_train, y_test = train_test_split(
            dataset[FEATURE_COLUMNS + SENSITIVE_COLUMNS],
            dataset[TARGET_COLUMN].astype(int),
            test_size=0.30,
            random_state=42,
            stratify=dataset[TARGET_COLUMN],
        )
        preprocessor = build_preprocessor()
        train_matrix = dense_float32(preprocessor.fit_transform(x_train[FEATURE_COLUMNS]))
        test_matrix = dense_float32(preprocessor.transform(x_test[FEATURE_COLUMNS]))
        network = train_network(train_matrix, y_train.to_numpy())
        scores = probabilities(network, test_matrix)
        model_metrics, predictions = score_model(y_test, scores)
        test_frame = x_test.copy()
        test_frame[TARGET_COLUMN] = y_test.to_numpy()
        fairness_report, fairness_metrics = build_fairness_report(test_frame, predictions)
        dataset[FEATURE_COLUMNS].to_parquet(REFERENCE_FEATURES_PATH, index=False)
        summary, baseline = write_attributions(network, preprocessor, train_matrix, test_matrix)

        bundle = REPORT_ROOT / "model_bundle"
        bundle.mkdir(parents=True, exist_ok=True)
        weights_path = bundle / "weights.pt"
        preprocessor_path = bundle / "preprocessor.joblib"
        metadata_path = bundle / "metadata.json"
        torch.save(network.state_dict(), weights_path)
        joblib.dump(preprocessor, preprocessor_path)
        write_json(metadata_path, {
            "feature_columns": FEATURE_COLUMNS,
            "categorical_features": CATEGORICAL_FEATURES,
            "transformed_features": list(preprocessor.get_feature_names_out()),
            "background_mean": baseline.tolist(),
        })
        write_json(REPORT_ROOT / "fairness_report.json", fairness_report)
        write_json(REPORT_ROOT / "feature_defaults.json", feature_defaults(dataset))
        write_json(REPORT_ROOT / "model_card.json", {
            "use_case": "credit_default_risk",
            "framework": "PyTorch",
            "model_type": "torch.nn.Linear",
            "target": TARGET_COLUMN,
            "sensitive_attributes": SENSITIVE_COLUMNS,
            "model_features": FEATURE_COLUMNS,
            "metrics": model_metrics,
            "fairness": fairness_report,
            "top_feature": str(summary.iloc[0]["raw_feature"]),
            "delta_gold_version": gold_version,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
        })

        client = mlflow.tracking.MlflowClient()
        ensure_experiment(client)
        ensure_registered_model(client)
        mlflow.set_experiment("credit-risk")
        example = x_train[FEATURE_COLUMNS].head(3).copy()
        example[NUMERIC_FEATURES] = example[NUMERIC_FEATURES].astype(float)
        example_scores = probabilities(network, dense_float32(preprocessor.transform(example)))
        with mlflow.start_run(run_name="credit-default-pytorch-linear"):
            mlflow.log_params({
                "model_type": "torch.nn.Linear",
                "framework": "PyTorch",
                "epochs": 160,
                "learning_rate": 0.03,
                "features": ",".join(FEATURE_COLUMNS),
                "delta_table_version": gold_version,
            })
            mlflow.log_metrics(model_metrics | fairness_metrics)
            mlflow.log_metric("training_rows", len(x_train))
            mlflow.log_metric("test_rows", len(x_test))
            for filename in ["fairness_report.json", "model_card.json", "feature_defaults.json"]:
                mlflow.log_artifact(str(REPORT_ROOT / filename), artifact_path="governance")
            mlflow.log_artifact(str(REFERENCE_FEATURES_PATH), artifact_path="monitoring")
            mlflow.log_artifact(str(ATTRIBUTION_SUMMARY_PATH), artifact_path="explainability")
            mlflow.pyfunc.log_model(
                name="model",
                python_model=TorchCreditRiskModel(),
                signature=infer_signature(example, example_scores),
                input_example=example,
                artifacts={
                    "weights": str(weights_path),
                    "preprocessor": str(preprocessor_path),
                    "metadata": str(metadata_path),
                },
                code_paths=[str(Path(__file__).resolve().parents[1])],
                registered_model_name=MODEL_NAME,
                pip_requirements=[
                    "mlflow==3.15.1", "torch==2.14.1", "scikit-learn==1.7.2",
                    "pandas==2.3.3", "numpy==2.2.6", "joblib==1.5.3",
                ],
            )

        versions = list(client.search_model_versions(f"name='{MODEL_NAME}'"))
        latest = max(versions, key=lambda version: int(version.version))
        client.set_registered_model_alias(MODEL_NAME, "production", latest.version)
        logging.info("Registered PyTorch model version %s, ROC AUC %.4f", latest.version, model_metrics["roc_auc"])
        job_metrics.publish(success=True, rows=len(dataset), custom_metrics=model_metrics | fairness_metrics)
    except Exception:
        job_metrics.publish(success=False)
        raise


if __name__ == "__main__":
    main()
