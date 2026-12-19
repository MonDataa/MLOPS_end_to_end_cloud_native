"""MLflow pyfunc wrapper around the PyTorch credit-risk classifier."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch
from torch import nn


def dense_float32(matrix) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def raw_feature_name(transformed_name: str, categorical_features: list[str]) -> str:
    name = transformed_name.split("__", 1)[-1]
    for column in categorical_features:
        if name.startswith(f"{column}_"):
            return column
    return name


class TorchCreditRiskModel(mlflow.pyfunc.PythonModel):
    """Persist preprocessing, weights, and attribution baseline together."""

    def load_context(self, context) -> None:
        self.preprocessor = joblib.load(context.artifacts["preprocessor"])
        self.metadata = json.loads(Path(context.artifacts["metadata"]).read_text(encoding="utf-8"))
        input_dim = len(self.metadata["transformed_features"])
        self.network = nn.Linear(input_dim, 1)
        state = torch.load(context.artifacts["weights"], map_location="cpu", weights_only=True)
        self.network.load_state_dict(state)
        self.network.eval()

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        columns = self.metadata["feature_columns"]
        return dense_float32(self.preprocessor.transform(frame[columns]))

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        del context, params
        matrix = torch.from_numpy(self.transform(model_input))
        with torch.inference_mode():
            return torch.sigmoid(self.network(matrix)).numpy().reshape(-1)

    def explain(self, frame: pd.DataFrame, limit: int = 5) -> list[dict[str, object]]:
        transformed = self.transform(frame)[0]
        baseline = np.asarray(self.metadata["background_mean"], dtype=np.float32)
        weights = self.network.weight.detach().numpy().reshape(-1)
        contributions = (transformed - baseline) * weights
        raw_row = frame.iloc[0].to_dict()
        reasons = []
        for index in np.argsort(np.abs(contributions))[::-1][:limit]:
            name = self.metadata["transformed_features"][int(index)]
            feature = raw_feature_name(name, self.metadata["categorical_features"])
            value = raw_row.get(feature)
            if pd.isna(value):
                value = None
            elif hasattr(value, "item"):
                value = value.item()
            reasons.append(
                {
                    "feature": feature,
                    "transformed_feature": name,
                    "logit_contribution": float(contributions[index]),
                    "value": value,
                }
            )
        return reasons
