"""Tune the PyTorch classifier against held-out Delta gold data."""

from __future__ import annotations

import json

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from apps.modeling.torch_model import dense_float32
from apps.training.train import (
    FEATURE_COLUMNS,
    REPORT_ROOT,
    build_preprocessor,
    load_training_data,
    probabilities,
    train_network,
)


def main() -> None:
    data, version = load_training_data()
    train, validation = train_test_split(
        data, test_size=0.30, stratify=data["defaulted"], random_state=42
    )
    preprocessor = build_preprocessor()
    x_train = dense_float32(preprocessor.fit_transform(train[FEATURE_COLUMNS]))
    x_validation = dense_float32(preprocessor.transform(validation[FEATURE_COLUMNS]))
    results = []
    for learning_rate in (0.01, 0.03, 0.06):
        for weight_decay in (0.0, 0.001):
            network = train_network(
                x_train, train["defaulted"].to_numpy(),
                learning_rate=learning_rate, weight_decay=weight_decay,
            )
            auc = roc_auc_score(
                validation["defaulted"], probabilities(network, x_validation)
            )
            results.append({
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "roc_auc": float(auc),
            })
    best = max(results, key=lambda item: item["roc_auc"])
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    report = {"framework": "PyTorch", "delta_gold_version": version,
              "best_params": best, "trials": results}
    (REPORT_ROOT / "tuning_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
