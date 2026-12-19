"""Check that the PyTorch training path learns a useful binary decision boundary."""

from __future__ import annotations

import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from apps.training.train import probabilities, train_network


class TorchTrainingTests(unittest.TestCase):
    def test_classifier_learns_separable_data(self) -> None:
        generator = np.random.default_rng(42)
        features = generator.normal(size=(200, 3)).astype(np.float32)
        labels = (features[:, 0] - 0.6 * features[:, 1] > 0).astype(int)
        model = train_network(features, labels, epochs=120)
        self.assertGreater(roc_auc_score(labels, probabilities(model, features)), 0.97)


if __name__ == "__main__":
    unittest.main()
