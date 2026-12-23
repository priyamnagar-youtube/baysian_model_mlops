"""Gaussian Naive Bayes implemented using only the Python standard library."""
import json
import math
from pathlib import Path


class GaussianNaiveBayes:
    def __init__(self, variance_smoothing=1e-9):
        self.variance_smoothing = variance_smoothing
        self.classes = []
        self.priors = {}
        self.means = {}
        self.variances = {}
        self.n_features = None

    def fit(self, X, y):
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and have the same length.")
        self.n_features = len(X[0])
        if self.n_features == 0:
            raise ValueError("Each row must contain at least one feature.")
        if any(len(row) != self.n_features for row in X):
            raise ValueError("All rows in X must have the same number of features.")

        self.classes = sorted(set(y))
        total = len(y)
        for label in self.classes:
            rows = [X[i] for i in range(total) if y[i] == label]
            self.priors[label] = len(rows) / total
            self.means[label] = []
            self.variances[label] = []
            for j in range(self.n_features):
                values = [float(row[j]) for row in rows]
                mean = sum(values) / len(values)
                variance = sum((v - mean) ** 2 for v in values) / len(values)
                self.means[label].append(mean)
                self.variances[label].append(max(variance, self.variance_smoothing))
        return self

    def _log_gaussian(self, value, mean, variance):
        return -0.5 * math.log(2 * math.pi * variance) - ((value - mean) ** 2) / (2 * variance)

    def predict_one(self, row):
        if not self.classes:
            raise RuntimeError("Model has not been trained.")
        if len(row) != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {len(row)}.")

        scores = {}
        for label in self.classes:
            score = math.log(self.priors[label])
            for j, value in enumerate(row):
                score += self._log_gaussian(
                    float(value), self.means[label][j], self.variances[label][j]
                )
            scores[label] = score
        return max(scores, key=scores.get)

    def predict(self, X):
        return [self.predict_one(row) for row in X]

    def save(self, path):
        payload = {
            "variance_smoothing": self.variance_smoothing,
            "classes": self.classes,
            "priors": self.priors,
            "means": self.means,
            "variances": self.variances,
            "n_features": self.n_features,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        model = cls(payload["variance_smoothing"])
        model.classes = payload["classes"]
        model.priors = payload["priors"]
        model.means = payload["means"]
        model.variances = payload["variances"]
        model.n_features = payload["n_features"]
        return model
