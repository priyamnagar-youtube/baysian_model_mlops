"""Training function: load data, fit model, evaluate, and save artifacts."""
from pathlib import Path
from data_utils import load_csv
from bayesian_model import GaussianNaiveBayes


def accuracy_score(actual, predicted):
    if not actual:
        return 0.0
    return sum(a == p for a, p in zip(actual, predicted)) / len(actual)


def train_model(
    data_path="data/train.csv",
    model_path="outputs/model/model.json",
    metrics_path="outputs/metrics/metrics.txt",
):
    X, y, feature_columns = load_csv(data_path)

    # Simple deterministic holdout split: last 20% is validation data.
    split = max(1, int(len(X) * 0.8))
    if split >= len(X):
        raise ValueError("Need at least 2 rows to create a train/validation split.")

    X_train, y_train = X[:split], y[:split]
    X_valid, y_valid = X[split:], y[split:]

    model = GaussianNaiveBayes().fit(X_train, y_train)
    predictions = model.predict(X_valid)
    accuracy = accuracy_score(y_valid, predictions)

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"validation_accuracy={accuracy:.4f}\n")
        f.write(f"training_rows={len(X_train)}\n")
        f.write(f"validation_rows={len(X_valid)}\n")
        f.write(f"features={','.join(feature_columns)}\n")

    return {"validation_accuracy": accuracy, "model_path": model_path}


if __name__ == "__main__":
    result = train_model()
    print(result)
