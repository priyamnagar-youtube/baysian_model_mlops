"""Small CSV helpers using only the Python standard library."""
import csv
from pathlib import Path


def load_csv(path, target_column="label"):
    X, y = [], []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        feature_columns = [c for c in reader.fieldnames if c != target_column]
        for row in reader:
            X.append([float(row[c]) for c in feature_columns])
            y.append(row[target_column])
    return X, y, feature_columns


def write_predictions(path, rows, predictions):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_number", "prediction"])
        for i, prediction in enumerate(predictions, start=1):
            writer.writerow([i, prediction])
