"""Command-line inference entry point for a CSV containing feature columns only."""
import argparse
import csv
from inference import predict_from_csv


def read_feature_rows(path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [[float(value) for value in row.values()] for row in reader]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/inference.csv")
    parser.add_argument("--model", default="outputs/model/model.json")
    parser.add_argument("--output", default="outputs/predictions/predictions.csv")
    args = parser.parse_args()
    rows = read_feature_rows(args.input)
    print(predict_from_csv(rows, args.model, args.output))
