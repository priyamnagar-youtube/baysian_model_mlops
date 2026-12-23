"""Inference function. This loads a previously trained model; it does not retrain."""
from bayesian_model import GaussianNaiveBayes
from data_utils import write_predictions


def predict(input_rows, model_path="outputs/model/model.json"):
    model = GaussianNaiveBayes.load(model_path)
    return model.predict(input_rows)


def predict_from_csv(
    input_rows,
    model_path="outputs/model/model.json",
    output_path="outputs/predictions/predictions.csv",
):
    predictions = predict(input_rows, model_path)
    write_predictions(output_path, input_rows, predictions)
    return predictions
