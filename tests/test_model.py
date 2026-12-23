import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bayesian_model import GaussianNaiveBayes


def test_fit_predict_and_save_load(tmp_path):
    X = [[1.0, 5.0], [2.0, 5.5], [4.0, 7.0], [5.0, 7.5]]
    y = ["fail", "fail", "pass", "pass"]
    model = GaussianNaiveBayes().fit(X, y)
    assert model.predict([[1.5, 5.2], [4.5, 7.2]]) == ["fail", "pass"]
    path = tmp_path / "model.json"
    model.save(path)
    loaded = GaussianNaiveBayes.load(path)
    assert loaded.predict([[1.5, 5.2]]) == ["fail"]
