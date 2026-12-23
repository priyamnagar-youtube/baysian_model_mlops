# Bayesian MLOps Starter (Python standard library only)

A beginner-friendly machine-learning project to learn the MLOps lifecycle using a
Gaussian Naive Bayes classifier implemented from scratch. It uses **no NumPy,
pandas, scikit-learn, or other ML library**, and has no FastAPI/web application.

The example predicts whether a student passes an exam from:
- study hours
- sleep hours
- number of practice tests

This is a teaching example, not a production-quality model.

## 1. Project structure

```text
bayesian-mlops-starter/
├── data/
│   ├── train.csv
│   └── inference.csv
├── src/
│   ├── bayesian_model.py   # Bayesian algorithm, written from scratch
│   ├── data_utils.py       # CSV read/write helpers
│   ├── training.py         # reusable training function + CLI entry point
│   ├── inference.py        # reusable prediction functions
│   └── predict.py          # command-line inference entry point
├── tests/
│   └── test_model.py
├── requirements.txt
└── README.md
```

## 2. Run locally

Use Python 3.10+.

### Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

There are no third-party runtime packages to install.

### Train

Run from the repository root:

```bash
python src/training.py
```

Expected artifacts:
- `outputs/model/model.json` — learned model parameters
- `outputs/metrics/metrics.txt` — validation accuracy and run details

### Infer

```bash
python src/predict.py
```

Predictions are written to `outputs/predictions/predictions.csv`.

### Call the functions from another Python file

```python
from src.training import train_model
from src.inference import predict

train_model()
labels = predict([[2.0, 5.5, 1], [4.5, 7.2, 3]])
print(labels)
```

If importing as a package, add an empty `src/__init__.py` file and use package-relative
imports consistently. The command-line entry points above are the simplest starting path.

## 3. What is the Bayesian model doing?

Gaussian Naive Bayes applies Bayes' rule:

`P(class | features) ∝ P(class) × P(features | class)`

It estimates:
- a prior probability for each class
- a mean and variance for each feature within each class

It assumes features are conditionally independent given the class, and each feature
follows a Gaussian distribution within a class. The model predicts the class with the
largest log-posterior score. The implementation uses Python's `math` and `json` modules.

## 4. What are the MLOps building blocks here?

| Project part | Purpose | Later Azure ML concept |
|---|---|---|
| `data/train.csv` | Training input | Data asset |
| `training.py` | Train and evaluate | Command job / pipeline component |
| `model.json` | Trained model artifact | Model asset |
| `metrics.txt` | Evaluation output | Job output / metric |
| `inference.py` | Reusable prediction logic | Online endpoint scoring logic (if needed) |
| GitHub repository | Version-controlled source | CI trigger / source for GitHub Actions |
| `tests/` | Basic correctness checks | CI test step |

Important distinction: **training and inference are separate operations**.
Training estimates parameters and saves them. Inference loads those saved parameters and
predicts; it does not train again.

## 5. Suggested learning sequence for Azure ML

Do not start with GitHub Actions or an endpoint. First prove that the Python code works.

1. Run training locally and inspect `outputs/model/model.json`.
2. Run inference locally and inspect the predictions CSV.
3. Push this repository to GitHub.
4. In Azure ML Studio, create a command job that runs `python src/training.py`.
5. Configure the job's code folder, compute, and input data. Inspect the job logs and outputs.
6. Register the resulting `model.json` as an Azure ML model asset.
7. Create a second command job for inference, using the registered model as an input.
8. Once both jobs work manually, compose them into an Azure ML pipeline: data/training step,
   evaluation step, and model-registration step (registration should happen only when your
   chosen metric threshold is met).
9. Add GitHub Actions later to run tests and submit the Azure ML pipeline when code is pushed
   or merged.

A pipeline is not just a Python file that runs continuously. It is a workflow definition
that connects executable steps, inputs, outputs, and dependencies. Azure ML schedules and
executes those steps on the configured compute.

## 6. Current limitations (intentional for learning)

- The dataset is tiny and synthetic.
- The holdout split is deterministic and not stratified.
- No model registry, data versioning, drift monitoring, or automated retraining yet.
- No API or web app. The inference function can be called by another Python process.
- This example uses a simple CSV file. In Azure ML, you will later replace this local path
  with a mounted or downloaded data asset path supplied to the job.

## 7. Git commands

```bash
git init
git add .
git commit -m "Add Bayesian ML training and inference starter"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```
