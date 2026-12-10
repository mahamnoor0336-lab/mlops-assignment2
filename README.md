# Assignment 2 – Continuous Integration for an ML Application

A small machine-learning application (Logistic Regression on two features) with a
FastAPI REST API and a GitHub Actions CI pipeline.

## Project structure

```
.github/workflows/ci.yml   CI pipeline (GitHub Actions)
app/train.py               train the model, save model + training metrics
app/predict.py             evaluate a saved model on a dataset
app/inference.py           load the model and make single predictions
app/api.py                 FastAPI app with /health and /predict
data/generate_data.py      generate the datasets
tests/test_training.py     tests for data, training and evaluation
tests/test_api.py          tests for the API endpoints
requirements.txt           dependencies
```

## Run locally

```bash
pip install -r requirements.txt
python data/generate_data.py
python -m app.train --train data/train_A.csv --model artifacts/model_A.joblib --metrics artifacts/model_A_train_metrics.json --version A
python -m app.predict --model artifacts/model_A.joblib --data data/test_A.csv --metrics artifacts/model_A_test_A.json
python -m pytest -v
```

## Start the API

```bash
uvicorn app.api:app --reload
```

- Health check: `GET http://127.0.0.1:8000/health`
- Prediction: `POST http://127.0.0.1:8000/predict` with body `{"x1": 1.5, "x2": 1.2}`
- Interactive docs: http://127.0.0.1:8000/docs

## CI pipeline

On every push to `main` the workflow in `.github/workflows/ci.yml` runs on `ubuntu-latest`
with Python 3.12: install dependencies → generate data → train → evaluate → run tests →
package app, model and metrics → upload the package as the artifact `ml-app-package`.
