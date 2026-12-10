"""Evaluate a trained model on a labelled CSV dataset and save the metrics."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from app.train import compute_metrics


def evaluate(model_path: str, data_path: str) -> dict:
    """Load a saved model and compute its metrics on a dataset."""
    model = joblib.load(model_path)
    df = pd.read_csv(data_path)
    return compute_metrics(model, df)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--metrics", required=True)
    args = parser.parse_args()

    metrics = evaluate(args.model, args.data)

    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
