"""Train a Logistic Regression model on a CSV dataset and save it as an artifact."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

FEATURES = ["x1", "x2"]
TARGET = "label"


def train_model(df: pd.DataFrame) -> LogisticRegression:
    """Fit a Logistic Regression model on the features x1, x2."""
    model = LogisticRegression(random_state=42)
    model.fit(df[FEATURES], df[TARGET])
    return model


def compute_metrics(model, df: pd.DataFrame) -> dict:
    """Return accuracy and F1 score of the model on the given dataset."""
    predictions = model.predict(df[FEATURES])
    return {
        "accuracy": float(accuracy_score(df[TARGET], predictions)),
        "f1": float(f1_score(df[TARGET], predictions)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.train)
    model = train_model(df)
    metrics = {"model_version": args.version, **compute_metrics(model, df)}

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, args.model)
    Path(args.metrics).write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
