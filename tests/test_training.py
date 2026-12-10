"""Tests for data generation, model training and model evaluation."""

import json
from pathlib import Path

import joblib
import pandas as pd

from app.predict import evaluate
from app.train import compute_metrics, train_model
from data.generate_data import main as generate_all, make_data

EXPECTED_FILES = ["train_A.csv", "test_A.csv", "test_B.csv", "train_AB.csv", "test_C.csv"]


def test_data_generation_creates_all_files():
    generate_all()
    for filename in EXPECTED_FILES:
        path = Path("data") / filename
        assert path.exists(), f"{filename} was not created"
        df = pd.read_csv(path)
        assert not df.empty
        assert {"x1", "x2", "label"} <= set(df.columns)


def test_generated_data_structure():
    df = make_data(800, 1, "train_A")
    assert len(df) == 800
    assert list(df.columns) == ["x1", "x2", "label"]
    assert set(df["label"].unique()) <= {0, 1}
    assert df.isna().sum().sum() == 0


def test_data_generation_is_reproducible():
    a = make_data(100, 1, "train_A")
    b = make_data(100, 1, "train_A")
    pd.testing.assert_frame_equal(a, b)


def test_model_training_and_serialization(tmp_path):
    model = train_model(make_data(800, 1, "train_A"))
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)

    assert model_path.exists()
    loaded = joblib.load(model_path)
    X = pd.DataFrame({"x1": [2.0, -2.0], "x2": [2.0, -2.0]})
    assert list(loaded.predict(X)) == list(model.predict(X))


def test_model_evaluation_generates_metrics(tmp_path):
    model = train_model(make_data(800, 1, "train_A"))
    model_path = tmp_path / "model.joblib"
    data_path = tmp_path / "test.csv"
    joblib.dump(model, model_path)
    make_data(400, 2, "test_A").to_csv(data_path, index=False)

    metrics = evaluate(str(model_path), str(data_path))

    assert set(metrics) == {"accuracy", "f1"}
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    # Quality gate: the model must clearly beat random guessing on test_A.
    assert metrics["accuracy"] > 0.85
    json.dumps(metrics)  # metrics must be serialisable to JSON


def test_compute_metrics_keys():
    df = make_data(200, 7, "train_A")
    metrics = compute_metrics(train_model(df), df)
    assert set(metrics) == {"accuracy", "f1"}
