# -*- coding: utf-8 -*-
"""Train a tiny local model from examples/sample_reviews.csv.

The generated model files are intentionally ignored by git. They are only meant
to make the Flask API runnable without bundling a real review dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PYTHON_ML = ROOT / "python_ml"
sys.path.insert(0, str(PYTHON_ML))

from models.sentiment_classifier import SentimentClassifier
from utils.feature_engineering import FeatureExtractor
from utils.preprocessor import TextPreprocessor


def train_sample_model(
    input_csv: Path | None = None,
    models_dir: Path | None = None,
) -> dict:
    input_csv = input_csv or ROOT / "examples" / "sample_reviews.csv"
    models_dir = models_dir or PYTHON_ML / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    preprocessor = TextPreprocessor()
    processed = df["review"].fillna("").apply(preprocessor.process)

    extractor = FeatureExtractor(max_features=1000, ngram_range=(1, 1), min_df=1)
    features = extractor.fit_transform_tfidf(processed)
    labels = df["label"].astype(int).to_numpy()

    classifier = SentimentClassifier(model_type="svm")
    history = classifier.train(features, labels)

    extractor.save(models_dir / "tfidf_vectorizer.pkl")
    classifier.save(models_dir / "svm_model.pkl")

    return {
        "input": str(input_csv),
        "samples": len(df),
        "models_dir": str(models_dir),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sample sentiment model")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    args = parser.parse_args()

    result = train_sample_model(args.input, args.models_dir)
    print("Sample model trained")
    print(f"Samples: {result['samples']}")
    print(f"Models dir: {result['models_dir']}")


if __name__ == "__main__":
    main()
