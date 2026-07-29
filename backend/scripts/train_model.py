"""CLI entrypoint for training the SignVox gesture classifier.

Loads a landmarks CSV, trains and compares Random Forest / SVM / KNN,
prints a full evaluation report, and saves the best-performing model
to saved_models/gesture_model.joblib via Joblib.

Usage:
    python scripts/train_model.py --dataset data/landmarks.csv
    python scripts/train_model.py --dataset data/landmarks.csv --model random_forest
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow running this script directly (adds backend/ to the path so
# `app` is importable without installing the package).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ml.model import GestureModel  # noqa: E402
from app.utils.logger import get_logger  # noqa: E402

logger = get_logger("train_model")


def print_report(model_name: str, metrics, labels) -> None:
    print("\n" + "=" * 60)
    print(f"BEST MODEL: {model_name}")
    print("=" * 60)
    print(f"Accuracy:  {metrics.accuracy:.4f}")
    print(f"Precision: {metrics.precision:.4f}")
    print(f"Recall:    {metrics.recall:.4f}")
    print(f"F1 Score:  {metrics.f1:.4f}")
    print("\nConfusion Matrix (rows=true, cols=predicted):")
    print("Labels:", labels)
    for row in metrics.confusion:
        print(row)
    print("=" * 60 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SignVox gesture classifier.")
    parser.add_argument("--dataset", type=str, default="data/landmarks.csv")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["random_forest", "svm", "knn"],
        help="Train only this model type. Omit to compare all three.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output-dir", type=str, default="saved_models")
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        logger.error("Dataset not found at %s", args.dataset)
        sys.exit(1)

    model = GestureModel()
    best_metrics, all_results = model.train(
        dataset_path=args.dataset, model_type=args.model, test_size=args.test_size
    )

    print("\nAll candidate results:")
    for name, res in all_results.items():
        print(f"  {name}: {res}")

    print_report(model.model_name, best_metrics, model.labels)

    path = model.save(model_dir=args.output_dir)
    logger.info("Training complete. Model saved to %s", path)


if __name__ == "__main__":
    main()
