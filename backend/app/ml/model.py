"""Gesture classification model: training, evaluation, persistence, inference.

Design principle: this module only ever deals with feature vectors
(numpy arrays). It has no knowledge of MediaPipe, OpenCV, or webcams,
so the exact same code will work unmodified if the feature vectors
later come from a sensor glove instead of a camera.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass, field
from typing import Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from app.ml.preprocessing import load_dataset, normalize_landmarks
from app.utils.exceptions import ModelNotFoundError
from app.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "saved_models")
DEFAULT_MODEL_DIR = os.path.abspath(DEFAULT_MODEL_DIR)
DEFAULT_MODEL_FILENAME = "gesture_model.joblib"

CANDIDATE_MODELS = {
    "random_forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "svm": lambda: SVC(kernel="rbf", probability=True, random_state=42),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5),
}


@dataclass
class EvalMetrics:
    """Container for classification evaluation results."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: list
    labels: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1,
        }


class GestureModel:
    """Wraps a scikit-learn classifier for ISL gesture recognition."""

    def __init__(self) -> None:
        self.classifier = None
        self.model_name: Optional[str] = None
        self.labels: list[str] = []
        self.trained_at: Optional[str] = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        dataset_path: str,
        model_type: Optional[str] = None,
        test_size: float = 0.2,
    ) -> tuple[EvalMetrics, dict]:
        """Train one or all candidate classifiers and keep the best one.

        Returns the metrics of the selected (best) model, plus a dict of
        every candidate's metrics for transparency/debugging.
        """
        X, y, labels = load_dataset(dataset_path)
        self.labels = labels

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y if len(set(y)) > 1 else None
        )

        candidates = (
            {model_type: CANDIDATE_MODELS[model_type]}
            if model_type
            else CANDIDATE_MODELS
        )

        all_results: dict = {}
        best_name, best_clf, best_metrics = None, None, None

        for name, factory in candidates.items():
            logger.info("Training candidate model: %s", name)
            clf = factory()
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)

            metrics = EvalMetrics(
                accuracy=accuracy_score(y_test, preds),
                precision=precision_score(y_test, preds, average="weighted", zero_division=0),
                recall=recall_score(y_test, preds, average="weighted", zero_division=0),
                f1=f1_score(y_test, preds, average="weighted", zero_division=0),
                confusion=confusion_matrix(y_test, preds, labels=labels).tolist(),
                labels=labels,
            )
            all_results[name] = metrics.as_dict()
            logger.info("%s -> accuracy=%.4f f1=%.4f", name, metrics.accuracy, metrics.f1)

            if best_metrics is None or metrics.f1 > best_metrics.f1:
                best_name, best_clf, best_metrics = name, clf, metrics

        self.classifier = best_clf
        self.model_name = best_name
        self.trained_at = dt.datetime.utcnow().isoformat()

        logger.info("Best model selected: %s (f1=%.4f)", best_name, best_metrics.f1)
        return best_metrics, all_results

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(self, features: list[float]) -> tuple[str, float]:
        """Predict a gesture label and confidence from a raw feature vector."""
        if self.classifier is None:
            raise ModelNotFoundError("No model is loaded. Train or load a model first.")

        normalized = normalize_landmarks(np.array(features)).reshape(1, -1)

        prediction = self.classifier.predict(normalized)[0]

        if hasattr(self.classifier, "predict_proba"):
            probabilities = self.classifier.predict_proba(normalized)[0]
            confidence = float(np.max(probabilities))
        else:
            confidence = 1.0

        return str(prediction), confidence

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, model_dir: str = DEFAULT_MODEL_DIR, filename: Optional[str] = None) -> str:
        if self.classifier is None:
            raise ModelNotFoundError("No trained model to save.")

        os.makedirs(model_dir, exist_ok=True)
        filename = filename or DEFAULT_MODEL_FILENAME
        path = os.path.join(model_dir, filename)

        payload = {
            "classifier": self.classifier,
            "model_name": self.model_name,
            "labels": self.labels,
            "trained_at": self.trained_at,
        }
        joblib.dump(payload, path)
        logger.info("Model saved to %s", path)
        return path

    def load(self, model_dir: str = DEFAULT_MODEL_DIR, filename: Optional[str] = None) -> str:
        filename = filename or DEFAULT_MODEL_FILENAME
        path = os.path.join(model_dir, filename)

        if not os.path.exists(path):
            raise ModelNotFoundError(f"No saved model found at {path}")

        payload = joblib.load(path)
        self.classifier = payload["classifier"]
        self.model_name = payload["model_name"]
        self.labels = payload["labels"]
        self.trained_at = payload["trained_at"]

        logger.info("Model loaded from %s (type=%s)", path, self.model_name)
        return path

    @property
    def is_loaded(self) -> bool:
        return self.classifier is not None
