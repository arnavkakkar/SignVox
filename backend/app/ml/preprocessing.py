"""Preprocessing utilities shared by training and inference.

Keeping this separate means both the /train pipeline and the /predict
pipeline apply *identical* normalization to a raw 63-length feature
vector, regardless of whether it originated from MediaPipe (camera)
or, in the future, a sensor glove.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.models.schemas import FEATURE_VECTOR_LENGTH
from app.utils.exceptions import InvalidFeatureVectorError
from app.utils.logger import get_logger

logger = get_logger(__name__)


def normalize_landmarks(features: np.ndarray) -> np.ndarray:
    """Normalize a flattened (63,) landmark vector to be scale/translation invariant.

    Steps:
    1. Reshape into (21, 3).
    2. Translate so the wrist (landmark 0) is the origin.
    3. Scale so the largest distance from the wrist is 1.0.

    This makes the model robust to hand size and position in frame,
    which matters a lot for a webcam pipeline and is irrelevant (but
    harmless) for a future glove pipeline that might already provide
    normalized sensor values.
    """
    features = np.asarray(features, dtype=np.float64)

    if features.shape[-1] != FEATURE_VECTOR_LENGTH:
        raise InvalidFeatureVectorError(
            f"Expected a flattened vector of length {FEATURE_VECTOR_LENGTH}, "
            f"got shape {features.shape}"
        )

    points = features.reshape(21, 3)
    origin = points[0].copy()
    translated = points - origin

    max_dist = np.linalg.norm(translated, axis=1).max()
    if max_dist < 1e-9:
        max_dist = 1.0

    normalized = translated / max_dist
    return normalized.flatten()


def normalize_batch(matrix: np.ndarray) -> np.ndarray:
    """Apply normalize_landmarks row-wise to a (n_samples, 63) matrix."""
    return np.array([normalize_landmarks(row) for row in matrix])


def load_dataset(csv_path: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a landmarks CSV into (X, y, label_names).

    Expected CSV format: x1,y1,z1,...,x21,y21,z21,label
    """
    df = pd.read_csv(csv_path)

    if "label" not in df.columns:
        raise InvalidFeatureVectorError("Dataset CSV must contain a 'label' column.")

    feature_cols = [c for c in df.columns if c != "label"]
    if len(feature_cols) != FEATURE_VECTOR_LENGTH:
        raise InvalidFeatureVectorError(
            f"Dataset must have {FEATURE_VECTOR_LENGTH} feature columns, "
            f"found {len(feature_cols)}"
        )

    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label"].astype(str).to_numpy()

    X = normalize_batch(X)
    labels = sorted(df["label"].astype(str).unique().tolist())

    logger.info("Loaded dataset: %d samples, %d classes", len(X), len(labels))
    return X, y, labels
