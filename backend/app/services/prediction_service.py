"""Service layer that mediates between the API layer and the ML model.

Keeping this separate from app/api/routes.py means the API layer stays
thin (HTTP concerns only) while this module owns the actual business
logic and the single shared GestureModel instance used across requests.
"""

from __future__ import annotations

import os
from typing import Optional

from app.ml.model import DEFAULT_MODEL_DIR, GestureModel
from app.utils.exceptions import ModelNotFoundError
from app.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_DATASET_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "landmarks.csv")
)


class PredictionService:
    """Singleton-style holder for the active GestureModel."""

    def __init__(self) -> None:
        self.model = GestureModel()
        # Try to load a previously saved model on startup, if one exists.
        try:
            self.model.load()
        except ModelNotFoundError:
            logger.warning("No saved model found on startup. Train or load one via the API.")

    def predict(self, features: list[float]) -> tuple[str, float]:
        return self.model.predict(features)

    def train(self, dataset_path: Optional[str], model_type: Optional[str], test_size: float):
        path = dataset_path or DEFAULT_DATASET_PATH
        if not os.path.exists(path):
            from app.utils.exceptions import DatasetNotFoundError

            raise DatasetNotFoundError(f"Dataset not found at {path}")
        return self.model.train(dataset_path=path, model_type=model_type, test_size=test_size)

    def save_model(self, filename: Optional[str]) -> str:
        return self.model.save(filename=filename)

    def load_model(self, filename: Optional[str]) -> str:
        return self.model.load(filename=filename)

    @property
    def is_ready(self) -> bool:
        return self.model.is_loaded


# Single shared instance used by the API routes (simple in-process singleton;
# swap for a proper DI container if this grows beyond one process).
prediction_service = PredictionService()
