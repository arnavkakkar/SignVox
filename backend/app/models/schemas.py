"""Pydantic request/response schemas for the SignVox API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

# 21 MediaPipe hand landmarks * (x, y, z) = 63 features
NUM_LANDMARKS = 21
FEATURE_VECTOR_LENGTH = NUM_LANDMARKS * 3


class PredictRequest(BaseModel):
    """Request body for POST /predict.

    The `features` list must contain exactly 63 floats: 21 landmarks
    each with (x, y, z) coordinates, flattened in landmark order.
    This is the same shape regardless of whether the source is a
    webcam + MediaPipe pipeline or a future sensor glove, which is
    the whole point of the feature-vector abstraction.
    """

    features: List[float] = Field(
        ...,
        description="Flattened feature vector of length 63 (21 landmarks x, y, z).",
    )

    @field_validator("features")
    @classmethod
    def validate_length(cls, value: List[float]) -> List[float]:
        if len(value) != FEATURE_VECTOR_LENGTH:
            raise ValueError(
                f"features must have exactly {FEATURE_VECTOR_LENGTH} values, "
                f"got {len(value)}"
            )
        return value


class PredictResponse(BaseModel):
    """Response body for POST /predict."""

    gesture: str
    confidence: float


class TrainRequest(BaseModel):
    """Request body for POST /train."""

    dataset_path: Optional[str] = Field(
        default=None,
        description="Path to the training CSV. Defaults to backend/data/landmarks.csv.",
    )
    model_type: Optional[str] = Field(
        default=None,
        description="One of 'random_forest', 'svm', 'knn'. If omitted, all are "
        "trained and the best-performing one is selected.",
    )
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)


class TrainResponse(BaseModel):
    """Response body for POST /train."""

    best_model: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: List[List[int]]
    labels: List[str]
    all_results: dict


class SaveModelRequest(BaseModel):
    """Request body for POST /save-model."""

    filename: Optional[str] = Field(default=None, description="Optional custom filename.")


class LoadModelRequest(BaseModel):
    """Request body for POST /load-model."""

    filename: Optional[str] = Field(default=None, description="Optional custom filename.")


class SimpleStatusResponse(BaseModel):
    """Generic status response."""

    status: str
    message: str
