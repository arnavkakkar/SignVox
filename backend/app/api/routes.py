"""API route definitions for SignVox.

All routes are thin: they validate/parse HTTP input via Pydantic
schemas, delegate to the service layer, and translate domain
exceptions into appropriate HTTP error responses.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    LoadModelRequest,
    PredictRequest,
    PredictResponse,
    SaveModelRequest,
    SimpleStatusResponse,
    TrainRequest,
    TrainResponse,
)
from app.services.prediction_service import prediction_service
from app.utils.exceptions import DatasetNotFoundError, ModelNotFoundError, SignVoxError
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.get("/", response_model=SimpleStatusResponse, tags=["health"])
async def health_check() -> SimpleStatusResponse:
    """Basic health check endpoint."""
    return SimpleStatusResponse(status="ok", message="SignVox backend is running.")


@router.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(request: PredictRequest) -> PredictResponse:
    """Predict a gesture from a 63-length landmark feature vector."""
    try:
        gesture, confidence = prediction_service.predict(request.features)
        return PredictResponse(gesture=gesture, confidence=round(confidence, 4))
    except ModelNotFoundError as exc:
        logger.error("Prediction failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SignVoxError as exc:
        logger.error("Prediction failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/train", response_model=TrainResponse, tags=["training"])
async def train(request: TrainRequest) -> TrainResponse:
    """Train (or retrain) the gesture classifier from a CSV dataset."""
    try:
        best_metrics, all_results = prediction_service.train(
            dataset_path=request.dataset_path,
            model_type=request.model_type,
            test_size=request.test_size,
        )
        return TrainResponse(
            best_model=prediction_service.model.model_name,
            accuracy=best_metrics.accuracy,
            precision=best_metrics.precision,
            recall=best_metrics.recall,
            f1_score=best_metrics.f1,
            confusion_matrix=best_metrics.confusion,
            labels=best_metrics.labels,
            all_results=all_results,
        )
    except DatasetNotFoundError as exc:
        logger.error("Training failed: %s", exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SignVoxError as exc:
        logger.error("Training failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/save-model", response_model=SimpleStatusResponse, tags=["training"])
async def save_model(request: SaveModelRequest) -> SimpleStatusResponse:
    """Persist the currently trained model to disk."""
    try:
        path = prediction_service.save_model(filename=request.filename)
        return SimpleStatusResponse(status="ok", message=f"Model saved to {path}")
    except ModelNotFoundError as exc:
        logger.error("Save failed: %s", exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/load-model", response_model=SimpleStatusResponse, tags=["training"])
async def load_model(request: LoadModelRequest) -> SimpleStatusResponse:
    """Load a previously saved model from disk."""
    try:
        path = prediction_service.load_model(filename=request.filename)
        return SimpleStatusResponse(status="ok", message=f"Model loaded from {path}")
    except ModelNotFoundError as exc:
        logger.error("Load failed: %s", exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
