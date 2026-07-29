"""Custom exception types used across the SignVox backend."""

from __future__ import annotations


class SignVoxError(Exception):
    """Base exception for all SignVox application errors."""


class ModelNotFoundError(SignVoxError):
    """Raised when a prediction/save is requested but no model is loaded/found."""


class DatasetNotFoundError(SignVoxError):
    """Raised when a training dataset CSV cannot be located."""


class InvalidFeatureVectorError(SignVoxError):
    """Raised when an incoming feature vector has the wrong shape or values."""


class NoHandDetectedError(SignVoxError):
    """Raised when no hand landmarks could be detected in a frame."""


class CameraUnavailableError(SignVoxError):
    """Raised when the webcam device cannot be opened."""
