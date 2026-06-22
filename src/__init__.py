"""Procedural synthetic image data generation with controllable factors."""

from .generator import (
    Factors,
    Sample,
    SyntheticImageGenerator,
    SyntheticDataset,
)
from .classifier import TinyClassifier, train_classifier, evaluate

__all__ = [
    "Factors",
    "Sample",
    "SyntheticImageGenerator",
    "SyntheticDataset",
    "TinyClassifier",
    "train_classifier",
    "evaluate",
]
