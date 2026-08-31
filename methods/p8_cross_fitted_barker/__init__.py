"""P8 Cross-Fitted Conditional Barker detector."""

from .detector import (
    P8BaseDetector,
    P8BaseScore,
    load_detector,
    score_from_group_folds,
)

__all__ = [
    "P8BaseDetector",
    "P8BaseScore",
    "load_detector",
    "score_from_group_folds",
]
