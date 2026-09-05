"""P8 Cross-Fitted Conditional Barker detector."""

from .detector import (
    P8BaseDetector,
    P8BaseScore,
    load_detector,
    score_from_group_folds,
)
from .formation_detector import (
    FORMATION_ARTIFACT_FORMAT,
    load_formation_detector,
    load_formation_frame_artifact,
)

__all__ = [
    "P8BaseDetector",
    "P8BaseScore",
    "FORMATION_ARTIFACT_FORMAT",
    "load_detector",
    "load_formation_detector",
    "load_formation_frame_artifact",
    "score_from_group_folds",
]
