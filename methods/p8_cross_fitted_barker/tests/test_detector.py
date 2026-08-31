from __future__ import annotations

import pytest
import pandas as pd
import torch

from methods.p8_cross_fitted_barker.detector import (
    P8BaseDetector,
    P8BaseScore,
    score_from_group_folds,
)
from methods.p8_cross_fitted_barker.scripts.evaluate_manifest import signature


def test_materialized_score_matches_explicit_off_diagonal_average() -> None:
    generator = torch.Generator().manual_seed(11)
    value = torch.randn(2, 3, 7, 5, generator=generator)
    score, folds = score_from_group_folds(value)
    explicit = []
    for fold in range(2):
        total = 0.0
        for group in range(3):
            current = value[fold, group].double()
            gram = current @ current.T
            total += (
                gram.sum() - torch.diagonal(gram).sum()
            ) / (len(current) * (len(current) - 1))
        explicit.append(total)
    torch.testing.assert_close(folds, torch.stack(explicit))
    torch.testing.assert_close(score, torch.stack(explicit).mean())


def test_score_rejects_invalid_fold_shape() -> None:
    with pytest.raises(ValueError):
        score_from_group_folds(torch.zeros(1, 3, 7, 5))


def test_threshold_is_strict_and_optional() -> None:
    detector = object.__new__(P8BaseDetector)
    torch.nn.Module.__init__(detector)
    detector.threshold = 2.0
    score = P8BaseScore(2.0, (2.0, 2.0), 0.0, 0.0, 1)
    assert not detector.is_anomalous(score)
    assert detector.is_anomalous(2.0001)
    detector.threshold = None
    with pytest.raises(RuntimeError):
        detector.is_anomalous(3.0)


def test_resume_signature_covers_manifest_metadata(tmp_path) -> None:
    artifact = tmp_path / "artifact.pt"
    artifact.write_bytes(b"frozen-real-only-artifact")
    first = pd.DataFrame({
        "path": [r"D:\images\same.png"],
        "label": ["real"],
        "source": ["heldout"],
    })
    changed = first.assign(label="fake")
    first_signature = signature(artifact, first, None, 1024)
    changed_signature = signature(artifact, changed, None, 1024)
    assert first_signature["manifest"] != changed_signature["manifest"]
