"""Fast mathematical regression tests for FS-FCS."""

from __future__ import annotations

from pathlib import Path

import torch

from ..stein import (
    feasible_barker_rates,
    load_landmarks,
    truncate_log_probability,
)


def test_truncated_pmf_is_normalized_and_closed() -> None:
    logp = torch.full((1, 256, 1, 1), -torch.log(torch.tensor(256.0))).double()
    lower = torch.tensor([[[[10.0]], [[0.0]], [[0.0]]]])
    upper = torch.tensor([[[[20.0]], [[255.0]], [[255.0]]]])
    truncated, invalid, width = truncate_log_probability(logp, lower, upper, 0)
    probability = truncated.exp().reshape(256)
    assert torch.all(probability[:10] == 0)
    assert torch.all(probability[21:] == 0)
    assert torch.isclose(probability.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert int(width.item()) == 11
    assert torch.isclose(invalid, torch.tensor([[[245 / 256]]], dtype=torch.float64)).all()


def test_barker_rates_satisfy_detailed_balance() -> None:
    probability = torch.zeros(256, dtype=torch.float64)
    probability[10:21] = torch.arange(1, 12, dtype=torch.float64)
    probability /= probability.sum()
    left, right = feasible_barker_rates(probability)
    forward = probability[:-1] * right[:-1]
    backward = probability[1:] * left[1:]
    assert torch.allclose(forward, backward, atol=1e-15, rtol=1e-12)
    assert float(left[10]) == 0.0
    assert float(right[20]) == 0.0


def test_released_landmarks_are_tensor_only_and_complete() -> None:
    path = Path(__file__).resolve().parents[1] / "artifacts/fine_scale_landmarks.pt"
    landmarks, metadata = load_landmarks(path)
    assert landmarks.config.landmarks_per_channel == 64
    assert len(landmarks.stages) == 3
    assert all(len(stage.channels) == 3 for stage in landmarks.stages)
    assert metadata["fit_fake_count"] == 0
    assert metadata["path_count"] == 64
