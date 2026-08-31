"""Deployable wrapper for the successful fixed-frame P8 base statistic."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from methods.conditional_barker_moments.moments import (
    debiased_vector_mean_square,
)
from methods.conditional_barker_moments.operator import (
    score_conditional_barker_moments,
)
from methods.fine_scale_fibre_stein.preprocessing import evaluation_tensor
from methods.fine_scale_fibre_stein.srec_backend import load_srec
from methods.minimax_neural_barker_frame.artifact import (
    load_aligned_p7_artifact,
)


@dataclass(frozen=True)
class P8BaseScore:
    score: float
    fold_scores: tuple[float, float]
    stationarity_error: float
    normalization_error: float
    scored_condition_count: int


def score_from_group_folds(value: Tensor) -> tuple[Tensor, Tensor]:
    """Compute the P8 base statistic from materialized group/fold responses.

    Args:
        value: Tensor with shape ``[folds=2, groups, observations, dimension]``.

    Returns:
        The fold-averaged image score and the two fold scores.
    """

    if value.ndim != 4 or value.shape[0] != 2 or value.shape[1] < 1:
        raise ValueError(value.shape)
    folds = []
    for fold in range(2):
        total = torch.zeros((), dtype=torch.float64, device=value.device)
        for group in range(value.shape[1]):
            total += debiased_vector_mean_square(value[fold, group])
        folds.append(total)
    fold_scores = torch.stack(folds)
    return fold_scores.mean(), fold_scores


class P8BaseDetector(nn.Module):
    """Frozen SReC plus aligned Neural Barker Frame and P8 base readout."""

    def __init__(
        self,
        probability_model: nn.Module,
        neural_frame: nn.Module,
        group_whitening: Tensor,
        threshold: float | None = None,
        macroblock_size: int = 16,
        guard_width: int = 2,
        context_batch: int = 1024,
    ) -> None:
        super().__init__()
        self.probability_model = probability_model
        self.neural_frame = neural_frame
        self.register_buffer(
            "group_whitening",
            group_whitening.detach().float().clone(),
        )
        self.threshold = None if threshold is None else float(threshold)
        self.macroblock_size = int(macroblock_size)
        self.guard_width = int(guard_width)
        self.context_batch = int(context_batch)

    @torch.no_grad()
    def forward(self, image: Tensor) -> P8BaseScore:
        result = score_conditional_barker_moments(
            self.probability_model,
            self.neural_frame,
            self.group_whitening,
            image,
            image.device,
            self.macroblock_size,
            self.guard_width,
            self.context_batch,
        )
        return P8BaseScore(
            score=result.first_order,
            fold_scores=result.first_order_fold_scores,
            stationarity_error=result.stationarity_error,
            normalization_error=result.normalization_error,
            scored_condition_count=result.scored_condition_count,
        )

    @torch.no_grad()
    def score_path(self, path: str | Path, device: torch.device) -> P8BaseScore:
        image = evaluation_tensor(path, 256).unsqueeze(0).to(device)
        return self(image)

    def is_anomalous(self, value: float | P8BaseScore) -> bool:
        if self.threshold is None:
            raise RuntimeError("no real-only threshold was configured")
        score = value.score if isinstance(value, P8BaseScore) else float(value)
        return score > self.threshold


def load_detector(
    artifact_path: str | Path,
    device: torch.device | str = "auto",
    threshold: float | None = None,
    context_batch: int = 1024,
) -> P8BaseDetector:
    """Load a strictly gated aligned P7-v2 artifact as the P8 base detector."""

    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    frame, artifact, _ = load_aligned_p7_artifact(artifact_path, device)
    model = load_srec(device)
    detector = P8BaseDetector(
        model,
        frame,
        artifact["group_whitening"],
        threshold,
        context_batch=context_batch,
    )
    detector.requires_grad_(False)
    return detector.to(device).eval()
