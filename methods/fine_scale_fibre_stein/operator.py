"""Frozen Fine-Scale Feasible-Fibre Characteristic Stein detector."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import torch
from torch import Tensor, nn

from .preprocessing import evaluation_tensor
from .srec_backend import REPOSITORY_ROOT, load_srec
from .stein import (
    FineScaleLandmarks,
    channel_log_probabilities,
    channel_summary,
    load_landmarks,
    truncate_log_probability,
)


METHOD_ROOT = Path(__file__).resolve().parent
FINE_SCALE = 2


@dataclass(frozen=True)
class FibreBlock:
    target: Tensor
    logits: Tensor
    lower: Tensor
    upper: Tensor


@dataclass(frozen=True)
class FineScaleScore:
    score: float
    stage_u_statistics: tuple[float, float, float]
    normalization_error: float
    stationarity_error: float
    invalid_mass_mean: float
    invalid_mass_maximum: float
    feasible_width_mean: float
    feasible_width_minimum: int


def extract_fine_scale_blocks(model: nn.Module, image: Tensor) -> tuple[FibreBlock, ...]:
    """Extract SReC's three exact 128-to-256 sequential conditionals."""

    if image.ndim != 4 or image.shape[1:] != (3, 256, 256):
        raise ValueError(image.shape)
    output: dict[int, FibreBlock] = {}
    bits = model(image * 255.0)
    for target, probability, _ in bits.probs:
        if probability is None:
            continue
        match = re.search(r"/(\d+)_(\d+)$", probability.name)
        if not match or int(match.group(1)) != FINE_SCALE:
            continue
        stage = int(match.group(2))
        output[stage] = FibreBlock(
            target=target.float(),
            logits=probability.probs.float(),
            lower=probability.lower.float(),
            upper=probability.upper.float(),
        )
    if set(output) != {0, 1, 2}:
        raise RuntimeError(f"incomplete fine-scale blocks: {sorted(output)}")
    return tuple(output[stage] for stage in range(3))


@torch.no_grad()
def score_blocks(
    model: nn.Module,
    blocks: tuple[FibreBlock, ...],
    landmarks: FineScaleLandmarks,
) -> FineScaleScore:
    """Compute the image-level debiased characteristic Stein score."""

    if len(blocks) != 3 or len(landmarks.stages) != 3:
        raise ValueError((len(blocks), len(landmarks.stages)))
    stage_u = []
    normalization_errors = []
    stationarity_errors = []
    invalid_masses = []
    widths = []
    for stage, (block, stage_landmarks) in enumerate(
        zip(blocks, landmarks.stages)
    ):
        channel_u = []
        for channel in range(3):
            logp = channel_log_probabilities(
                model.loss_fn,
                block.target,
                block.logits,
                channel,
                landmarks.config.symbol_chunk,
            )
            truncated, invalid_mass, width = truncate_log_probability(
                logp, block.lower, block.upper, channel
            )
            observed = block.target[:, channel].long()
            lo = block.lower[:, channel].long()
            hi = block.upper[:, channel].long()
            if ((observed < lo) | (observed > hi)).any():
                raise RuntimeError(f"observed state outside stage {stage} fibre")
            summary = channel_summary(
                truncated,
                block.target[:, channel],
                stage_landmarks.channels[channel],
                landmarks.config,
            )
            channel_u.append(summary.u_statistic)
            normalization_errors.append(summary.normalization_error)
            stationarity_errors.append(summary.stationarity_error)
            invalid_masses.append(invalid_mass.reshape(-1).cpu())
            widths.append(width.reshape(-1).cpu())
        stage_u.append(float(sum(channel_u)))
    invalid = torch.cat(invalid_masses).double()
    width = torch.cat(widths).double()
    return FineScaleScore(
        score=float(sum(stage_u)),
        stage_u_statistics=tuple(stage_u),
        normalization_error=max(normalization_errors),
        stationarity_error=max(stationarity_errors),
        invalid_mass_mean=float(invalid.mean()),
        invalid_mass_maximum=float(invalid.max()),
        feasible_width_mean=float(width.mean()),
        feasible_width_minimum=int(width.min()),
    )


class FineScaleFibreDetector(nn.Module):
    """One-class, real-calibrated FS-FCS detector."""

    def __init__(
        self,
        probability_model: nn.Module,
        landmarks: FineScaleLandmarks,
        threshold: float,
    ) -> None:
        super().__init__()
        self.probability_model = probability_model
        self.landmarks = landmarks
        self.threshold = float(threshold)

    @torch.no_grad()
    def forward(self, image: Tensor) -> FineScaleScore:
        return score_blocks(
            self.probability_model,
            extract_fine_scale_blocks(self.probability_model, image),
            self.landmarks,
        )

    @torch.no_grad()
    def score_path(self, path: str | Path, device: torch.device) -> FineScaleScore:
        image = evaluation_tensor(path, 256).unsqueeze(0).to(device)
        return self(image)

    def is_anomalous(self, score: float | FineScaleScore) -> bool:
        value = score.score if isinstance(score, FineScaleScore) else float(score)
        return value >= self.threshold


def load_detector(device: torch.device | str = "auto") -> FineScaleFibreDetector:
    """Load the bundled probability model, landmarks, and frozen real threshold."""

    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    config_path = METHOD_ROOT / "configs/fine_scale_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    landmarks, _ = load_landmarks(
        METHOD_ROOT / config["artifacts"]["landmarks"]
    )
    model = load_srec(
        device,
        REPOSITORY_ROOT / config["artifacts"]["srec_base_weights"],
        REPOSITORY_ROOT / config["artifacts"]["srec_real_adapted_weights"],
    )
    return FineScaleFibreDetector(
        model, landmarks, config["real_calibration"]["threshold"]
    ).to(device).eval()
