"""Frozen Paired-Scale Conditional Surprise operator."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import Tensor, nn

from .preprocessing import paired_tensors
from .srec_backend import load_srec, srec_statistics


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class P4Calibration:
    canonical_gap_center: float
    canonical_gap_scale: float
    canonical_slope_center: float
    canonical_slope_scale: float
    canonical_score_center: float
    canonical_score_scale: float
    native_slope_center: float
    native_slope_scale: float
    threshold: float

    @classmethod
    def load(cls, path: Path | None = None) -> "P4Calibration":
        path = path or ROOT / "configs/p4_calibration.json"
        return cls(**json.loads(path.read_text(encoding="utf-8")))


class P4Detector(nn.Module):
    def __init__(self, probability_model: nn.Module,
                 calibration: P4Calibration) -> None:
        super().__init__()
        self.probability_model = probability_model
        self.calibration = calibration

    @torch.no_grad()
    def forward(self, canonical_view: Tensor, native_view: Tensor) -> Tensor:
        canonical = srec_statistics(self.probability_model, canonical_view)
        native = srec_statistics(self.probability_model, native_view)
        c = self.calibration
        canonical_score = (
            ((canonical["gap0"] - c.canonical_gap_center) /
             c.canonical_gap_scale).abs()
            + ((canonical["slope_gap01"] - c.canonical_slope_center) /
               c.canonical_slope_scale).abs()
        )
        canonical_response = (
            canonical_score - c.canonical_score_center
        ) / c.canonical_score_scale
        native_response = (
            native["slope_gap01"] - c.native_slope_center
        ) / c.native_slope_scale
        return 0.5 * (canonical_response + native_response)

    @torch.no_grad()
    def score_path(self, path: str | Path, device: torch.device) -> float:
        canonical, native = paired_tensors(path, 256)
        score = self(
            canonical.unsqueeze(0).to(device),
            native.unsqueeze(0).to(device),
        )
        return float(score.item())

    def is_anomalous(self, score: float) -> bool:
        return score >= self.calibration.threshold


def load_p4_detector(device: torch.device | str = "auto") -> P4Detector:
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    model = load_srec(
        device,
        ROOT / "weights/srec_openimages.pth",
        ROOT / "weights/p4_adapted_state.pt",
    )
    return P4Detector(model, P4Calibration.load()).to(device).eval()

