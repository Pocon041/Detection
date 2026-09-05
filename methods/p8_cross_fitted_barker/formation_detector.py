"""Load and deploy a frozen Formation-Tangent P8 artifact."""

from __future__ import annotations

from pathlib import Path

import torch

from methods.fine_scale_fibre_stein.srec_backend import load_srec
from methods.minimax_neural_barker_frame.frame import (
    MinimaxBarkerFrameConfig,
    MinimaxNeuralBarkerFrame,
)

from .detector import P8BaseDetector


FORMATION_ARTIFACT_FORMAT = "p8-formation-tangent-full-v1"


def load_formation_frame_artifact(
    path: str | Path,
    device: torch.device | str,
) -> tuple[MinimaxNeuralBarkerFrame, torch.Tensor, dict]:
    device = torch.device(device)
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact.get("format") != FORMATION_ARTIFACT_FORMAT:
        raise ValueError(f"unexpected formation artifact: {artifact.get('format')}")
    if int(artifact.get("fit_fake_count", -1)) != 0:
        raise ValueError("formation artifact did not pass the fake-free gate")
    if int(artifact.get("fake_rows_read_before_freeze", -1)) != 0:
        raise ValueError("formation artifact read fake rows before freeze")
    config = dict(artifact["config"])
    if isinstance(config.get("horizons"), list):
        config["horizons"] = tuple(config["horizons"])
    frame_config = MinimaxBarkerFrameConfig(**config)
    if frame_config.tangent_dimension != 2:
        raise ValueError("artifact is not the two-direction formation family")
    frame = MinimaxNeuralBarkerFrame(frame_config).to(device)
    frame.load_state_dict(artifact["model"])
    frame.requires_grad_(False)
    frame.eval()
    whitening = artifact["group_whitening"].float().to(device)
    expected = (9, frame_config.response_dimension, frame_config.response_dimension)
    if whitening.shape != expected or not torch.isfinite(whitening).all():
        raise ValueError((whitening.shape, expected))
    return frame, whitening, artifact


def load_formation_detector(
    artifact_path: str | Path,
    device: torch.device | str = "auto",
    threshold: float | None = None,
    context_batch: int = 1024,
) -> P8BaseDetector:
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    frame, whitening, _ = load_formation_frame_artifact(
        artifact_path, device
    )
    probability_model = load_srec(device)
    detector = P8BaseDetector(
        probability_model,
        frame,
        whitening,
        threshold=threshold,
        context_batch=context_batch,
    )
    detector.requires_grad_(False)
    return detector.to(device).eval()
