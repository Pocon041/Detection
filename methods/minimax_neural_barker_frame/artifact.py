"""Strict loading for deployable aligned P7-v2 artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .frame import MinimaxBarkerFrameConfig, MinimaxNeuralBarkerFrame


ALIGNED_P7_FORMAT = "aligned-groupwise-whitened-p7-v2"


def load_aligned_p7_artifact(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[MinimaxNeuralBarkerFrame, dict, dict]:
    """Load only an artifact whose embedded real-only gate is verifiable."""

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != ALIGNED_P7_FORMAT:
        raise ValueError("unsupported aligned P7 artifact")
    if payload.get("gate_status") != "REAL_ONLY_GATE_PASSED":
        raise RuntimeError("artifact did not pass the real-only gate")
    if int(payload.get("fit_fake_count", -1)) != 0:
        raise RuntimeError("artifact is not fake-free")
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict):
        raise RuntimeError("missing embedded gate protocol")
    digest = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    if digest != payload.get("protocol_digest"):
        raise RuntimeError("artifact protocol digest mismatch")
    if protocol.get("status") != "REAL_ONLY_GATE_PASSED":
        raise RuntimeError("embedded protocol gate failed")
    if int(protocol.get("fit_fake_count", -1)) != 0:
        raise RuntimeError("embedded protocol is not fake-free")

    config = MinimaxBarkerFrameConfig(**payload["config"])
    model = MinimaxNeuralBarkerFrame(config).to(device)
    model.load_state_dict(payload["model"])
    whitening = payload["group_whitening"]
    expected = (9, config.response_dimension, config.response_dimension)
    if tuple(whitening.shape) != expected or not torch.isfinite(whitening).all():
        raise RuntimeError("invalid group whitening")
    return model.eval(), payload, protocol
