"""End-to-end regression test against the released visualization samples."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..operator import load_detector


def main() -> None:
    method_root = Path(__file__).resolve().parents[1]
    metadata = json.loads(
        (method_root / "visualizations/metadata.json").read_text(encoding="utf-8")
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = load_detector(device)
    output = {}
    for name in ("fake", "real"):
        image = method_root / "visualizations" / name / "03_canonical_256.png"
        result = detector.score_path(image, device)
        expected = float(metadata["samples"][name]["score"])
        if not np.isclose(result.score, expected, rtol=1e-5, atol=1e-13):
            raise RuntimeError(
                f"{name} score mismatch: actual={result.score}, expected={expected}"
            )
        output[name] = {
            "score": result.score,
            "expected": expected,
            "is_anomalous": detector.is_anomalous(result),
        }
    if not np.isclose(
        detector.threshold, metadata["fine_scale_threshold"], rtol=0.0, atol=0.0
    ):
        raise RuntimeError("threshold mismatch")
    print(json.dumps({"device": str(device), "samples": output}, indent=2))


if __name__ == "__main__":
    main()
