"""Command-line scoring for one or more images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .operator import load_p4_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    detector = load_p4_detector(device)
    for image in args.images:
        try:
            score = detector.score_path(image, device)
            row = {
                "path": str(image.resolve()),
                "score_p4": score,
                "threshold": detector.calibration.threshold,
                "is_anomalous": detector.is_anomalous(score),
                "error": "",
            }
        except Exception as error:
            row = {
                "path": str(image.resolve()),
                "score_p4": None,
                "threshold": detector.calibration.threshold,
                "is_anomalous": None,
                "error": f"{type(error).__name__}: {error}",
            }
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()

