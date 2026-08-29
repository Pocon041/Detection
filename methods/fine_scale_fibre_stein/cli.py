"""Score one image with the frozen FS-FCS detector."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .operator import load_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(args.image)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    detector = load_detector(device)
    result = detector.score_path(args.image, device)
    output = asdict(result)
    output.update(
        path=str(args.image.resolve()),
        threshold=detector.threshold,
        is_anomalous=detector.is_anomalous(result),
        device=str(device),
    )
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
