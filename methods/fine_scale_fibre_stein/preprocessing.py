"""Deterministic 256-pixel input protocol used by FS-FCS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import Tensor


def open_rgb(path: str | Path) -> Image.Image:
    """Open one image, apply its EXIF orientation, and return RGB pixels."""

    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def evaluation_tensor(path: str | Path, size: int = 256) -> Tensor:
    """Shortest-side Lanczos resize followed by a centered square crop."""

    image = open_rgb(path)
    width, height = image.size
    scale = size / min(width, height)
    resized = image.resize(
        (max(size, round(width * scale)), max(size, round(height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - size) // 2
    top = (resized.height - size) // 2
    crop = resized.crop((left, top, left + size, top + size))
    array = np.asarray(crop, dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).permute(2, 0, 1)
