"""Deterministic canonical and native views used by p4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import Tensor


def open_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def canonical_tensor(path: str | Path, size: int = 256) -> Tensor:
    """Lanczos shortest-side resize followed by a centered square crop."""

    image = open_rgb(path)
    width, height = image.size
    scale = size / min(width, height)
    resized = image.resize(
        (max(size, round(width * scale)), max(size, round(height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - size) // 2
    top = (resized.height - size) // 2
    array = np.asarray(
        resized.crop((left, top, left + size, top + size)), dtype=np.float32
    ) / 255.0
    return torch.from_numpy(array.copy()).permute(2, 0, 1)


def native_tensor(path: str | Path, size: int = 256) -> Tensor:
    """Centered native-pixel crop with no resizing."""

    image = open_rgb(path)
    original = image.size
    if image.width < size or image.height < size:
        raise ValueError(
            f"image smaller than native patch {size}: {path} {original}"
        )
    left = (image.width - size) // 2
    top = (image.height - size) // 2
    array = np.asarray(
        image.crop((left, top, left + size, top + size)), dtype=np.float32
    ) / 255.0
    return torch.from_numpy(array.copy()).permute(2, 0, 1)


def paired_tensors(path: str | Path, size: int = 256) -> tuple[Tensor, Tensor]:
    return canonical_tensor(path, size), native_tensor(path, size)

