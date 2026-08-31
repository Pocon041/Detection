"""SReC conditional-PMF extraction and guarded spatial indexing."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from methods.fine_scale_fibre_stein.operator import extract_fine_scale_blocks
from methods.fine_scale_fibre_stein.stein import (
    channel_log_probabilities,
    truncate_log_probability,
)


@dataclass(frozen=True)
class ConditionalGroup:
    probability: Tensor
    observed: Tensor
    lower: Tensor
    upper: Tensor
    stage: int
    channel: int
    height: int
    width: int

    @property
    def group(self) -> int:
        return self.stage * 3 + self.channel


@torch.no_grad()
def extract_conditional_groups(
    probability_model: nn.Module,
    image: Tensor,
) -> tuple[tuple[ConditionalGroup, ...], float]:
    """Extract nine complete fine-scale SReC conditional PMF maps."""

    blocks = extract_fine_scale_blocks(probability_model, image)
    groups = []
    maximum_normalization_error = 0.0
    for stage, block in enumerate(blocks):
        height, width = block.target.shape[-2:]
        for channel in range(3):
            log_probability = channel_log_probabilities(
                probability_model.loss_fn,
                block.target,
                block.logits,
                channel,
                32,
            )
            truncated, _, _ = truncate_log_probability(
                log_probability, block.lower, block.upper, channel
            )
            probability = truncated.exp().permute(0, 2, 3, 1).reshape(-1, 256)
            maximum_normalization_error = max(
                maximum_normalization_error,
                float((probability.sum(1) - 1.0).abs().max()),
            )
            groups.append(ConditionalGroup(
                probability=probability.half().cpu(),
                observed=block.target[:, channel].reshape(-1).short().cpu(),
                lower=block.lower[:, channel].reshape(-1).short().cpu(),
                upper=block.upper[:, channel].reshape(-1).short().cpu(),
                stage=stage,
                channel=channel,
                height=height,
                width=width,
            ))
    if len(groups) != 9:
        raise RuntimeError(f"expected nine conditional groups, found {len(groups)}")
    return tuple(groups), maximum_normalization_error


def guarded_checkerboard_indices(
    height: int,
    width: int,
    macroblock_size: int = 16,
    guard_width: int = 2,
) -> tuple[Tensor, Tensor]:
    """Return two disjoint checkerboard sets of macroblock interiors."""

    if (
        height < macroblock_size
        or width < macroblock_size
        or macroblock_size <= 2 * guard_width
        or guard_width < 0
    ):
        raise ValueError((height, width, macroblock_size, guard_width))
    row = torch.arange(height)[:, None].expand(height, width)
    column = torch.arange(width)[None, :].expand(height, width)
    row_inside = row.remainder(macroblock_size)
    column_inside = column.remainder(macroblock_size)
    interior = (
        (row_inside >= guard_width)
        & (row_inside < macroblock_size - guard_width)
        & (column_inside >= guard_width)
        & (column_inside < macroblock_size - guard_width)
    )
    parity = (
        row.div(macroblock_size, rounding_mode="floor")
        + column.div(macroblock_size, rounding_mode="floor")
    ).remainder(2)
    return tuple(
        (interior & parity.eq(fold)).reshape(-1).nonzero().flatten()
        for fold in (0, 1)
    )
