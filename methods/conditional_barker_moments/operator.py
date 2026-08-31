"""Separate first- and second-order conditional Barker image scores."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from methods.minimax_neural_barker_frame.frame import (
    MinimaxNeuralBarkerFrame,
    barker_frame_responses,
    gather_observed,
)

from .extraction import extract_conditional_groups, guarded_checkerboard_indices
from .moments import (
    conditional_energy_residual_states,
    debiased_scalar_mean_square,
    debiased_vector_mean_square,
)


@dataclass(frozen=True)
class ConditionalBarkerMomentScores:
    first_order: float
    second_order: float
    first_order_fold_scores: tuple[float, float]
    stationarity_error: float
    energy_centering_error: float
    normalization_error: float
    scored_condition_count: int


@torch.no_grad()
def score_conditional_barker_moments(
    probability_model: nn.Module,
    frame: MinimaxNeuralBarkerFrame,
    group_whitening: Tensor,
    image: Tensor,
    device: torch.device,
    macroblock_size: int = 16,
    guard_width: int = 2,
    context_batch: int = 1024,
) -> ConditionalBarkerMomentScores:
    """Compute both moment orders without fusing their image scores."""

    groups, normalization_error = extract_conditional_groups(
        probability_model, image
    )
    first_fold_totals = [0.0, 0.0]
    second_group_scores = []
    maximum_stationarity = 0.0
    maximum_centering = 0.0
    scored_condition_count = 0
    frame.eval()

    for conditional in groups:
        folds = guarded_checkerboard_indices(
            conditional.height,
            conditional.width,
            macroblock_size,
            guard_width,
        )
        second_parts = []
        for fold, index in enumerate(folds):
            first_parts = []
            fold_second = []
            for start in range(0, len(index), context_batch):
                current = index[start:start + context_batch]
                probability = conditional.probability[current].float().to(device)
                probability /= probability.sum(1, keepdim=True).clamp_min(1e-30)
                response, stationarity = barker_frame_responses(
                    frame,
                    probability,
                    conditional.lower[current].long().to(device),
                    conditional.upper[current].long().to(device),
                    torch.full((len(current),), conditional.stage, device=device),
                    torch.full((len(current),), conditional.channel, device=device),
                )
                whitening = group_whitening[conditional.group].to(
                    response.device, response.dtype
                )
                observed_first = gather_observed(
                    response,
                    conditional.observed[current].long().to(device),
                ) @ whitening.T
                energy_residual, centering_error = (
                    conditional_energy_residual_states(
                        probability, response, whitening
                    )
                )
                observed_second = energy_residual.gather(
                    1,
                    conditional.observed[current].long().to(device)[:, None],
                ).squeeze(1)
                first_parts.append(observed_first.cpu())
                fold_second.append(observed_second.cpu())
                maximum_stationarity = max(
                    maximum_stationarity, float(stationarity)
                )
                maximum_centering = max(
                    maximum_centering, float(centering_error)
                )
            first_fold_totals[fold] += float(
                debiased_vector_mean_square(torch.cat(first_parts))
            )
            second_parts.append(torch.cat(fold_second))
            scored_condition_count += len(index)
        second_group_scores.append(float(
            debiased_scalar_mean_square(torch.cat(second_parts))
        ))

    return ConditionalBarkerMomentScores(
        first_order=sum(first_fold_totals) / 2.0,
        second_order=sum(second_group_scores) / len(second_group_scores),
        first_order_fold_scores=tuple(first_fold_totals),
        stationarity_error=maximum_stationarity,
        energy_centering_error=maximum_centering,
        normalization_error=normalization_error,
        scored_condition_count=scored_condition_count,
    )
