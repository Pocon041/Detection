"""Full-map analytic and neural Barker image operator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from methods.fine_scale_fibre_stein.operator import (
    FibreBlock,
    extract_fine_scale_blocks,
    score_blocks as score_fine_blocks,
)
from methods.fine_scale_fibre_stein.preprocessing import evaluation_tensor
from methods.fine_scale_fibre_stein.stein import (
    FineScaleLandmarks,
    channel_log_probabilities,
    truncate_log_probability,
)

from .analytic_bank import BarkerBank, DEFAULT_BRANCHES, score_group_streaming
from .frame import (
    MinimaxNeuralBarkerFrame,
    barker_frame_responses,
    gather_observed,
)


GROUPS = tuple((stage, channel) for stage in range(3) for channel in range(3))


@dataclass(frozen=True)
class P7ImageScore:
    fine_scale_score: float
    analytic_branch_scores: dict[str, float]
    neural_u_statistic: float
    stationarity_error: float
    normalization_error: float
    conditional_count: int


@torch.no_grad()
def neural_group_u(
    model: MinimaxNeuralBarkerFrame,
    probability: Tensor,
    observed: Tensor,
    lower: Tensor,
    upper: Tensor,
    stage: int,
    channel: int,
    context_batch: int,
) -> tuple[Tensor, float]:
    feature_sum = torch.zeros(
        model.config.response_dimension,
        dtype=torch.float64,
        device=probability.device,
    )
    diagonal_sum = torch.zeros((), dtype=torch.float64, device=probability.device)
    maximum_error = 0.0
    for start in range(0, len(observed), context_batch):
        end = min(len(observed), start + context_batch)
        p = probability[start:end].float()
        p /= p.sum(1, keepdim=True).clamp_min(1e-30)
        response, error = barker_frame_responses(
            model,
            p,
            lower[start:end],
            upper[start:end],
            torch.full((len(p),), stage, device=p.device),
            torch.full((len(p),), channel, device=p.device),
        )
        value = gather_observed(response, observed[start:end])
        feature_sum += value.sum(0)
        diagonal_sum += value.square().sum()
        maximum_error = max(maximum_error, float(error))
    count = len(observed)
    return (
        (feature_sum.square().sum() - diagonal_sum) / (count * (count - 1)),
        maximum_error,
    )


@torch.no_grad()
def score_blocks(
    probability_model: nn.Module,
    blocks: tuple[FibreBlock, ...],
    fine_landmarks: FineScaleLandmarks,
    analytic_bank: BarkerBank,
    neural_frame: MinimaxNeuralBarkerFrame,
    context_batch: int = 1024,
) -> P7ImageScore:
    fine = score_fine_blocks(probability_model, blocks, fine_landmarks)
    branches = {
        branch.name: torch.zeros(
            (), dtype=torch.float64, device=blocks[0].target.device
        ) for branch in DEFAULT_BRANCHES
    }
    neural_total = torch.zeros(
        (), dtype=torch.float64, device=blocks[0].target.device
    )
    stationarity = fine.stationarity_error
    conditional_count = 0
    for group_index, (stage, channel) in enumerate(GROUPS):
        block = blocks[stage]
        logp = channel_log_probabilities(
            probability_model.loss_fn,
            block.target,
            block.logits,
            channel,
            32,
        )
        truncated, _, _ = truncate_log_probability(
            logp, block.lower, block.upper, channel
        )
        probability = truncated.exp().permute(0, 2, 3, 1).reshape(-1, 256)
        observed = block.target[:, channel].reshape(-1).long()
        lower = block.lower[:, channel].reshape(-1).long()
        upper = block.upper[:, channel].reshape(-1).long()
        branch_score, analytic_error = score_group_streaming(
            probability,
            observed,
            analytic_bank.groups[group_index],
            analytic_bank.branches,
            context_batch,
        )
        neural_score, neural_error = neural_group_u(
            neural_frame,
            probability,
            observed,
            lower,
            upper,
            stage,
            channel,
            context_batch,
        )
        for name, value in branch_score.items():
            branches[name] += value
        neural_total += neural_score
        stationarity = max(stationarity, analytic_error, neural_error)
        conditional_count += len(observed)
    return P7ImageScore(
        fine_scale_score=fine.score,
        analytic_branch_scores={name: float(value) for name, value in branches.items()},
        neural_u_statistic=float(neural_total),
        stationarity_error=stationarity,
        normalization_error=fine.normalization_error,
        conditional_count=conditional_count,
    )


class P7Detector(nn.Module):
    """Frozen probability model plus learned and analytic Barker witnesses."""

    def __init__(self, probability_model: nn.Module,
                 fine_landmarks: FineScaleLandmarks,
                 analytic_bank: BarkerBank,
                 neural_frame: MinimaxNeuralBarkerFrame,
                 context_batch: int = 1024) -> None:
        super().__init__()
        self.probability_model = probability_model
        self.fine_landmarks = fine_landmarks
        self.analytic_bank = analytic_bank
        self.neural_frame = neural_frame
        self.context_batch = context_batch

    @torch.no_grad()
    def forward(self, image: Tensor) -> P7ImageScore:
        blocks = extract_fine_scale_blocks(self.probability_model, image)
        return score_blocks(
            self.probability_model,
            blocks,
            self.fine_landmarks,
            self.analytic_bank,
            self.neural_frame,
            self.context_batch,
        )

    @torch.no_grad()
    def score_path(self, path: str | Path, device: torch.device) -> P7ImageScore:
        return self(evaluation_tensor(path, 256).unsqueeze(0).to(device))
