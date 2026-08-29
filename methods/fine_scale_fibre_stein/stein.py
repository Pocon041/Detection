"""Finite-state characteristic Stein features and real-only Nyström support."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch
from torch import Tensor


@dataclass(frozen=True)
class SteinConfig:
    landmarks_per_channel: int = 64
    landmark_positions_per_image: int = 1
    symbol_chunk: int = 32
    position_chunk: int = 256
    nystrom_ridge_fraction: float = 1e-4


@dataclass(frozen=True)
class ChannelLandmarks:
    states: Tensor
    sqrt_probabilities: Tensor
    state_scale_squared: float
    context_scale_squared: float
    inverse_root: Tensor
    gram_condition: float
    ridge: float


@dataclass(frozen=True)
class StageLandmarks:
    channels: tuple[ChannelLandmarks, ChannelLandmarks, ChannelLandmarks]


@dataclass(frozen=True)
class FineScaleLandmarks:
    stages: tuple[StageLandmarks, StageLandmarks, StageLandmarks]
    config: SteinConfig


@dataclass(frozen=True)
class ChannelSummary:
    feature: Tensor
    u_statistic: float
    normalization_error: float
    stationarity_error: float


def deterministic_position_indices(total: int, count: int, identity: str) -> Tensor:
    """Select reproducible, evenly spaced positions with a hashed offset."""

    if total < count or count < 1:
        raise ValueError((total, count))
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], "little") % total
    base = torch.div(
        torch.arange(count, dtype=torch.int64) * total,
        count,
        rounding_mode="floor",
    )
    return (base + offset) % total


def channel_log_probabilities(
    loss_fn, target: Tensor, logits: Tensor, channel: int, symbol_chunk: int = 32
) -> Tensor:
    """Enumerate and normalize the complete 256-symbol conditional PMF."""

    if target.ndim != 4 or target.shape[1] != 3 or logits.ndim != 4:
        raise ValueError((target.shape, logits.shape))
    # The upstream RGB helper performs in-place mean updates on a logits view.
    isolated_logits = logits.clone()
    weights, means, log_scales, _ = loss_fn._extract_non_shared_c(
        channel, 3, isolated_logits, target.unsqueeze(2)
    )
    log_weights = torch.log_softmax(weights, dim=1).unsqueeze(2)
    means = means.unsqueeze(2)
    log_scales = log_scales.unsqueeze(2)
    pieces = []
    for start in range(0, 256, symbol_chunk):
        symbols = torch.arange(
            start,
            min(256, start + symbol_chunk),
            device=target.device,
            dtype=target.dtype,
        ).view(1, 1, -1, 1, 1)
        pieces.append(
            torch.logsumexp(
                log_weights
                + loss_fn.log_cdf(symbols, symbols, means, log_scales),
                dim=1,
            )
        )
    log_probability = torch.cat(pieces, dim=1).double()
    return log_probability - torch.logsumexp(
        log_probability, dim=1, keepdim=True
    )


def truncate_log_probability(
    log_probability: Tensor, lower: Tensor, upper: Tensor, channel: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Restrict one conditional PMF to its exact feasible fibre."""

    if log_probability.ndim != 4 or log_probability.shape[1] != 256:
        raise ValueError(log_probability.shape)
    lo = lower[:, channel].long().clamp(0, 255)
    hi = upper[:, channel].long().clamp(0, 255)
    if (lo > hi).any():
        raise ValueError("empty feasible interval")
    symbols = torch.arange(
        256, device=log_probability.device
    ).view(1, 256, 1, 1)
    valid = (symbols >= lo[:, None]) & (symbols <= hi[:, None])
    log_valid_mass = torch.logsumexp(
        log_probability.masked_fill(~valid, -torch.inf), dim=1, keepdim=True
    )
    truncated = log_probability.masked_fill(~valid, -torch.inf) - log_valid_mass
    invalid_mass = (1.0 - log_valid_mass.exp().squeeze(1)).clamp(0.0, 1.0)
    return truncated, invalid_mass, hi - lo + 1


def feasible_barker_rates(probabilities: Tensor) -> tuple[Tensor, Tensor]:
    """Nearest-neighbour Barker rates that keep hard fibre boundaries closed."""

    p = probabilities.double()
    if p.shape[-1] < 2 or (p < 0).any():
        raise ValueError(p.shape)
    left = torch.zeros_like(p)
    right = torch.zeros_like(p)
    valid = (p[..., :-1] > 0.0) & (p[..., 1:] > 0.0)
    edge_sum = p[..., :-1] + p[..., 1:]
    right[..., :-1] = torch.where(
        valid, p[..., 1:] / edge_sum.clamp_min(1e-300), 0.0
    )
    left[..., 1:] = torch.where(
        valid, p[..., :-1] / edge_sum.clamp_min(1e-300), 0.0
    )
    return left, right


def state_kernel_generator_observed(
    probability: Tensor,
    observed: Tensor,
    landmark_states: Tensor,
    state_scale_squared: float,
) -> Tensor:
    """Evaluate the Barker generator on state-kernel landmarks."""

    p = probability.double()
    y = observed.reshape(-1).long().clamp(0, 255)
    if p.shape != (len(y), 256):
        raise ValueError((p.shape, y.shape))
    left, right = feasible_barker_rates(p)
    index = y[:, None]
    left_rate = left.gather(1, index).squeeze(1)
    right_rate = right.gather(1, index).squeeze(1)
    state = y.double()[:, None]
    landmark = landmark_states.to(p.device).double()[None, :]
    center = torch.exp(-(state - landmark).square() / state_scale_squared)
    lower = torch.exp(
        -((state - 1.0).clamp_min(0.0) - landmark).square()
        / state_scale_squared
    )
    upper = torch.exp(
        -((state + 1.0).clamp_max(255.0) - landmark).square()
        / state_scale_squared
    )
    return left_rate[:, None] * (lower - center) + right_rate[:, None] * (
        upper - center
    )


def context_kernel(sqrt_probability: Tensor, landmarks: ChannelLandmarks) -> Tensor:
    """RBF kernel in the Hellinger geometry of complete conditional PMFs."""

    value = sqrt_probability.double()
    reference = landmarks.sqrt_probabilities.to(value.device).double()
    distance = (
        value.square().sum(1, keepdim=True)
        + reference.square().sum(1)[None, :]
        - 2.0 * value @ reference.T
    ).clamp_min(0.0)
    return torch.exp(-distance / landmarks.context_scale_squared)


def kernel_stationarity_error(
    probabilities: Tensor,
    landmark_states: Tensor,
    state_scale_squared: float,
) -> float:
    """Enumerate all states and verify E_p[L_p k] = 0."""

    p = probabilities.reshape(-1, 256).double()
    left, right = feasible_barker_rates(p)
    state = torch.arange(256, dtype=torch.float64, device=p.device)
    landmark = landmark_states.to(p.device).double()
    kernel = torch.exp(
        -(state[:, None] - landmark[None, :]).square() / state_scale_squared
    )
    lower_delta = torch.zeros_like(kernel)
    upper_delta = torch.zeros_like(kernel)
    lower_delta[1:] = kernel[:-1] - kernel[1:]
    upper_delta[:-1] = kernel[1:] - kernel[:-1]
    generated = left[:, :, None] * lower_delta[None] + right[:, :, None] * (
        upper_delta[None]
    )
    return float((p[:, :, None] * generated).sum(1).abs().max())


def channel_summary(
    log_probability: Tensor,
    observed: Tensor,
    landmarks: ChannelLandmarks,
    config: SteinConfig,
    stationarity_contexts: int = 4,
) -> ChannelSummary:
    """Return one channel's whitened witness and debiased U-statistic."""

    logp = log_probability.permute(0, 2, 3, 1).reshape(-1, 256).double()
    probability = logp.exp()
    y = observed.reshape(-1).long().clamp(0, 255)
    inverse_root = landmarks.inverse_root.to(logp.device).double()
    raw_sum = torch.zeros(
        len(landmarks.states), dtype=torch.float64, device=logp.device
    )
    diagonal_sum = torch.zeros((), dtype=torch.float64, device=logp.device)
    for start in range(0, len(y), config.position_chunk):
        end = min(len(y), start + config.position_chunk)
        current_p = probability[start:end]
        current_y = y[start:end]
        generator = state_kernel_generator_observed(
            current_p,
            current_y,
            landmarks.states,
            landmarks.state_scale_squared,
        )
        joint = generator * context_kernel(current_p.sqrt(), landmarks)
        raw_sum += joint.sum(0)
        diagonal_sum += (joint @ inverse_root).square().sum()
    count = len(y)
    feature = (raw_sum / count) @ inverse_root
    if count < 2:
        raise ValueError("U-statistic requires at least two conditionals")
    u_statistic = (
        count / (count - 1.0) * feature.square().sum()
        - diagonal_sum / (count * (count - 1.0))
    )
    audit_p = probability
    if len(audit_p) > stationarity_contexts:
        index = torch.linspace(
            0, len(audit_p) - 1, stationarity_contexts, device=audit_p.device
        ).round().long()
        audit_p = audit_p[index]
    return ChannelSummary(
        feature=feature.float().cpu(),
        u_statistic=float(u_statistic),
        normalization_error=float((probability.sum(1) - 1.0).abs().max()),
        stationarity_error=kernel_stationarity_error(
            audit_p, landmarks.states, landmarks.state_scale_squared
        ),
    )


def _median_positive(value: Tensor, fallback: float) -> float:
    positive = value[value > 1e-12]
    if not len(positive):
        return fallback
    return max(float(positive.median()), fallback)


def joint_kernel(
    states_a: Tensor,
    sqrt_a: Tensor,
    states_b: Tensor,
    sqrt_b: Tensor,
    state_scale_squared: float,
    context_scale_squared: float,
) -> Tensor:
    state_distance = (
        states_a.double()[:, None] - states_b.double()[None, :]
    ).square()
    context_distance = (
        sqrt_a.double().square().sum(1, keepdim=True)
        + sqrt_b.double().square().sum(1)[None, :]
        - 2.0 * sqrt_a.double() @ sqrt_b.double().T
    ).clamp_min(0.0)
    return torch.exp(
        -state_distance / state_scale_squared
        - context_distance / context_scale_squared
    )


def fit_channel_landmarks(
    states: Tensor,
    sqrt_probabilities: Tensor,
    ridge_fraction: float,
) -> ChannelLandmarks:
    """Fit one real-only Nyström block using median bandwidths."""

    states = states.reshape(-1).long().cpu()
    sqrt_probability = sqrt_probabilities.reshape(len(states), 256).double().cpu()
    if len(states) < 4 or not torch.isfinite(sqrt_probability).all():
        raise ValueError((states.shape, sqrt_probability.shape))
    sqrt_probability /= sqrt_probability.square().sum(
        1, keepdim=True
    ).sqrt().clamp_min(1e-15)
    state_distance = (
        states.double()[:, None] - states.double()[None, :]
    ).square()
    context_distance = (
        2.0 - 2.0 * sqrt_probability @ sqrt_probability.T
    ).clamp_min(0.0)
    state_scale = _median_positive(state_distance, 1.0)
    context_scale = _median_positive(context_distance, 1e-6)
    gram = joint_kernel(
        states,
        sqrt_probability,
        states,
        sqrt_probability,
        state_scale,
        context_scale,
    )
    ridge = float(ridge_fraction * torch.trace(gram) / len(gram))
    regularized = gram + ridge * torch.eye(len(gram), dtype=torch.float64)
    eigenvalue, eigenvector = torch.linalg.eigh(regularized)
    if float(eigenvalue.min()) <= 0:
        raise RuntimeError("non-positive regularized Gram matrix")
    inverse_root = eigenvector @ torch.diag(eigenvalue.rsqrt()) @ eigenvector.T
    return ChannelLandmarks(
        states=states,
        sqrt_probabilities=sqrt_probability.float(),
        state_scale_squared=state_scale,
        context_scale_squared=context_scale,
        inverse_root=inverse_root.float(),
        gram_condition=float(eigenvalue.max() / eigenvalue.min()),
        ridge=ridge,
    )


def save_landmarks(
    landmarks: FineScaleLandmarks,
    path: str | Path,
    metadata: dict | None = None,
) -> None:
    """Save landmarks as tensors and primitives loadable with weights_only=True."""

    payload = {
        "format": "fs-fcs-landmarks-v1",
        "config": landmarks.config.__dict__,
        "metadata": metadata or {},
        "stages": [
            {
                "channels": [
                    {
                        "states": channel.states.cpu(),
                        "sqrt_probabilities": channel.sqrt_probabilities.cpu(),
                        "state_scale_squared": channel.state_scale_squared,
                        "context_scale_squared": channel.context_scale_squared,
                        "inverse_root": channel.inverse_root.cpu(),
                        "gram_condition": channel.gram_condition,
                        "ridge": channel.ridge,
                    }
                    for channel in stage.channels
                ]
            }
            for stage in landmarks.stages
        ],
    }
    torch.save(payload, Path(path))


def load_landmarks(path: str | Path) -> tuple[FineScaleLandmarks, dict]:
    """Load the portable, tensor-only landmark artifact."""

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format") != "fs-fcs-landmarks-v1":
        raise ValueError("unsupported landmark artifact")
    config = SteinConfig(**payload["config"])
    stages = []
    for stage in payload["stages"]:
        channels = []
        for channel in stage["channels"]:
            channels.append(ChannelLandmarks(**channel))
        if len(channels) != 3:
            raise ValueError("expected RGB landmarks")
        stages.append(StageLandmarks(tuple(channels)))
    if len(stages) != 3:
        raise ValueError("expected three sequential stages")
    return FineScaleLandmarks(tuple(stages), config), payload.get("metadata", {})
