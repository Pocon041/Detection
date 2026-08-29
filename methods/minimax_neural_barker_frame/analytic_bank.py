"""Fixed multi-bandwidth Barker witness bank used as the analytic fallback."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import torch
from torch import Tensor

from methods.fine_scale_fibre_stein.stein import feasible_barker_rates

from .frame import semigroup_responses, stationarity_error


@dataclass(frozen=True)
class BarkerBranch:
    horizon: int
    bandwidth_multiplier: float

    @property
    def name(self) -> str:
        return f"H{self.horizon}_BW{str(self.bandwidth_multiplier).replace('.', 'p')}"


DEFAULT_BRANCHES = tuple(
    BarkerBranch(horizon, bandwidth)
    for horizon in (1, 4) for bandwidth in (0.5, 1.0, 2.0)
)


@dataclass(frozen=True)
class BranchGeometry:
    state_scale_squared: float
    context_scale_squared: float
    inverse_root: Tensor
    ridge: float
    condition: float


@dataclass(frozen=True)
class GroupBank:
    landmark_states: Tensor
    landmark_sqrt_probabilities: Tensor
    geometries: dict[str, BranchGeometry]


@dataclass(frozen=True)
class BarkerBank:
    groups: tuple[GroupBank, ...]
    branches: tuple[BarkerBranch, ...] = DEFAULT_BRANCHES


GROUPS = tuple((stage, channel) for stage in range(3) for channel in range(3))


def _median_positive(value: Tensor, fallback: float) -> float:
    positive = value[value > 1e-12]
    return fallback if not len(positive) else max(float(positive.median()), fallback)


def joint_kernel(states_a: Tensor, sqrt_a: Tensor, states_b: Tensor,
                 sqrt_b: Tensor, state_scale_squared: float,
                 context_scale_squared: float) -> Tensor:
    state_distance = (
        states_a.double()[:, None] - states_b.double()[None]
    ).square()
    context_distance = (
        sqrt_a.double().square().sum(1, keepdim=True)
        + sqrt_b.double().square().sum(1)[None]
        - 2.0 * sqrt_a.double() @ sqrt_b.double().T
    ).clamp_min(0.0)
    return torch.exp(
        -state_distance / state_scale_squared
        - context_distance / context_scale_squared
    )


def fit_group_bank(states: Tensor, sqrt_probabilities: Tensor,
                   branches: tuple[BarkerBranch, ...] = DEFAULT_BRANCHES,
                   ridge_fraction: float = 1e-4) -> GroupBank:
    states = states.reshape(-1).long().cpu()
    sqrtp = sqrt_probabilities.reshape(len(states), 256).double().cpu()
    sqrtp /= sqrtp.square().sum(1, keepdim=True).sqrt().clamp_min(1e-15)
    base_state = _median_positive(
        (states.double()[:, None] - states.double()[None]).square(), 1.0
    )
    base_context = _median_positive(
        (2.0 - 2.0 * sqrtp @ sqrtp.T).clamp_min(0.0), 1e-6
    )
    geometries = {}
    for branch in branches:
        multiplier = branch.bandwidth_multiplier ** 2
        state_scale = base_state * multiplier
        context_scale = base_context * multiplier
        gram = joint_kernel(
            states, sqrtp, states, sqrtp, state_scale, context_scale
        )
        ridge = float(ridge_fraction * torch.trace(gram) / len(gram))
        regularized = gram + ridge * torch.eye(len(gram), dtype=torch.float64)
        eigenvalue, eigenvector = torch.linalg.eigh(regularized)
        if float(eigenvalue.min()) <= 0:
            raise RuntimeError(branch.name)
        inverse_root = eigenvector @ torch.diag(eigenvalue.rsqrt()) @ eigenvector.T
        geometries[branch.name] = BranchGeometry(
            state_scale, context_scale, inverse_root.float(), ridge,
            float(eigenvalue.max() / eigenvalue.min()),
        )
    return GroupBank(states, sqrtp.float(), geometries)


def fit_bank_from_records(records: list[dict], seed: int = 2026083035,
                          ridge_fraction: float = 1e-4) -> BarkerBank:
    """Fit one landmark per real image for each fine stage/channel group."""

    groups = []
    for stage, channel in GROUPS:
        states = []
        probabilities = []
        for record in records:
            tensors = record["tensors"]
            mask = (
                tensors["stage"].long().eq(stage)
                & tensors["channel"].long().eq(channel)
            )
            index = mask.nonzero().flatten()
            if not len(index):
                raise RuntimeError((stage, channel, record["metadata"]["path"]))
            digest = hashlib.sha256(
                f"{seed}|{record['metadata']['path']}|{stage}|{channel}".encode()
            ).digest()
            selected = index[int.from_bytes(digest[:8], "little") % len(index)]
            probability = tensors["probability"][selected].double()
            probability /= probability.sum().clamp_min(1e-300)
            states.append(tensors["observed"][selected].long())
            probabilities.append(probability.sqrt())
        groups.append(fit_group_bank(
            torch.stack(states), torch.stack(probabilities),
            DEFAULT_BRANCHES, ridge_fraction,
        ))
    return BarkerBank(tuple(groups), DEFAULT_BRANCHES)


def state_kernel_values(landmark_states: Tensor, scale: float,
                        device: torch.device) -> Tensor:
    state = torch.arange(256, device=device, dtype=torch.float64)
    landmark = landmark_states.to(device).double()
    return torch.exp(-(state[:, None] - landmark[None]).square() / scale)


def context_kernel(probability: Tensor, bank: GroupBank, scale: float) -> Tensor:
    value = probability.double().sqrt()
    reference = bank.landmark_sqrt_probabilities.to(value.device).double()
    distance = (
        value.square().sum(1, keepdim=True)
        + reference.square().sum(1)[None]
        - 2.0 * value @ reference.T
    ).clamp_min(0.0)
    return torch.exp(-distance / scale)


def observed_semigroup_responses(probability: Tensor, observed: Tensor,
                                 state_kernel: Tensor,
                                 horizons: tuple[int, ...] = (1, 4),
                                 step_size: float = 0.5) -> dict[int, Tensor]:
    """Dual Barker propagation without a batch×256×landmark dense witness."""

    p = probability.double()
    p /= p.sum(1, keepdim=True).clamp_min(1e-300)
    y = observed.long().to(p.device)
    kernel = state_kernel.to(p.device).double()
    left, right = feasible_barker_rates(p)
    mass = torch.zeros_like(p)
    mass.scatter_(1, y[:, None], 1.0)
    base = kernel[y]
    stay = 1.0 - step_size * (left + right)
    output = {}
    for step in range(1, max(horizons) + 1):
        updated = mass * stay
        updated[:, :-1] += step_size * mass[:, 1:] * left[:, 1:]
        updated[:, 1:] += step_size * mass[:, :-1] * right[:, :-1]
        mass = updated
        if step in horizons:
            output[step] = mass @ kernel - base
    return output


def score_group_streaming(probability: Tensor, observed: Tensor, bank: GroupBank,
                          branches: tuple[BarkerBranch, ...] = DEFAULT_BRANCHES,
                          context_batch: int = 1024,
                          stationarity_contexts: int = 4
                          ) -> tuple[dict[str, Tensor], float]:
    """Exact chunked off-diagonal U-statistics for one stage/channel group."""

    p_all = probability.double()
    p_all /= p_all.sum(1, keepdim=True).clamp_min(1e-300)
    y_all = observed.long().to(p_all.device)
    by_bandwidth = {}
    for branch in branches:
        by_bandwidth.setdefault(branch.bandwidth_multiplier, []).append(branch)
    sums = {branch.name: torch.zeros(
        len(bank.landmark_states), dtype=torch.float64, device=p_all.device
    ) for branch in branches}
    diagonals = {branch.name: torch.zeros(
        (), dtype=torch.float64, device=p_all.device
    ) for branch in branches}
    maximum_error = 0.0
    for selected in by_bandwidth.values():
        geometry = bank.geometries[selected[0].name]
        state_kernel = state_kernel_values(
            bank.landmark_states, geometry.state_scale_squared, p_all.device
        )
        horizons = tuple(branch.horizon for branch in selected)
        audit_count = min(stationarity_contexts, len(p_all))
        dense = state_kernel[None].expand(audit_count, -1, -1)
        audited = semigroup_responses(p_all[:audit_count], dense, horizons, 0.5)
        maximum_error = max(
            maximum_error,
            *(float(stationarity_error(p_all[:audit_count], value))
              for value in audited.values()),
        )
        inverse_root = geometry.inverse_root.to(p_all.device).double()
        for start in range(0, len(p_all), context_batch):
            end = min(len(p_all), start + context_batch)
            p = p_all[start:end]
            response = observed_semigroup_responses(
                p, y_all[start:end], state_kernel, horizons
            )
            context = context_kernel(p, bank, geometry.context_scale_squared)
            for branch in selected:
                feature = (response[branch.horizon] * context) @ inverse_root
                sums[branch.name] += feature.sum(0)
                diagonals[branch.name] += feature.square().sum()
    denominator = len(p_all) * (len(p_all) - 1)
    return {
        branch.name: (
            sums[branch.name].square().sum() - diagonals[branch.name]
        ) / denominator
        for branch in branches
    }, maximum_error
