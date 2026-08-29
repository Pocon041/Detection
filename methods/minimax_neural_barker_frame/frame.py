"""Neural witness frames constrained by an exact conditional Barker law."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from methods.fine_scale_fibre_stein.stein import feasible_barker_rates


@dataclass(frozen=True)
class MinimaxBarkerFrameConfig:
    witness_dimension: int = 16
    tangent_dimension: int = 6
    context_dimension: int = 48
    embedding_dimension: int = 6
    coefficient_hidden_dimension: int = 96
    semigroup_step_size: float = 0.5
    horizons: tuple[int, ...] = (1, 4)

    @property
    def state_basis_dimension(self) -> int:
        return 14

    @property
    def response_dimension(self) -> int:
        return self.witness_dimension * len(self.horizons)


def relative_log_probability(probability: Tensor) -> Tensor:
    positive = probability > 0
    logp = torch.where(
        positive,
        probability.clamp_min(1e-30).log(),
        torch.full_like(probability, -30.0),
    )
    maximum = logp.masked_fill(~positive, -torch.inf).amax(1, keepdim=True)
    relative = (logp - maximum).clamp(-20.0, 0.0) / 20.0
    return torch.where(positive, relative, torch.full_like(relative, -1.0))


def conditional_tangent_basis(
    probability: Tensor,
    dimension: int = 6,
    rank_tolerance: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Return a p-orthonormal Fourier frame on midpoint-PIT coordinates."""

    p = probability.double()
    if p.ndim != 2 or p.shape[1] != 256 or dimension < 1 or (p < 0).any():
        raise ValueError((p.shape, dimension))
    p /= p.sum(1, keepdim=True).clamp_min(1e-30)
    if int((p > 0).sum(1).min()) < dimension + 1:
        raise ValueError("insufficient feasible support")
    midpoint = p.cumsum(1) - 0.5 * p
    functions = []
    frequency = 1
    while len(functions) < dimension:
        angle = 2.0 * torch.pi * frequency * midpoint
        functions.extend((torch.sin(angle), torch.cos(angle)))
        frequency += 1
    raw = torch.stack(functions[:dimension], dim=2)
    raw -= (p[:, :, None] * raw).sum(1, keepdim=True)
    orthogonal, triangular = torch.linalg.qr(
        p.sqrt()[:, :, None] * raw, mode="reduced"
    )
    rank = torch.diagonal(triangular, dim1=1, dim2=2).abs().min(1).values
    if float(rank.min()) <= rank_tolerance:
        raise ValueError("rank-deficient conditional tangent frame")
    basis = torch.where(
        p[:, :, None] > 0,
        orthogonal / p.sqrt().clamp_min(1e-20)[:, :, None],
        torch.zeros_like(orthogonal),
    )
    return basis, rank


def analytic_state_basis(
    probability: Tensor, lower: Tensor, upper: Tensor
) -> Tensor:
    p = probability
    batch, symbols = p.shape
    if symbols != 256 or lower.shape != (batch,) or upper.shape != (batch,):
        raise ValueError((p.shape, lower.shape, upper.shape))
    state = torch.arange(256, device=p.device, dtype=p.dtype)[None]
    lo = lower.to(p.dtype)[:, None]
    hi = upper.to(p.dtype)[:, None]
    width = (hi - lo).clamp_min(1.0)
    fibre = 2.0 * ((state - lo) / width).clamp(0.0, 1.0) - 1.0
    midpoint = p.cumsum(1) - 0.5 * p
    values = [
        fibre,
        fibre.square(),
        fibre.pow(3),
        p.sqrt(),
        relative_log_probability(p),
        midpoint,
    ]
    for frequency in range(1, 5):
        angle = torch.pi * frequency * fibre
        values.extend((torch.sin(angle), torch.cos(angle)))
    raw = torch.stack(values, dim=2)
    centered = raw - (p[:, :, None] * raw).sum(1, keepdim=True)
    scale = (p[:, :, None] * centered.square()).sum(
        1, keepdim=True
    ).sqrt().clamp_min(1e-4)
    return torch.where(
        p[:, :, None] > 0, centered / scale, torch.zeros_like(centered)
    )


class MinimaxNeuralBarkerFrame(nn.Module):
    """Generate context-conditioned witnesses without observed-value leakage."""

    def __init__(
        self, config: MinimaxBarkerFrameConfig = MinimaxBarkerFrameConfig()
    ) -> None:
        super().__init__()
        self.config = config
        self.pmf_encoder = nn.Sequential(
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),
            nn.Linear(3 * 16, 96),
            nn.GELU(),
            nn.Linear(96, config.context_dimension),
            nn.LayerNorm(config.context_dimension),
            nn.GELU(),
        )
        self.stage_embedding = nn.Embedding(3, config.embedding_dimension)
        self.channel_embedding = nn.Embedding(3, config.embedding_dimension)
        context = config.context_dimension + 2 * config.embedding_dimension
        self.coefficient_network = nn.Sequential(
            nn.Linear(context, config.coefficient_hidden_dimension),
            nn.GELU(),
            nn.Linear(
                config.coefficient_hidden_dimension,
                config.witness_dimension * config.state_basis_dimension,
            ),
            nn.Tanh(),
        )

    def forward_all_states(
        self,
        probability: Tensor,
        lower: Tensor,
        upper: Tensor,
        stage: Tensor,
        channel: Tensor,
    ) -> Tensor:
        p = probability
        if p.ndim != 2 or p.shape[1] != 256 or (p < 0).any():
            raise ValueError(p.shape)
        p = p / p.sum(1, keepdim=True).clamp_min(1e-30)
        encoded = self.pmf_encoder(torch.stack(
            (p.sqrt(), relative_log_probability(p), (p > 0).to(p.dtype)),
            dim=1,
        ))
        context = torch.cat((
            encoded,
            self.stage_embedding(stage.long()),
            self.channel_embedding(channel.long()),
        ), dim=1)
        coefficient = self.coefficient_network(context).reshape(
            len(p), self.config.witness_dimension,
            self.config.state_basis_dimension,
        )
        basis = analytic_state_basis(p, lower, upper)
        witness = torch.einsum("bsr,bkr->bsk", basis, coefficient)
        return torch.tanh(witness / self.config.state_basis_dimension ** 0.5)


def apply_barker_generator(probability: Tensor, values: Tensor) -> Tensor:
    if probability.shape != values.shape[:2]:
        raise ValueError((probability.shape, values.shape))
    left, right = feasible_barker_rates(probability)
    lower_delta = torch.zeros_like(values)
    upper_delta = torch.zeros_like(values)
    lower_delta[:, 1:] = values[:, :-1] - values[:, 1:]
    upper_delta[:, :-1] = values[:, 1:] - values[:, :-1]
    return left[:, :, None] * lower_delta + right[:, :, None] * upper_delta


def semigroup_responses(
    probability: Tensor,
    values: Tensor,
    horizons: tuple[int, ...],
    step_size: float = 0.5,
) -> dict[int, Tensor]:
    requested = tuple(sorted(set(int(value) for value in horizons)))
    if not requested or requested[0] < 1 or not 0.0 < step_size <= 0.5:
        raise ValueError((requested, step_size))
    current = values
    output = {}
    for step in range(1, requested[-1] + 1):
        current = current + step_size * apply_barker_generator(
            probability, current
        )
        if step in requested:
            output[step] = current - values
    return output


def stationarity_error(probability: Tensor, response: Tensor) -> Tensor:
    return (probability.double()[:, :, None] * response).sum(1).abs().max()


def gather_observed(values: Tensor, observed: Tensor) -> Tensor:
    return values[
        torch.arange(len(values), device=values.device), observed.long()
    ]


def barker_frame_responses(
    model: MinimaxNeuralBarkerFrame,
    probability: Tensor,
    lower: Tensor,
    upper: Tensor,
    stage: Tensor,
    channel: Tensor,
) -> tuple[Tensor, Tensor]:
    witness = model.forward_all_states(
        probability, lower, upper, stage, channel
    )
    response = semigroup_responses(
        probability, witness, model.config.horizons,
        model.config.semigroup_step_size,
    )
    return (
        torch.cat([response[h] for h in model.config.horizons], dim=2),
        max(stationarity_error(probability, response[h])
            for h in model.config.horizons),
    )


def frame_power_statistics(
    probability: Tensor,
    response: Tensor,
    tangent: Tensor,
    covariance_ridge_fraction: float = 1e-3,
    power_floor: float = 1e-6,
) -> dict[str, Tensor]:
    p = probability.to(response.dtype)
    h = tangent.to(response.dtype)
    covariance = torch.einsum(
        "bs,bsd,bse->de", p, response, response
    ) / len(p)
    coupling = torch.einsum(
        "bs,bsj,bsd->jd", p, h, response
    ) / len(p)
    dimension = covariance.shape[0]
    scale = (torch.trace(covariance) / dimension).clamp_min(1e-12)
    regularized = covariance + covariance_ridge_fraction * scale * torch.eye(
        dimension, dtype=response.dtype, device=response.device
    )
    power = coupling @ torch.linalg.solve(regularized, coupling.T)
    power = 0.5 * (power + power.T)
    eigenvalue = torch.linalg.eigvalsh(power).clamp_min(0.0)
    diagonal = torch.diagonal(covariance).clamp_min(1e-12)
    correlation = covariance / torch.sqrt(diagonal[:, None] * diagonal[None])
    identity = torch.eye(dimension, dtype=response.dtype, device=response.device)
    return {
        "eigenvalues": eigenvalue,
        "minimum_eigenvalue": eigenvalue.min(),
        "log_volume": torch.log(eigenvalue + power_floor).mean(),
        "whitening_error": (correlation - identity).square().mean(),
    }


def minimax_frame_loss(
    probability: Tensor,
    response: Tensor,
    tangent: Tensor,
    sources: Tensor,
    source_count: int,
    minimum_weight: float = 0.5,
    whitening_weight: float = 0.05,
) -> tuple[Tensor, dict[str, Tensor]]:
    statistics = []
    for source in range(source_count):
        selected = sources.long().eq(source)
        if int(selected.sum()) < 2:
            raise ValueError(f"insufficient contexts for source {source}")
        statistics.append(frame_power_statistics(
            probability[selected], response[selected], tangent[selected]
        ))
    log_volume = torch.stack([value["log_volume"] for value in statistics])
    minimum = torch.stack([
        value["minimum_eigenvalue"] for value in statistics
    ])
    whitening = torch.stack([
        value["whitening_error"] for value in statistics
    ])
    weakest = minimum.min()
    objective = log_volume.mean() + minimum_weight * torch.log(weakest + 1e-6)
    loss = -objective + whitening_weight * whitening.mean()
    return loss, {
        "objective": objective,
        "source_log_volume": log_volume,
        "source_minimum_eigenvalue": minimum,
        "weakest_eigenvalue": weakest,
        "mean_whitening_error": whitening.mean(),
    }
