"""Formation-aligned local alternatives for the sequential SReC fibre.

SReC factorizes the three coded pixels of every 2x2 block sequentially.  At
each step, the hard feasible interval is exactly the set of current allocations
that leave a valid completion of the block sum.  This module models two local
ways in which that allocation law can change:

1. a shift of its conditional mean; and
2. a change of its conditional detail energy (second moment).

The two raw statistics are centred and orthonormalized in L2(p).  Consequently
they are valid scores of a support-preserving conditional exponential family
and can replace the older PIT-Fourier tangent in the P8 minimax-power objective.
Across SReC's three sequential sub-pixels, the construction defines six
formation-aligned local directions per colour channel.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from methods.minimax_neural_barker_frame.frame import (
    MinimaxBarkerFrameConfig,
    MinimaxNeuralBarkerFrame,
    barker_frame_responses,
)


FORMATION_TANGENT_DIMENSION = 2


@dataclass(frozen=True)
class FormationTrainingConfig:
    epochs: int = 8
    contexts_per_source: int = 4096
    audit_contexts_per_source: int = 1024
    per_source_group_batch: int = 2
    covariance_ridge_fraction: float = 1e-3
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    minimum_weight: float = 0.5
    whitening_weight: float = 0.05
    seed: int = 2026090401


def source_mapping(records: list[dict]) -> tuple[list[str], dict[str, int]]:
    names = sorted({str(record["metadata"]["source"]) for record in records})
    return names, {name: index for index, name in enumerate(names)}


def conditional_formation_tangent_basis(
    probability: Tensor,
    lower: Tensor | None = None,
    upper: Tensor | None = None,
    rank_tolerance: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Return mean/energy score directions on an exact feasible interval.

    For a conditional PMF ``p`` and normalized feasible-state coordinate ``u``,
    the raw functions are ``u`` and ``u**2``.  Weighted centring and QR return
    functions ``h`` satisfying ``E_p[h] = 0`` and ``E_p[h h^T] = I``.

    The span is invariant to any affine reparameterization of the state.  Thus
    using the feasible interval rather than the unknown remaining block sum
    does not change the mean/second-moment tangent space.
    """

    p = probability.double()
    if p.ndim != 2 or p.shape[1] != 256 or (p < 0).any():
        raise ValueError(p.shape)
    p = p / p.sum(1, keepdim=True).clamp_min(1e-30)
    positive = p > 0
    if (
        rank_tolerance >= 0.0
        and int(positive.sum(1).min()) < FORMATION_TANGENT_DIMENSION + 1
    ):
        raise ValueError("formation tangent needs at least three feasible states")

    state = torch.arange(256, dtype=p.dtype, device=p.device)[None, :]
    if lower is None or upper is None:
        lo = torch.where(positive, state, torch.full_like(state, 256.0)).amin(
            1, keepdim=True
        )
        hi = torch.where(positive, state, torch.full_like(state, -1.0)).amax(
            1, keepdim=True
        )
    else:
        if lower.shape != (len(p),) or upper.shape != (len(p),):
            raise ValueError((lower.shape, upper.shape))
        lo = lower.to(device=p.device, dtype=p.dtype)[:, None]
        hi = upper.to(device=p.device, dtype=p.dtype)[:, None]
    width = (hi - lo).clamp_min(1.0)
    coordinate = 2.0 * (state - lo) / width - 1.0
    raw = torch.stack((coordinate, coordinate.square()), dim=2)
    raw = torch.where(positive[:, :, None], raw, torch.zeros_like(raw))
    raw -= (p[:, :, None] * raw).sum(1, keepdim=True)

    # The family has exactly two columns.  An explicit p-weighted
    # Gram--Schmidt step is algebraically identical to a positive-diagonal QR
    # but avoids launching thousands of tiny batched QR decompositions during
    # full-image scoring.
    first = raw[:, :, 0]
    first_scale = (p * first.square()).sum(1).sqrt()
    first_basis = first / first_scale.clamp_min(1e-20)[:, None]
    first_basis = torch.where(
        first_scale[:, None] > 1e-12,
        first_basis,
        torch.zeros_like(first_basis),
    )
    second = raw[:, :, 1]
    projection = (p * first_basis * second).sum(1)
    second_residual = second - projection[:, None] * first_basis
    second_scale = (p * second_residual.square()).sum(1).sqrt()
    second_basis = second_residual / second_scale.clamp_min(1e-20)[:, None]
    second_basis = torch.where(
        second_scale[:, None] > 1e-12,
        second_basis,
        torch.zeros_like(second_basis),
    )
    basis = torch.stack((first_basis, second_basis), dim=2)
    basis = torch.where(
        positive[:, :, None], basis, torch.zeros_like(basis)
    )
    rank = torch.minimum(first_scale, second_scale)
    if rank_tolerance >= 0.0 and float(rank.min()) <= rank_tolerance:
        raise ValueError("rank-deficient formation tangent frame")
    return basis, rank


def formation_context_pool(
    records: list[dict],
    mapping: dict[str, int],
    count_per_source: int,
    seed: int,
) -> dict[str, Tensor]:
    """Select balanced, full-rank real contexts from a cached P8 extraction."""

    fields = ("probability", "lower", "upper", "stage", "channel")
    grouped = {
        source: {field: [] for field in fields} for source in mapping.values()
    }
    for record in records:
        source = mapping[str(record["metadata"]["source"])]
        if str(record["metadata"].get("label", "real")).lower() != "real":
            raise ValueError("formation-tangent fitting cache contains fake data")
        for field in fields:
            grouped[source][field].append(record["tensors"][field])

    selected = {field: [] for field in fields}
    source_ids = []
    for source in sorted(grouped):
        value = {field: torch.cat(grouped[source][field]) for field in fields}
        probability = value["probability"].float()
        candidates = ((probability > 0).sum(1) >= 3).nonzero().flatten()
        valid = []
        for start in range(0, len(candidates), 256):
            current = candidates[start : start + 256]
            _, rank = conditional_formation_tangent_basis(
                probability[current],
                value["lower"][current].long(),
                value["upper"][current].long(),
                rank_tolerance=-1.0,
            )
            valid.append(current[rank.cpu() > 1e-8])
        candidates = torch.cat(valid) if valid else torch.empty(0, dtype=torch.long)
        generator = torch.Generator().manual_seed(seed + source)
        candidates = candidates[
            torch.randperm(len(candidates), generator=generator)
        ]
        if len(candidates) < count_per_source:
            raise RuntimeError((source, len(candidates), count_per_source))
        index = candidates[:count_per_source]
        for field in fields:
            selected[field].append(value[field][index])
        source_ids.append(torch.full((count_per_source,), source))

    output = {field: torch.cat(parts) for field, parts in selected.items()}
    output["source"] = torch.cat(source_ids).long()
    output["group"] = output["stage"].long() * 3 + output["channel"].long()
    probability = output["probability"].float()
    output["probability"] = probability / probability.sum(
        1, keepdim=True
    ).clamp_min(1e-30)
    return output


def balanced_source_group_batches(
    pool: dict[str, Tensor],
    source_count: int,
    group_count: int,
    per_source_group: int,
    generator: torch.Generator,
):
    if per_source_group < 2:
        raise ValueError("groupwise covariance requires at least two contexts")
    grouped = {
        (source, group): (
            (pool["source"] == source) & (pool["group"] == group)
        ).nonzero().flatten()
        for source in range(source_count)
        for group in range(group_count)
    }
    if any(len(index) < per_source_group for index in grouped.values()):
        raise ValueError("insufficient source/group contexts")
    shuffled = {
        key: index[torch.randperm(len(index), generator=generator)]
        for key, index in grouped.items()
    }
    available = min(len(index) for index in shuffled.values())
    for start in range(0, available - per_source_group + 1, per_source_group):
        yield torch.cat([
            shuffled[(source, group)][start : start + per_source_group]
            for source in range(source_count)
            for group in range(group_count)
        ])


def formation_device_batch(
    pool: dict[str, Tensor], index: Tensor, device: torch.device
) -> dict[str, Tensor]:
    return {
        "probability": pool["probability"][index].to(device),
        "lower": pool["lower"][index].long().to(device),
        "upper": pool["upper"][index].long().to(device),
        "stage": pool["stage"][index].long().to(device),
        "channel": pool["channel"][index].long().to(device),
        "source": pool["source"][index].long().to(device),
        "group": pool["group"][index].long().to(device),
    }


def formation_power_statistics(
    probability: Tensor,
    response: Tensor,
    tangent: Tensor,
) -> dict[str, Tensor]:
    p = probability.to(response.dtype)
    h = tangent.to(response.dtype)
    covariance = torch.einsum(
        "bs,bsd,bse->de", p, response, response
    ) / len(p)
    coupling = torch.einsum(
        "bs,bsj,bsd->jd", p, h, response
    ) / len(p)
    return {"covariance": covariance, "coupling": coupling}


def formation_minimax_groupwise_loss(
    probability: Tensor,
    response: Tensor,
    tangent: Tensor,
    sources: Tensor,
    groups: Tensor,
    source_count: int,
    group_count: int = 9,
    covariance_ridge_fraction: float = 1e-3,
    minimum_weight: float = 0.5,
    whitening_weight: float = 0.05,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Match the shared group-whitening geometry used by P8 inference."""

    source_group = []
    for source in range(source_count):
        current = []
        for group in range(group_count):
            selected = sources.long().eq(source) & groups.long().eq(group)
            if int(selected.sum()) < 2:
                raise ValueError(
                    f"insufficient contexts for source/group {source}/{group}"
                )
            current.append(formation_power_statistics(
                probability[selected], response[selected], tangent[selected]
            ))
        source_group.append(current)

    tangent_dimension = tangent.shape[2]
    response_dimension = response.shape[2]
    source_power = [torch.zeros(
        tangent_dimension,
        tangent_dimension,
        dtype=response.dtype,
        device=response.device,
    ) for _ in range(source_count)]
    source_group_minimum = torch.zeros(
        source_count,
        group_count,
        dtype=response.dtype,
        device=response.device,
    )
    whitening_errors = []
    identity = torch.eye(
        response_dimension, dtype=response.dtype, device=response.device
    )
    for group in range(group_count):
        covariance = torch.stack([
            source_group[source][group]["covariance"]
            for source in range(source_count)
        ]).mean(0)
        scale = (torch.trace(covariance) / response_dimension).clamp_min(1e-12)
        regularized = covariance + covariance_ridge_fraction * scale * identity
        precision = torch.linalg.solve(regularized, identity)
        cholesky = torch.linalg.cholesky(regularized)
        for source in range(source_count):
            coupling = source_group[source][group]["coupling"]
            power = coupling @ precision @ coupling.T
            power = 0.5 * (power + power.T)
            source_power[source] = source_power[source] + power
            source_group_minimum[source, group] = torch.linalg.eigvalsh(
                power
            ).clamp_min(0.0).min()
            covariance_source = source_group[source][group]["covariance"]
            left = torch.linalg.solve_triangular(
                cholesky, covariance_source, upper=False
            )
            whitened = torch.linalg.solve_triangular(
                cholesky, left.T, upper=False
            ).T
            whitening_errors.append((whitened - identity).square().mean())

    eigenvalues = [
        torch.linalg.eigvalsh(0.5 * (power + power.T)).clamp_min(0.0)
        for power in source_power
    ]
    log_volume = torch.stack([
        torch.log(eigenvalue + 1e-6).mean()
        for eigenvalue in eigenvalues
    ])
    minimum = torch.stack([value.min() for value in eigenvalues])
    whitening = torch.stack(whitening_errors)
    weakest = minimum.min()
    objective = log_volume.mean() + minimum_weight * torch.log(weakest + 1e-6)
    loss = -objective + whitening_weight * whitening.mean()
    return loss, {
        "objective": objective,
        "source_log_volume": log_volume,
        "source_minimum_eigenvalue": minimum,
        "weakest_eigenvalue": weakest,
        "mean_whitening_error": whitening.mean(),
        "source_group_minimum_eigenvalue": source_group_minimum,
    }


def covariance_inverse_root(
    covariance: Tensor, ridge_fraction: float = 1e-3
) -> tuple[Tensor, dict[str, Tensor]]:
    value = 0.5 * (covariance.double() + covariance.double().T)
    dimension = len(value)
    scale = (torch.trace(value) / dimension).clamp_min(1e-12)
    ridge = ridge_fraction * scale
    eigenvalue, eigenvector = torch.linalg.eigh(
        value + ridge * torch.eye(
            dimension, dtype=value.dtype, device=value.device
        )
    )
    if float(eigenvalue.min()) <= 0.0:
        raise RuntimeError("non-positive response covariance")
    inverse_root = eigenvector @ torch.diag(eigenvalue.rsqrt()) @ eigenvector.T
    whitened = inverse_root @ value @ inverse_root.T
    identity = torch.eye(dimension, dtype=value.dtype, device=value.device)
    return inverse_root, {
        "ridge": ridge,
        "minimum_eigenvalue": eigenvalue.min(),
        "maximum_eigenvalue": eigenvalue.max(),
        "condition": eigenvalue.max() / eigenvalue.min(),
        "whitening_error": (whitened - identity).square().mean(),
    }


def formation_frame_objective(
    model: MinimaxNeuralBarkerFrame,
    batch: dict[str, Tensor],
    source_count: int,
    config: FormationTrainingConfig,
    backward: bool,
):
    tangent, rank = conditional_formation_tangent_basis(
        batch["probability"], batch["lower"], batch["upper"], 1e-10
    )
    response, stationarity = barker_frame_responses(
        model,
        batch["probability"],
        batch["lower"],
        batch["upper"],
        batch["stage"],
        batch["channel"],
    )
    loss, audit = formation_minimax_groupwise_loss(
        batch["probability"],
        response,
        tangent,
        batch["source"],
        batch["group"],
        source_count,
        9,
        config.covariance_ridge_fraction,
        config.minimum_weight,
        config.whitening_weight,
    )
    if backward:
        loss.backward()
    return loss, audit, stationarity, rank.min()


@torch.no_grad()
def evaluate_formation_frame(
    model: MinimaxNeuralBarkerFrame,
    pool: dict[str, Tensor],
    source_count: int,
    device: torch.device,
    config: FormationTrainingConfig,
) -> dict:
    model.eval()
    batch = formation_device_batch(
        pool, torch.arange(len(pool["source"])), device
    )
    loss, audit, stationarity, rank = formation_frame_objective(
        model, batch, source_count, config, False
    )
    return {
        "loss": float(loss),
        "objective": float(audit["objective"]),
        "weakest_eigenvalue": float(audit["weakest_eigenvalue"]),
        "source_minimum_eigenvalue": [
            float(value) for value in audit["source_minimum_eigenvalue"]
        ],
        "source_log_volume": [
            float(value) for value in audit["source_log_volume"]
        ],
        "source_group_minimum_eigenvalue": [
            [float(value) for value in row]
            for row in audit["source_group_minimum_eigenvalue"]
        ],
        "mean_whitening_error": float(audit["mean_whitening_error"]),
        "stationarity_error": float(stationarity),
        "minimum_tangent_rank_diagonal": float(rank),
    }


def train_formation_frame(
    fit_records: list[dict],
    audit_records: list[dict],
    device: torch.device,
    config: FormationTrainingConfig,
):
    """Fit the unchanged P8 witness network against formation tangents only."""

    torch.manual_seed(config.seed)
    frame_config = replace(
        MinimaxBarkerFrameConfig(),
        tangent_dimension=FORMATION_TANGENT_DIMENSION,
    )
    model = MinimaxNeuralBarkerFrame(frame_config).to(device)
    sources, mapping = source_mapping(fit_records)
    train_pool = formation_context_pool(
        fit_records, mapping, config.contexts_per_source, config.seed + 1
    )
    audit_pool = formation_context_pool(
        audit_records,
        mapping,
        config.audit_contexts_per_source,
        config.seed + 2,
    )
    before = evaluate_formation_frame(
        model, audit_pool, len(sources), device, config
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    generator = torch.Generator().manual_seed(config.seed + 3)
    history = []
    progress = tqdm(
        range(config.epochs),
        desc="train formation-aligned P8 frame",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in progress:
        model.train()
        batches = []
        for index in balanced_source_group_batches(
            train_pool,
            len(sources),
            9,
            config.per_source_group_batch,
            generator,
        ):
            optimizer.zero_grad(set_to_none=True)
            batch = formation_device_batch(train_pool, index, device)
            loss, audit, stationarity, rank = formation_frame_objective(
                model, batch, len(sources), config, True
            )
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(loss) or not torch.isfinite(gradient):
                raise FloatingPointError("non-finite formation-frame optimization")
            optimizer.step()
            batches.append(
                {
                    "loss": float(loss.detach()),
                    "objective": float(audit["objective"].detach()),
                    "weakest_eigenvalue": float(
                        audit["weakest_eigenvalue"].detach()
                    ),
                    "whitening_error": float(
                        audit["mean_whitening_error"].detach()
                    ),
                    "stationarity_error": float(stationarity.detach()),
                    "minimum_tangent_rank_diagonal": float(rank.detach()),
                    "gradient_norm": float(gradient),
                }
            )
        if not batches:
            raise RuntimeError("no balanced formation-frame batches")
        summary = {
            "epoch": epoch + 1,
            **{
                key: float(np.mean([item[key] for item in batches]))
                for key in batches[0]
            },
        }
        history.append(summary)
        progress.set_postfix(
            loss=f"{summary['loss']:.4f}",
            weakest=f"{summary['weakest_eigenvalue']:.4g}",
        )
    after = evaluate_formation_frame(
        model, audit_pool, len(sources), device, config
    )
    return model.eval(), sources, before, after, history


@torch.no_grad()
def fit_formation_group_whitening(
    model: MinimaxNeuralBarkerFrame,
    records: list[dict],
    device: torch.device,
    covariance_ridge_fraction: float = 1e-3,
    context_batch: int = 256,
) -> tuple[Tensor, dict]:
    """Fit nine equal-source whitening matrices using real PMFs only."""

    sources, mapping = source_mapping(records)
    fields = ("probability", "lower", "upper", "stage", "channel")
    grouped = {
        (source, group): {field: [] for field in fields}
        for source in range(len(sources))
        for group in range(9)
    }
    for record in records:
        if str(record["metadata"].get("label", "real")).lower() != "real":
            raise ValueError("formation whitening cache contains fake data")
        source = mapping[str(record["metadata"]["source"])]
        tensors = record["tensors"]
        group = tensors["stage"].long() * 3 + tensors["channel"].long()
        for group_index in range(9):
            selected = group.eq(group_index)
            for field in fields:
                grouped[(source, group_index)][field].append(
                    tensors[field][selected]
                )

    dimension = model.config.response_dimension
    source_covariance = torch.zeros(
        len(sources), 9, dimension, dimension, dtype=torch.float64
    )
    source_counts = torch.zeros(len(sources), 9, dtype=torch.int64)
    model.eval()
    for (source, group), values in grouped.items():
        merged = {field: torch.cat(parts) for field, parts in values.items()}
        if len(merged["stage"]) < 2:
            raise ValueError(f"insufficient whitening contexts: {source}/{group}")
        for start in range(0, len(merged["stage"]), context_batch):
            end = min(len(merged["stage"]), start + context_batch)
            probability = merged["probability"][start:end].float().to(device)
            probability /= probability.sum(1, keepdim=True).clamp_min(1e-30)
            response, _ = barker_frame_responses(
                model,
                probability,
                merged["lower"][start:end].long().to(device),
                merged["upper"][start:end].long().to(device),
                merged["stage"][start:end].long().to(device),
                merged["channel"][start:end].long().to(device),
            )
            covariance = torch.einsum(
                "bs,bsd,bse->de",
                probability.double(),
                response.double(),
                response.double(),
            ).cpu()
            source_covariance[source, group] += covariance
            source_counts[source, group] += len(probability)
    source_covariance /= source_counts[:, :, None, None].clamp_min(1)
    pooled = source_covariance.mean(0)
    matrices = []
    group_audit = []
    for group in range(9):
        inverse_root, audit = covariance_inverse_root(
            pooled[group], covariance_ridge_fraction
        )
        matrices.append(inverse_root.float())
        diagonal = torch.diagonal(source_covariance[:, group], dim1=1, dim2=2)
        group_audit.append({
            "group": group,
            "stage": group // 3,
            "channel": group % 3,
            "contexts_per_source": [
                int(value) for value in source_counts[:, group]
            ],
            "source_variance_ratio": [
                float(row.max() / row.min().clamp_min(1e-30))
                for row in diagonal
            ],
            **{key: float(value) for key, value in audit.items()},
        })
    return torch.stack(matrices), {
        "sources": sources,
        "ridge_fraction": covariance_ridge_fraction,
        "groups": group_audit,
        "maximum_condition": max(item["condition"] for item in group_audit),
        "maximum_whitening_error": max(
            item["whitening_error"] for item in group_audit
        ),
    }
