"""Real-only minimax-power training utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from .frame import (
    MinimaxBarkerFrameConfig,
    MinimaxNeuralBarkerFrame,
    barker_frame_responses,
    conditional_tangent_basis,
    minimax_frame_loss,
)


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 8
    contexts_per_source: int = 4096
    audit_contexts_per_source: int = 1024
    per_source_batch: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    minimum_weight: float = 0.5
    whitening_weight: float = 0.05
    seed: int = 2026083031


def source_mapping(records: list[dict]) -> tuple[list[str], dict[str, int]]:
    names = sorted({str(record["metadata"]["source"]) for record in records})
    return names, {name: index for index, name in enumerate(names)}


def context_pool(records: list[dict], mapping: dict[str, int],
                 tangent_dimension: int, count_per_source: int,
                 seed: int) -> dict[str, Tensor]:
    fields = ("probability", "lower", "upper", "stage", "channel")
    grouped = {
        source: {field: [] for field in fields} for source in mapping.values()
    }
    for record in records:
        source = mapping[str(record["metadata"]["source"])]
        for field in fields:
            grouped[source][field].append(record["tensors"][field])
    selected = {field: [] for field in fields}
    source_ids = []
    for source in sorted(grouped):
        value = {field: torch.cat(grouped[source][field]) for field in fields}
        probability = value["probability"].float()
        support_valid = (probability > 0).sum(1) >= tangent_dimension + 1
        index = support_valid.nonzero().flatten()
        rank_valid = []
        for start in range(0, len(index), 256):
            current = index[start:start + 256]
            _, rank = conditional_tangent_basis(
                probability[current], tangent_dimension, rank_tolerance=-1.0
            )
            rank_valid.append(current[rank.cpu() > 1e-8])
        index = torch.cat(rank_valid)
        generator = torch.Generator().manual_seed(seed + source)
        index = index[torch.randperm(len(index), generator=generator)]
        if len(index) < count_per_source:
            raise RuntimeError((source, len(index), count_per_source))
        index = index[:count_per_source]
        for field in fields:
            selected[field].append(value[field][index])
        source_ids.append(torch.full((count_per_source,), source))
    output = {field: torch.cat(values) for field, values in selected.items()}
    output["source"] = torch.cat(source_ids).long()
    probability = output["probability"].float()
    output["probability"] = probability / probability.sum(
        1, keepdim=True
    ).clamp_min(1e-30)
    return output


def balanced_batches(pool: dict[str, Tensor], source_count: int,
                     per_source: int, generator: torch.Generator):
    grouped = {
        source: (pool["source"] == source).nonzero().flatten()
        for source in range(source_count)
    }
    shuffled = {
        source: index[torch.randperm(len(index), generator=generator)]
        for source, index in grouped.items()
    }
    available = min(len(index) for index in shuffled.values())
    for start in range(0, available - per_source + 1, per_source):
        yield torch.cat([
            shuffled[source][start:start + per_source]
            for source in range(source_count)
        ])


def device_batch(pool: dict[str, Tensor], index: Tensor, device: torch.device):
    return {
        "probability": pool["probability"][index].to(device),
        "lower": pool["lower"][index].long().to(device),
        "upper": pool["upper"][index].long().to(device),
        "stage": pool["stage"][index].long().to(device),
        "channel": pool["channel"][index].long().to(device),
        "source": pool["source"][index].long().to(device),
    }


def frame_objective(model, batch, source_count, config, backward):
    tangent, rank = conditional_tangent_basis(
        batch["probability"], model.config.tangent_dimension, 1e-10
    )
    response, stationarity = barker_frame_responses(
        model, batch["probability"], batch["lower"], batch["upper"],
        batch["stage"], batch["channel"],
    )
    loss, audit = minimax_frame_loss(
        batch["probability"], response, tangent, batch["source"], source_count,
        config.minimum_weight, config.whitening_weight,
    )
    if backward:
        loss.backward()
    return loss, audit, stationarity, rank.min()


@torch.no_grad()
def evaluate_frame(model, pool, source_count, device, config):
    model.eval()
    batch = device_batch(pool, torch.arange(len(pool["source"])), device)
    loss, audit, stationarity, rank = frame_objective(
        model, batch, source_count, config, False
    )
    return {
        "loss": float(loss), "objective": float(audit["objective"]),
        "weakest_eigenvalue": float(audit["weakest_eigenvalue"]),
        "source_minimum_eigenvalue": [
            float(value) for value in audit["source_minimum_eigenvalue"]
        ],
        "source_log_volume": [
            float(value) for value in audit["source_log_volume"]
        ],
        "mean_whitening_error": float(audit["mean_whitening_error"]),
        "stationarity_error": float(stationarity),
        "minimum_tangent_rank_diagonal": float(rank),
    }


def train_frame(fit_records: list[dict], audit_records: list[dict],
                device: torch.device,
                config: TrainingConfig = TrainingConfig()):
    torch.manual_seed(config.seed)
    frame_config = MinimaxBarkerFrameConfig()
    model = MinimaxNeuralBarkerFrame(frame_config).to(device)
    sources, mapping = source_mapping(fit_records)
    train_pool = context_pool(
        fit_records, mapping, frame_config.tangent_dimension,
        config.contexts_per_source, config.seed + 1,
    )
    audit_pool = context_pool(
        audit_records, mapping, frame_config.tangent_dimension,
        config.audit_contexts_per_source, config.seed + 2,
    )
    before = evaluate_frame(model, audit_pool, len(sources), device, config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    generator = torch.Generator().manual_seed(config.seed + 3)
    history = []
    progress = tqdm(
        range(config.epochs), desc="train minimax neural Barker frame",
        unit="epoch", dynamic_ncols=True,
    )
    for epoch in progress:
        model.train()
        batches = []
        for index in balanced_batches(
            train_pool, len(sources), config.per_source_batch, generator
        ):
            optimizer.zero_grad(set_to_none=True)
            batch = device_batch(train_pool, index, device)
            loss, audit, stationarity, rank = frame_objective(
                model, batch, len(sources), config, True
            )
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(loss) or not torch.isfinite(gradient):
                raise FloatingPointError("non-finite minimax optimization")
            optimizer.step()
            batches.append({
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
            })
        summary = {
            "epoch": epoch + 1,
            **{key: float(np.mean([item[key] for item in batches]))
               for key in batches[0]},
        }
        history.append(summary)
        progress.set_postfix(
            loss=f"{summary['loss']:.4f}",
            weakest=f"{summary['weakest_eigenvalue']:.4g}",
        )
    after = evaluate_frame(model, audit_pool, len(sources), device, config)
    return model.eval(), sources, before, after, history
