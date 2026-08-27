"""Minimal SReC loading and exact conditional-surprise statistics."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import torch
from torch import Tensor, nn


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SREC_ROOT = REPOSITORY_ROOT / "third_party/srec"
if str(SREC_ROOT) not in sys.path:
    sys.path.insert(0, str(SREC_ROOT))

from src import configs as srec_configs  # noqa: E402
from src import network as srec_network  # noqa: E402


def load_srec(device: torch.device, base_weights: Path,
              adapted_weights: Path | None = None):
    srec_configs.n_feats = 64
    srec_configs.resblocks = 3
    srec_configs.K = 10
    srec_configs.scale = 3
    srec_configs.log_likelihood = True
    srec_configs.collect_probs = True
    checkpoint = torch.load(base_weights, map_location="cpu", weights_only=True)
    model = srec_network.Compressor()
    model.nets.load_state_dict(checkpoint["nets"])
    if adapted_weights is not None:
        adapted = torch.load(adapted_weights, map_location="cpu", weights_only=True)
        model.load_state_dict(adapted["model"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model


def conditional_entropy_variance(
    loss, target: Tensor, logits: Tensor, symbol_chunk: int = 32,
) -> tuple[Tensor, Tensor]:
    """Exact entropy and varentropy of each conditional RGB distribution."""

    entropy = torch.zeros_like(target)
    second = torch.zeros_like(target)
    for channel in range(3):
        weights, means, log_scales, _ = loss._extract_non_shared_c(
            channel, 3, logits, target.unsqueeze(2)
        )
        log_weights = torch.log_softmax(weights, dim=1).unsqueeze(2)
        means = means.unsqueeze(2)
        log_scales = log_scales.unsqueeze(2)
        channel_entropy = torch.zeros_like(target[:, channel])
        channel_second = torch.zeros_like(channel_entropy)
        for start in range(0, 256, symbol_chunk):
            symbols = torch.arange(
                start, min(256, start + symbol_chunk),
                device=target.device, dtype=target.dtype,
            ).view(1, 1, -1, 1, 1)
            log_probability = torch.logsumexp(
                log_weights + loss.log_cdf(symbols, symbols, means, log_scales),
                dim=1,
            )
            probability = log_probability.exp()
            information = -log_probability
            channel_entropy += (probability * information).sum(dim=1)
            channel_second += (probability * information.square()).sum(dim=1)
        entropy[:, channel] = channel_entropy
        second[:, channel] = channel_second
    return entropy, torch.clamp(second - entropy.square(), min=0.0)


@torch.no_grad()
def srec_statistics(model: nn.Module, image_01: Tensor) -> dict[str, Tensor]:
    """Return per-image conditional coding statistics at three scales."""

    bits = model(image_01 * 255.0)
    accumulator: dict[int, dict[str, Tensor | int]] = {}
    for target, probability, _ in bits.probs:
        if probability is None:
            continue
        match = re.search(r"/(\d+)_\d+$", probability.name)
        if match is None:
            raise RuntimeError(f"unexpected SReC probability name: {probability.name}")
        internal_scale = int(match.group(1))
        observed = model.loss_fn(target, probability.probs)
        entropy, variance = conditional_entropy_variance(
            model.loss_fn, target, probability.probs
        )
        batch = target.shape[0]
        if internal_scale not in accumulator:
            accumulator[internal_scale] = {
                "nll": torch.zeros(batch, device=target.device, dtype=torch.float64),
                "entropy": torch.zeros(batch, device=target.device, dtype=torch.float64),
                "variance": torch.zeros(batch, device=target.device, dtype=torch.float64),
                "count": 0,
            }
        item = accumulator[internal_scale]
        dimensions = (1, 2, 3)
        item["nll"] += observed.double().sum(dim=dimensions)
        item["entropy"] += entropy.double().sum(dim=dimensions)
        item["variance"] += variance.double().sum(dim=dimensions)
        item["count"] += observed[0].numel()

    output: dict[str, Tensor] = {}
    highest_scale = max(accumulator)
    for internal_scale, item in accumulator.items():
        level = highest_scale - internal_scale
        gap_sum = item["nll"] - item["entropy"]
        count = int(item["count"])
        output[f"nll{level}"] = item["nll"] / count
        output[f"entropy{level}"] = item["entropy"] / count
        output[f"gap{level}"] = gap_sum / count
        output[f"z{level}"] = gap_sum / torch.sqrt(item["variance"] + 1e-9)
    output["slope_gap01"] = output["gap0"] - output["gap1"]
    output["slope_z01"] = output["z0"] - output["z1"]
    return output

