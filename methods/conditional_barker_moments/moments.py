"""Pure first- and second-order conditional-moment primitives."""

from __future__ import annotations

import torch
from torch import Tensor


def debiased_vector_mean_square(observed: Tensor) -> Tensor:
    """Unbiased U-statistic for the squared mean of vector observations."""

    if observed.ndim != 2 or len(observed) < 2:
        raise ValueError(observed.shape)
    value = observed.double()
    count = len(value)
    return (
        value.sum(0).square().sum() - value.square().sum()
    ) / (count * (count - 1))


def debiased_scalar_mean_square(observed: Tensor) -> Tensor:
    """Unbiased U-statistic for the squared mean of scalar observations."""

    if observed.ndim != 1 or len(observed) < 2:
        raise ValueError(observed.shape)
    value = observed.double()
    count = len(value)
    return (
        value.sum().square() - value.square().sum()
    ) / (count * (count - 1))


def conditional_energy_residual_states(
    probability: Tensor,
    response: Tensor,
    whitening: Tensor,
) -> tuple[Tensor, Tensor]:
    """Center squared Barker energy exactly under every conditional PMF.

    Args:
        probability: Conditional PMFs with shape ``[batch, states]``.
        response: Barker responses with shape ``[batch, states, dimension]``.
        whitening: Frozen real-only response whitening matrix.

    Returns:
        The energy residual for every state and the maximum numerical
        conditional-centering error.
    """

    if (
        probability.ndim != 2
        or response.ndim != 3
        or probability.shape != response.shape[:2]
        or whitening.shape != (response.shape[2], response.shape[2])
    ):
        raise ValueError((probability.shape, response.shape, whitening.shape))
    probability = probability / probability.sum(1, keepdim=True).clamp_min(1e-30)
    standardized = response @ whitening.T
    energy = standardized.square().sum(-1)
    expected = (
        probability.to(energy.dtype) * energy
    ).sum(1, keepdim=True)
    residual = energy - expected
    centering_error = (
        probability.to(residual.dtype) * residual
    ).sum(1).abs().max()
    return residual, centering_error
