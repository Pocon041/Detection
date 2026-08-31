import torch

from methods.conditional_barker_moments.extraction import (
    guarded_checkerboard_indices,
)
from methods.conditional_barker_moments.moments import (
    conditional_energy_residual_states,
    debiased_scalar_mean_square,
    debiased_vector_mean_square,
)


def test_vector_u_statistic_removes_diagonal_self_energy():
    value = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    assert torch.allclose(
        debiased_vector_mean_square(value),
        torch.tensor(-1.0, dtype=torch.float64),
    )


def test_scalar_u_statistic_removes_diagonal_self_energy():
    value = torch.tensor([2.0, -2.0])
    assert torch.allclose(
        debiased_scalar_mean_square(value),
        torch.tensor(-4.0, dtype=torch.float64),
    )


def test_second_order_states_are_conditionally_centered():
    generator = torch.Generator().manual_seed(211)
    probability = torch.rand(5, 17, generator=generator, dtype=torch.float64)
    probability /= probability.sum(1, keepdim=True)
    response = torch.randn(5, 17, 4, generator=generator, dtype=torch.float64)
    whitening = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    residual, error = conditional_energy_residual_states(
        probability, response, whitening
    )
    assert float(error) < 1e-12
    assert torch.allclose(
        (probability * residual).sum(1),
        torch.zeros(5, dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )


def test_guarded_checkerboards_are_disjoint():
    first, second = guarded_checkerboard_indices(128, 128, 16, 2)
    assert len(first) == len(second) == 32 * 12 * 12
    assert not set(first.tolist()) & set(second.tolist())
