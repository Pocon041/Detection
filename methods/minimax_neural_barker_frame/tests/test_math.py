from types import SimpleNamespace

import pandas as pd
import torch

from methods.minimax_neural_barker_frame.analytic_bank import (
    observed_semigroup_responses,
    state_kernel_values,
)
from methods.minimax_neural_barker_frame.frame import (
    MinimaxBarkerFrameConfig,
    MinimaxNeuralBarkerFrame,
    barker_frame_responses,
    conditional_tangent_basis,
    minimax_frame_loss,
    semigroup_responses,
)
from methods.minimax_neural_barker_frame.scripts.run_expanded import (
    SOURCES,
    split_real_pool,
)


def feasible_probability(batch=8, seed=211):
    generator = torch.Generator().manual_seed(seed)
    raw = torch.rand(batch, 256, generator=generator)
    lower = torch.tensor([0, 5, 20, 40, 70, 100, 140, 180])[:batch]
    upper = torch.tensor([255, 230, 210, 190, 180, 220, 245, 255])[:batch]
    state = torch.arange(256)[None]
    valid = (state >= lower[:, None]) & (state <= upper[:, None])
    probability = raw.masked_fill(~valid, 0.0)
    probability /= probability.sum(1, keepdim=True)
    return probability, lower, upper


def small_model():
    return MinimaxNeuralBarkerFrame(MinimaxBarkerFrameConfig(
        witness_dimension=6,
        tangent_dimension=4,
        context_dimension=24,
        embedding_dimension=4,
        coefficient_hidden_dimension=32,
    ))


def test_tangent_frame_is_p_centered_and_orthonormal():
    probability, _, _ = feasible_probability()
    tangent, rank = conditional_tangent_basis(probability, 6)
    mean = (probability[:, :, None] * tangent).sum(1)
    gram = torch.einsum("bs,bsj,bsk->bjk", probability, tangent, tangent)
    identity = torch.eye(6, dtype=gram.dtype)[None].expand_as(gram)
    assert float(mean.abs().max()) < 2e-5
    assert torch.allclose(gram, identity, atol=2e-5, rtol=2e-5)
    assert torch.all(rank > 1e-6)


def test_neural_frame_keeps_exact_barker_stationarity():
    probability, lower, upper = feasible_probability()
    response, error = barker_frame_responses(
        small_model(), probability, lower, upper,
        torch.arange(len(probability)) % 3,
        torch.arange(len(probability)).flip(0) % 3,
    )
    assert response.shape == (len(probability), 256, 12)
    assert float(error) < 2e-6


def test_minimax_loss_is_differentiable_and_multisource():
    probability, lower, upper = feasible_probability()
    model = small_model()
    response, _ = barker_frame_responses(
        model, probability, lower, upper,
        torch.arange(len(probability)) % 3,
        torch.arange(len(probability)).flip(0) % 3,
    )
    tangent, _ = conditional_tangent_basis(probability, 4)
    loss, audit = minimax_frame_loss(
        probability, response, tangent,
        torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]), 4,
    )
    assert torch.isfinite(loss)
    assert audit["source_minimum_eigenvalue"].shape == (4,)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()
                 if parameter.grad is not None]
    assert gradients and all(torch.isfinite(value).all() for value in gradients)


def test_dual_barker_propagation_matches_dense_primal():
    probability, _, _ = feasible_probability()
    observed = torch.tensor([0, 1, 19, 64, 127, 200, 254, 255])
    kernel = state_kernel_values(
        torch.tensor([0, 17, 128, 255]), 900.0, probability.device
    )
    dense = semigroup_responses(
        probability, kernel[None].expand(len(probability), -1, -1), (1, 4)
    )
    dual = observed_semigroup_responses(
        probability, observed, kernel, (1, 4)
    )
    for horizon in (1, 4):
        expected = dense[horizon][torch.arange(len(probability)), observed]
        assert torch.allclose(dual[horizon], expected, atol=2e-15)


def test_expanded_real_roles_are_balanced_and_disjoint():
    rows = [
        {
            "path": f"D:/{source}/{index}.png",
            "source": source,
            "label": "real",
        }
        for source in SOURCES for index in range(800)
    ]
    args = SimpleNamespace(
        fit_per_source=512,
        tail_per_source=128,
        calibration_per_source=96,
        heldout_per_source=64,
        seed=2026083031,
    )
    roles = split_real_pool(pd.DataFrame(rows), args)
    assert {role: len(frame) for role, frame in roles.items()} == {
        "network_fit": 2048,
        "branch_tail": 512,
        "calibration": 384,
        "heldout": 256,
    }
    paths = pd.concat(roles.values()).path.tolist()
    assert len(paths) == len(set(paths)) == 3200
