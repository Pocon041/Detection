from __future__ import annotations

from dataclasses import asdict

import torch

from methods.minimax_neural_barker_frame.frame import (
    MinimaxBarkerFrameConfig,
    MinimaxNeuralBarkerFrame,
)
from methods.p8_cross_fitted_barker.formation_detector import (
    FORMATION_ARTIFACT_FORMAT,
    load_formation_frame_artifact,
)
from methods.p8_cross_fitted_barker.formation_tangent import (
    conditional_formation_tangent_basis,
)


def test_formation_tangent_is_centered_and_orthonormal() -> None:
    generator = torch.Generator().manual_seed(17)
    probability = torch.zeros(4, 256, dtype=torch.float64)
    intervals = ((0, 255), (12, 97), (80, 84), (199, 255))
    lower = []
    upper = []
    for row, (lo, hi) in enumerate(intervals):
        value = torch.rand(hi - lo + 1, generator=generator).add_(0.01)
        probability[row, lo : hi + 1] = value / value.sum()
        lower.append(lo)
        upper.append(hi)
    basis, rank = conditional_formation_tangent_basis(
        probability, torch.tensor(lower), torch.tensor(upper)
    )
    mean = torch.einsum("bs,bsj->bj", probability, basis)
    gram = torch.einsum("bs,bsj,bsk->bjk", probability, basis, basis)
    identity = torch.eye(2, dtype=torch.float64).expand(4, -1, -1)
    assert torch.all(rank > 0)
    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-10)
    assert torch.allclose(gram, identity, atol=1e-10)


def test_formation_tangent_keeps_hard_support_closed_under_tilt() -> None:
    probability = torch.zeros(1, 256, dtype=torch.float64)
    probability[0, 40:91] = torch.linspace(1.0, 2.0, 51)
    probability /= probability.sum(1, keepdim=True)
    basis, _ = conditional_formation_tangent_basis(
        probability, torch.tensor([40]), torch.tensor([90])
    )
    direction = torch.tensor([0.17, -0.11], dtype=torch.float64)
    log_weight = 0.05 * torch.einsum("bsj,j->bs", basis, direction)
    tilted = probability * log_weight.exp()
    tilted /= tilted.sum(1, keepdim=True)
    assert float(tilted[:, :40].sum()) == 0.0
    assert float(tilted[:, 91:].sum()) == 0.0
    assert torch.allclose(tilted.sum(1), torch.ones(1, dtype=torch.float64))


def test_mean_energy_span_is_affine_coordinate_invariant() -> None:
    probability = torch.zeros(1, 256, dtype=torch.float64)
    probability[0, 60:161] = torch.linspace(0.5, 1.5, 101)
    probability /= probability.sum(1, keepdim=True)
    basis, _ = conditional_formation_tangent_basis(
        probability, torch.tensor([60]), torch.tensor([160])
    )
    state = torch.arange(256, dtype=torch.float64)
    shifted = state - 113.25
    raw = torch.stack((shifted, shifted.square()), dim=1)
    raw -= torch.einsum("s,sj->j", probability[0], raw)[None]
    weighted_basis = probability[0].sqrt()[:, None] * basis[0]
    weighted_raw = probability[0].sqrt()[:, None] * raw
    projection = weighted_basis @ (weighted_basis.T @ weighted_raw)
    assert torch.allclose(projection, weighted_raw, atol=2e-10)


def test_relaxed_scoring_respects_local_tangent_rank() -> None:
    probability = torch.zeros(2, 256, dtype=torch.float64)
    probability[0, 17] = 1.0
    probability[1, 40:42] = torch.tensor([0.3, 0.7])
    basis, rank = conditional_formation_tangent_basis(
        probability,
        torch.tensor([17, 40]),
        torch.tensor([17, 41]),
        rank_tolerance=-1.0,
    )
    mean = torch.einsum("bs,bsj->bj", probability, basis)
    gram = torch.einsum("bs,bsj,bsk->bjk", probability, basis, basis)
    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-10)
    assert torch.allclose(gram[0], torch.zeros(2, 2, dtype=torch.float64))
    assert torch.allclose(
        gram[1], torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    )
    assert float(rank[0]) == 0.0


def test_formation_artifact_loader_enforces_real_only_gate(tmp_path) -> None:
    config = MinimaxBarkerFrameConfig(tangent_dimension=2)
    frame = MinimaxNeuralBarkerFrame(config)
    artifact = {
        "format": FORMATION_ARTIFACT_FORMAT,
        "config": asdict(config),
        "model": frame.state_dict(),
        "group_whitening": torch.eye(config.response_dimension).repeat(9, 1, 1),
        "fit_fake_count": 0,
        "fake_rows_read_before_freeze": 0,
    }
    path = tmp_path / "formation.pt"
    torch.save(artifact, path)
    loaded, whitening, saved = load_formation_frame_artifact(path, "cpu")
    assert loaded.config.tangent_dimension == 2
    assert whitening.shape == (9, 32, 32)
    assert saved["fit_fake_count"] == 0

    artifact["fit_fake_count"] = 1
    torch.save(artifact, path)
    try:
        load_formation_frame_artifact(path, "cpu")
    except ValueError as error:
        assert "fake-free" in str(error)
    else:
        raise AssertionError("loader accepted an artifact fitted with fake data")
