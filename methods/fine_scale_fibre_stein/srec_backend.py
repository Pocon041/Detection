"""Load the bundled real-trained SReC probability model."""

from __future__ import annotations

from pathlib import Path
import sys

import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SREC_ROOT = REPOSITORY_ROOT / "third_party/srec"
if str(SREC_ROOT) not in sys.path:
    sys.path.insert(0, str(SREC_ROOT))

from src import configs as srec_configs  # noqa: E402
from src import network as srec_network  # noqa: E402


def load_srec(
    device: torch.device,
    base_weights: Path | None = None,
    adapted_weights: Path | None = None,
):
    """Load the Open Images base model plus the real-only adapted state."""

    base_weights = base_weights or REPOSITORY_ROOT / "weights/srec_openimages.pth"
    adapted_weights = (
        adapted_weights or REPOSITORY_ROOT / "weights/p4_adapted_state.pt"
    )
    for path in (base_weights, adapted_weights):
        if not path.is_file():
            raise FileNotFoundError(path)

    srec_configs.n_feats = 64
    srec_configs.resblocks = 3
    srec_configs.K = 10
    srec_configs.scale = 3
    srec_configs.log_likelihood = True
    srec_configs.collect_probs = True

    checkpoint = torch.load(base_weights, map_location="cpu", weights_only=True)
    model = srec_network.Compressor()
    model.nets.load_state_dict(checkpoint["nets"])
    adapted = torch.load(adapted_weights, map_location="cpu", weights_only=True)
    model.load_state_dict(adapted["model"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model
