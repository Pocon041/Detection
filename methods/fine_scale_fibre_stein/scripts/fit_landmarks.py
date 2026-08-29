"""Fit portable FS-FCS Nyström landmarks from real images only."""

from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from ..operator import extract_fine_scale_blocks
from ..preprocessing import evaluation_tensor
from ..srec_backend import load_srec
from ..stein import (
    FineScaleLandmarks,
    StageLandmarks,
    SteinConfig,
    channel_log_probabilities,
    deterministic_position_indices,
    fit_channel_landmarks,
    save_landmarks,
    truncate_log_probability,
)


def stable_rank(path: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{path.lower()}".encode()).hexdigest()


def select_real_fit(
    manifest: pd.DataFrame, per_source: int, seed: int
) -> pd.DataFrame:
    required = {"path", "source", "role"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"manifest requires {sorted(required)}")
    if "label" in manifest and not manifest.label.astype(str).str.lower().eq(
        "real"
    ).all():
        raise ValueError("landmark manifest contains non-real rows")
    fit = manifest[manifest.role.astype(str).isin(("fit", "predictor_fit"))].copy()
    fit["_rank"] = fit.path.astype(str).map(lambda value: stable_rank(value, seed))
    selected = (
        fit.sort_values(["source", "_rank"], kind="stable")
        .groupby("source", sort=True, group_keys=False)
        .head(per_source)
        .drop(columns="_rank")
        .reset_index(drop=True)
    )
    counts = selected.groupby("source").size()
    if len(counts) < 1 or (counts != per_source).any():
        raise RuntimeError(f"incomplete sources: {counts.to_dict()}")
    if selected.path.astype(str).duplicated().any():
        raise ValueError("duplicate landmark path")
    missing = selected[
        ~selected.path.astype(str).map(lambda value: Path(value).is_file())
    ]
    if len(missing):
        raise FileNotFoundError(missing.path.head().tolist())
    return selected


@torch.no_grad()
def fit(
    model,
    frame: pd.DataFrame,
    device: torch.device,
    config: SteinConfig,
) -> FineScaleLandmarks:
    states = [[[] for _ in range(3)] for _ in range(3)]
    probabilities = [[[] for _ in range(3)] for _ in range(3)]
    for path in tqdm(frame.path.astype(str), desc="real-only landmarks", unit="image"):
        image = evaluation_tensor(path, 256).unsqueeze(0).to(device)
        blocks = extract_fine_scale_blocks(model, image)
        for stage, block in enumerate(blocks):
            for channel in range(3):
                logp = channel_log_probabilities(
                    model.loss_fn,
                    block.target,
                    block.logits,
                    channel,
                    config.symbol_chunk,
                )
                truncated, _, _ = truncate_log_probability(
                    logp, block.lower, block.upper, channel
                )
                probability = truncated.exp().permute(0, 2, 3, 1).reshape(-1, 256)
                observed = block.target[:, channel].reshape(-1).long()
                index = deterministic_position_indices(
                    len(observed),
                    config.landmark_positions_per_image,
                    f"{path.lower()}|scale=2|stage={stage}|channel={channel}",
                ).to(device)
                states[stage][channel].append(observed[index].cpu())
                probabilities[stage][channel].append(
                    probability[index].sqrt().float().cpu()
                )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stages = []
    for stage in range(3):
        channels = []
        for channel in range(3):
            channels.append(
                fit_channel_landmarks(
                    torch.cat(states[stage][channel]),
                    torch.cat(probabilities[stage][channel]),
                    config.nystrom_ridge_fraction,
                )
            )
        stages.append(StageLandmarks(tuple(channels)))
    return FineScaleLandmarks(tuple(stages), config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=16)
    parser.add_argument("--positions-per-image", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    frame = select_real_fit(pd.read_csv(args.manifest), args.per_source, args.seed)
    config = SteinConfig(
        landmarks_per_channel=len(frame) * args.positions_per_image,
        landmark_positions_per_image=args.positions_per_image,
    )
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    landmarks = fit(load_srec(device), frame, device, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_landmarks(
        landmarks,
        args.output,
        metadata={
            "fit_fake_count": 0,
            "seed": args.seed,
            "source_counts": {
                str(source): int(len(part))
                for source, part in frame.groupby("source", sort=True)
            },
            "paths": frame.path.astype(str).tolist(),
        },
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
