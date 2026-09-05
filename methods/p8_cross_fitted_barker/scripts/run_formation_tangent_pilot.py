"""Lightweight paired audit of Fourier-P8 versus formation-aligned P8.

Only cached real-image conditional PMFs are used to fit the new witness frame
and its whitening matrices.  The test manifest is not opened until the new
artifact has been frozen.  During evaluation, each image is passed through
SReC once and the old/new frames are scored on the exact same conditional PMFs
and guarded spatial folds.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from tqdm import tqdm

from methods.conditional_barker_moments.extraction import (
    extract_conditional_groups,
    guarded_checkerboard_indices,
)
from methods.conditional_barker_moments.moments import (
    debiased_vector_mean_square,
)
from methods.fine_scale_fibre_stein.preprocessing import evaluation_tensor
from methods.fine_scale_fibre_stein.srec_backend import load_srec
from methods.minimax_neural_barker_frame.frame import (
    MinimaxBarkerFrameConfig,
    MinimaxNeuralBarkerFrame,
    barker_frame_responses,
    gather_observed,
)
from methods.p8_cross_fitted_barker.formation_tangent import (
    FORMATION_TANGENT_DIMENSION,
    FormationTrainingConfig,
    fit_formation_group_whitening,
    train_formation_frame,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_ROOT = Path(
    r"D:\OOD\Nyquist_Conditional_Envelope_E2E\outputs"
    r"\minimax_neural_barker_frame_p7_aligned_v2_pilot50"
)
DEFAULT_OUTPUT = Path(
    r"D:\OOD\Nyquist_Conditional_Envelope_E2E\outputs"
    r"\p8_formation_tangent_pilot8"
)
BASELINE_SCORE = "P8_FOURIER_FIRST_ORDER"
FORMATION_SCORE = "P8_FORMATION_FIRST_ORDER"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument(
        "--baseline-artifact",
        type=Path,
        default=DEFAULT_SOURCE_ROOT / "aligned_p7_v2.pt",
    )
    parser.add_argument(
        "--test-manifest",
        type=Path,
        default=DEFAULT_SOURCE_ROOT / "test_manifest.csv",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--contexts-per-source", type=int, default=512)
    parser.add_argument("--audit-contexts-per-source", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--per-source-group-batch", type=int, default=2)
    parser.add_argument("--test-per-generator", type=int, default=8)
    parser.add_argument("--test-real-count", type=int, default=8)
    parser.add_argument("--macroblock-size", type=int, default=16)
    parser.add_argument("--guard-width", type=int, default=2)
    parser.add_argument("--context-batch", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026090401)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def normalize_path(value: str | Path) -> str:
    return str(value).replace("/", "\\").lower()


def stable_rank(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{value.lower()}".encode()).hexdigest()


def load_real_records(path: Path) -> list[dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    records = payload.get("records", [])
    if not records:
        raise RuntimeError(f"empty context cache: {path}")
    for record in records:
        if str(record["metadata"].get("label", "real")).lower() != "real":
            raise RuntimeError(f"non-real row in fitting cache: {path}")
    return records


def fit_signature(args: argparse.Namespace) -> str:
    files = (
        args.source_root / "network_fit_contexts.pt",
        args.source_root / "branch_tail_contexts.pt",
        args.baseline_artifact,
    )
    payload = {
        "family": "sequential-allocation-mean-energy-v1",
        "files": [
            {
                "path": str(path.resolve()),
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in files
        ],
        "contexts_per_source": args.contexts_per_source,
        "audit_contexts_per_source": args.audit_contexts_per_source,
        "epochs": args.epochs,
        "per_source_group_batch": args.per_source_group_batch,
        "seed": args.seed,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def instantiate_frame(config: dict, state: dict, device: torch.device):
    if isinstance(config.get("horizons"), list):
        config = {**config, "horizons": tuple(config["horizons"])}
    frame = MinimaxNeuralBarkerFrame(
        MinimaxBarkerFrameConfig(**config)
    ).to(device)
    frame.load_state_dict(state)
    return frame.eval()


def load_baseline(path: Path, device: torch.device):
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if int(artifact.get("fit_fake_count", -1)) != 0:
        raise RuntimeError("baseline artifact is not strict real-only")
    frame = instantiate_frame(artifact["config"], artifact["model"], device)
    whitening = artifact["group_whitening"].float().to(device)
    return frame, whitening, artifact


def load_or_fit_formation(
    args: argparse.Namespace,
    device: torch.device,
    fit_records: list[dict],
    audit_records: list[dict],
):
    artifact_path = args.output / "formation_frame_frozen.pt"
    signature = fit_signature(args)
    if artifact_path.is_file():
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        if artifact.get("signature") != signature:
            raise RuntimeError(
                f"formation artifact signature mismatch: {artifact_path}"
            )
        frame = instantiate_frame(
            artifact["config"], artifact["model"], device
        )
        return frame, artifact["group_whitening"].to(device), artifact

    training = FormationTrainingConfig(
        epochs=args.epochs,
        contexts_per_source=args.contexts_per_source,
        audit_contexts_per_source=args.audit_contexts_per_source,
        per_source_group_batch=args.per_source_group_batch,
        seed=args.seed,
    )
    frame, sources, before, after, history = train_formation_frame(
        fit_records, audit_records, device, training
    )
    whitening, whitening_audit = fit_formation_group_whitening(
        frame,
        audit_records,
        device,
        training.covariance_ridge_fraction,
        args.context_batch,
    )
    artifact = {
        "format": "p8-sequential-allocation-formation-tangent-v1",
        "signature": signature,
        "family": {
            "name": "conditional allocation mean and detail energy",
            "per_conditional_dimension": FORMATION_TANGENT_DIMENSION,
            "global_interpretation": (
                "two exact local directions at each of three SReC pixel "
                "allocation stages"
            ),
            "support_preserving": True,
            "conditional_p_centered": True,
        },
        "config": asdict(frame.config),
        "training_config": asdict(training),
        "model": frame.state_dict(),
        "group_whitening": whitening.cpu(),
        "sources": sources,
        "training_audit": {
            "before": before,
            "after": after,
            "history": history,
        },
        "whitening_audit": whitening_audit,
        "fit_fake_count": 0,
        "fake_rows_read_before_freeze": 0,
        "frozen_before_test_manifest_read": True,
    }
    torch.save(artifact, artifact_path)
    return frame, whitening.to(device), artifact


def select_test_manifest(path: Path, per_generator: int, real_count: int, seed: int):
    """Read and subsample the evaluation cohort only after method freeze."""

    frame = pd.read_csv(path)
    if not {"path", "label", "generator"}.issubset(frame):
        raise ValueError("test manifest lacks path/label/generator")
    fake = frame[frame.label.astype(str).str.lower().eq("fake")].copy()
    real = frame[frame.label.astype(str).str.lower().eq("real")].copy()
    selected = []
    for offset, (generator, part) in enumerate(fake.groupby("generator", sort=True)):
        part = part.copy()
        part["_rank"] = part.path.astype(str).map(
            lambda value: stable_rank(value, seed + 100 + offset)
        )
        if len(part) < per_generator:
            raise RuntimeError(f"{generator}: need {per_generator}, found {len(part)}")
        selected.append(part.sort_values("_rank").iloc[:per_generator])
    real["_rank"] = real.path.astype(str).map(
        lambda value: stable_rank(value, seed + 200)
    )
    if len(real) < real_count:
        raise RuntimeError(f"real: need {real_count}, found {len(real)}")
    selected.append(real.sort_values("_rank").iloc[:real_count])
    output = pd.concat(selected, ignore_index=True).drop(columns="_rank")
    if output.path.astype(str).map(normalize_path).duplicated().any():
        raise RuntimeError("duplicate pilot paths")
    return output


@torch.no_grad()
def score_two_frames(
    probability_model,
    image: torch.Tensor,
    frames,
    whitenings,
    args: argparse.Namespace,
):
    """Mirror P8 first-order scoring while sharing one SReC extraction."""

    groups, normalization_error = extract_conditional_groups(
        probability_model, image
    )
    fold_totals = [[0.0, 0.0] for _ in frames]
    stationarity = [0.0 for _ in frames]
    scored_count = 0
    for conditional in groups:
        folds = guarded_checkerboard_indices(
            conditional.height,
            conditional.width,
            args.macroblock_size,
            args.guard_width,
        )
        for fold, index in enumerate(folds):
            frame_parts = [[] for _ in frames]
            for start in range(0, len(index), args.context_batch):
                current = index[start : start + args.context_batch]
                probability = conditional.probability[current].float().to(
                    image.device
                )
                probability /= probability.sum(1, keepdim=True).clamp_min(1e-30)
                lower = conditional.lower[current].long().to(image.device)
                upper = conditional.upper[current].long().to(image.device)
                observed = conditional.observed[current].long().to(image.device)
                stage = torch.full(
                    (len(current),), conditional.stage, device=image.device
                )
                channel = torch.full(
                    (len(current),), conditional.channel, device=image.device
                )
                for frame_index, (frame, whitening) in enumerate(
                    zip(frames, whitenings)
                ):
                    response, error = barker_frame_responses(
                        frame,
                        probability,
                        lower,
                        upper,
                        stage,
                        channel,
                    )
                    value = gather_observed(response, observed)
                    value = value @ whitening[conditional.group].to(
                        value.device, value.dtype
                    ).T
                    frame_parts[frame_index].append(value.cpu())
                    stationarity[frame_index] = max(
                        stationarity[frame_index], float(error)
                    )
            for frame_index, parts in enumerate(frame_parts):
                fold_totals[frame_index][fold] += float(
                    debiased_vector_mean_square(torch.cat(parts))
                )
            scored_count += len(index)
    scores = [sum(value) / 2.0 for value in fold_totals]
    return scores, stationarity, normalization_error, scored_count


def read_completed(path: Path) -> dict[str, dict]:
    rows = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    rows[normalize_path(row["path"])] = row
    return rows


def paired_detector_signature(
    baseline_frame,
    baseline_whitening,
    formation_frame,
    formation_whitening,
    formation_artifact: dict,
    manifest: pd.DataFrame,
    args: argparse.Namespace,
) -> str:
    digest = hashlib.sha256(formation_artifact["signature"].encode())
    for prefix, frame, whitening in (
        ("baseline", baseline_frame, baseline_whitening),
        ("formation", formation_frame, formation_whitening),
    ):
        digest.update(prefix.encode())
        for name, value in sorted(frame.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        digest.update(whitening.detach().cpu().numpy().tobytes())
    digest.update(
        "|".join(manifest.path.astype(str).map(normalize_path)).encode()
    )
    digest.update(
        json.dumps(
            {
                "macroblock_size": args.macroblock_size,
                "guard_width": args.guard_width,
                "context_batch": args.context_batch,
            },
            sort_keys=True,
        ).encode()
    )
    return digest.hexdigest()


def score_manifest(
    probability_model,
    baseline_frame,
    baseline_whitening,
    formation_frame,
    formation_whitening,
    manifest: pd.DataFrame,
    args: argparse.Namespace,
    device: torch.device,
    signature: str,
):
    log_path = args.output / "paired_scores.jsonl"
    signature_path = args.output / "paired_scores.signature.json"
    expected = {
        "format": "paired-fourier-formation-p8-score-v1",
        "signature": signature,
    }
    if signature_path.is_file():
        observed = json.loads(signature_path.read_text(encoding="utf-8"))
        if observed != expected:
            raise RuntimeError(f"paired score signature mismatch: {log_path}")
    elif log_path.is_file() and log_path.stat().st_size:
        raise RuntimeError(f"unsigned paired score cache: {log_path}")
    else:
        signature_path.write_text(
            json.dumps(expected, indent=2), encoding="utf-8"
        )
    completed = read_completed(log_path)
    with log_path.open("a", encoding="utf-8", buffering=1) as handle:
        for metadata in tqdm(
            manifest.to_dict("records"),
            desc="paired Fourier/formation P8 pilot",
            unit="image",
            dynamic_ncols=True,
        ):
            key = normalize_path(metadata["path"])
            if key in completed:
                continue
            row = {**metadata, "error": ""}
            try:
                image = evaluation_tensor(metadata["path"], 256).unsqueeze(0).to(
                    device
                )
                scores, errors, norm_error, count = score_two_frames(
                    probability_model,
                    image,
                    (baseline_frame, formation_frame),
                    (baseline_whitening, formation_whitening),
                    args,
                )
                row.update(
                    {
                        BASELINE_SCORE: scores[0],
                        FORMATION_SCORE: scores[1],
                        "baseline_stationarity_error": errors[0],
                        "formation_stationarity_error": errors[1],
                        "normalization_error": norm_error,
                        "scored_condition_count": count,
                    }
                )
                completed[key] = row
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"[:500]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    ordered = [
        completed[normalize_path(path)]
        for path in manifest.path.astype(str)
        if normalize_path(path) in completed
    ]
    if len(ordered) != len(manifest):
        raise RuntimeError(f"incomplete paired scores: {len(ordered)}/{len(manifest)}")
    return pd.DataFrame(ordered)


def metric(frame: pd.DataFrame, column: str) -> dict:
    target = frame.label.astype(str).str.lower().eq("fake").to_numpy(np.int64)
    score = frame[column].to_numpy(np.float64)
    return {
        "auroc": float(roc_auc_score(target, score)),
        "ap": float(average_precision_score(target, score)),
        "real_median": float(np.median(score[target == 0])),
        "fake_median": float(np.median(score[target == 1])),
    }


def paired_stratified_bootstrap(
    scores: pd.DataFrame,
    seed: int,
    repetitions: int = 4000,
) -> dict:
    """Bootstrap paired AUROC delta while preserving generator composition."""

    generator = np.random.default_rng(seed)
    real_index = scores.index[
        scores.label.astype(str).str.lower().eq("real")
    ].to_numpy()
    fake_groups = [
        part.index.to_numpy()
        for _, part in scores[
            scores.label.astype(str).str.lower().eq("fake")
        ].groupby("generator", sort=True)
    ]
    delta = []
    for _ in range(repetitions):
        index = [generator.choice(real_index, len(real_index), replace=True)]
        index.extend(
            generator.choice(group, len(group), replace=True)
            for group in fake_groups
        )
        sample = scores.loc[np.concatenate(index)]
        target = sample.label.astype(str).str.lower().eq("fake").to_numpy(int)
        baseline = roc_auc_score(target, sample[BASELINE_SCORE])
        formation = roc_auc_score(target, sample[FORMATION_SCORE])
        delta.append(formation - baseline)
    value = np.asarray(delta, dtype=np.float64)
    return {
        "repetitions": repetitions,
        "delta_median": float(np.median(value)),
        "delta_95_percentile_interval": [
            float(np.quantile(value, 0.025)),
            float(np.quantile(value, 0.975)),
        ],
        "probability_delta_positive": float((value > 0).mean()),
        "warning": (
            "exploratory uncertainty estimate with only "
            f"{len(real_index)} real images"
        ),
    }


def summarize(
    scores: pd.DataFrame,
    artifact: dict,
    baseline_artifact: dict,
    seed: int,
):
    overall = {
        "fourier_p8": metric(scores, BASELINE_SCORE),
        "formation_p8": metric(scores, FORMATION_SCORE),
    }
    overall["auroc_delta_formation_minus_fourier"] = (
        overall["formation_p8"]["auroc"] - overall["fourier_p8"]["auroc"]
    )
    real = scores[scores.label.astype(str).str.lower().eq("real")]
    per_generator = {}
    for generator, fake in scores[
        scores.label.astype(str).str.lower().eq("fake")
    ].groupby("generator", sort=True):
        cohort = pd.concat((real, fake), ignore_index=True)
        per_generator[str(generator)] = {
            "fourier_p8": metric(cohort, BASELINE_SCORE),
            "formation_p8": metric(cohort, FORMATION_SCORE),
        }
    return {
        "status": "COMPLETE_EXPLORATORY_PILOT",
        "claim_scope": (
            "paired small-sample mechanism audit; not a full benchmark result"
        ),
        "strict_real_only": {
            "formation_fit_fake_count": artifact["fit_fake_count"],
            "fake_rows_read_before_freeze": artifact[
                "fake_rows_read_before_freeze"
            ],
            "baseline_fit_fake_count": baseline_artifact["fit_fake_count"],
        },
        "tangent_family": artifact["family"],
        "training_audit": artifact["training_audit"],
        "test_counts": {
            "real": int(scores.label.astype(str).str.lower().eq("real").sum()),
            "fake": int(scores.label.astype(str).str.lower().eq("fake").sum()),
            "by_generator": {
                str(key): int(value)
                for key, value in scores[
                    scores.label.astype(str).str.lower().eq("fake")
                ].generator.value_counts().sort_index().items()
            },
        },
        "overall": overall,
        "per_generator": per_generator,
        "paired_score_spearman": float(
            scores[[BASELINE_SCORE, FORMATION_SCORE]].corr(method="spearman").iloc[
                0, 1
            ]
        ),
        "paired_stratified_bootstrap": paired_stratified_bootstrap(
            scores, seed
        ),
        "maximum_errors": {
            "baseline_stationarity": float(
                scores.baseline_stationarity_error.max()
            ),
            "formation_stationarity": float(
                scores.formation_stationarity_error.max()
            ),
            "normalization": float(scores.normalization_error.max()),
        },
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print("[1/5] Load and audit real-only conditional caches", flush=True)
    fit_records = load_real_records(args.source_root / "network_fit_contexts.pt")
    audit_records = load_real_records(args.source_root / "branch_tail_contexts.pt")
    baseline_frame, baseline_whitening, baseline_artifact = load_baseline(
        args.baseline_artifact, device
    )

    print("[2/5] Fit/freeze formation-aligned witness frame", flush=True)
    formation_frame, formation_whitening, formation_artifact = (
        load_or_fit_formation(
            args, device, fit_records, audit_records
        )
    )
    del fit_records, audit_records
    gc.collect()

    # The evaluation manifest is deliberately first read below this line.
    print("[3/5] Build post-freeze paired pilot cohort", flush=True)
    manifest = select_test_manifest(
        args.test_manifest,
        args.test_per_generator,
        args.test_real_count,
        args.seed,
    )
    manifest.to_csv(args.output / "test_manifest.csv", index=False)
    score_signature = paired_detector_signature(
        baseline_frame,
        baseline_whitening,
        formation_frame,
        formation_whitening,
        formation_artifact,
        manifest,
        args,
    )

    print("[4/5] Score both frames from one shared SReC forward", flush=True)
    probability_model = load_srec(device)
    scores = score_manifest(
        probability_model,
        baseline_frame,
        baseline_whitening,
        formation_frame,
        formation_whitening,
        manifest,
        args,
        device,
        score_signature,
    )
    scores.to_csv(args.output / "paired_scores.csv", index=False)

    print("[5/5] Summarize paired AUROC", flush=True)
    report = summarize(
        scores, formation_artifact, baseline_artifact, args.seed + 300
    )
    report["arguments"] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report["overall"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
