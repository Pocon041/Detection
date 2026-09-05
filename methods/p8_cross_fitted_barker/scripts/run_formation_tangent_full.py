"""Formal real2048/fake500 evaluation of formation-aligned P8 only.

The neural frame and whitening are fitted exclusively from cached real-image
SReC conditionals.  The 4,000-row GenImage manifest is first opened after the
artifact is frozen.  Evaluation is resumable and intentionally does not rerun
the historical Fourier-P8 baseline.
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

from methods.fine_scale_fibre_stein.srec_backend import load_srec
from methods.minimax_neural_barker_frame.frame import (
    MinimaxBarkerFrameConfig,
    MinimaxNeuralBarkerFrame,
)
from methods.p8_cross_fitted_barker.detector import P8BaseDetector
from methods.p8_cross_fitted_barker.formation_tangent import (
    FORMATION_TANGENT_DIMENSION,
    FormationTrainingConfig,
    fit_formation_group_whitening,
    train_formation_frame,
)
from methods.p8_cross_fitted_barker.scripts.run_formation_tangent_pilot import (
    load_real_records,
    normalize_path,
)


DEFAULT_SOURCE_ROOT = Path(
    r"D:\OOD\Nyquist_Conditional_Envelope_E2E\outputs"
    r"\minimax_neural_barker_frame_p7_real2048_fake500"
)
DEFAULT_TEST_MANIFEST = DEFAULT_SOURCE_ROOT / "test_manifest.csv"
DEFAULT_OUTPUT = Path(
    r"D:\OOD\Nyquist_Conditional_Envelope_E2E\outputs"
    r"\p8_formation_tangent_real2048_fake500"
)
SCORE = "P8_FORMATION_FIRST_ORDER"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument(
        "--test-manifest", type=Path, default=DEFAULT_TEST_MANIFEST
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--contexts-per-source", type=int, default=4096)
    parser.add_argument("--audit-contexts-per-source", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--per-source-group-batch", type=int, default=2)
    parser.add_argument("--test-per-generator", type=int, default=500)
    parser.add_argument("--test-real-count", type=int, default=500)
    parser.add_argument("--macroblock-size", type=int, default=16)
    parser.add_argument("--guard-width", type=int, default=2)
    parser.add_argument("--context-batch", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026090401)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def artifact_signature(args: argparse.Namespace) -> str:
    files = (
        args.source_root / "network_fit_contexts.pt",
        args.source_root / "branch_tail_contexts.pt",
    )
    payload = {
        "format": "p8-formation-tangent-full-v1",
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


def load_or_fit_frame(
    args: argparse.Namespace,
    device: torch.device,
    fit_records: list[dict],
    audit_records: list[dict],
):
    path = args.output / "formation_frame_frozen.pt"
    signature = artifact_signature(args)
    if path.is_file():
        artifact = torch.load(path, map_location="cpu", weights_only=False)
        if artifact.get("signature") != signature:
            raise RuntimeError(f"formation artifact signature mismatch: {path}")
        frame = instantiate_frame(artifact["config"], artifact["model"], device)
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
    source_image_counts = {}
    for record in fit_records:
        source = str(record["metadata"]["source"])
        source_image_counts[source] = source_image_counts.get(source, 0) + 1
    artifact = {
        "format": "p8-formation-tangent-full-v1",
        "signature": signature,
        "config": asdict(frame.config),
        "training_config": asdict(training),
        "model": frame.state_dict(),
        "group_whitening": whitening.cpu(),
        "sources": sources,
        "network_fit_real_image_count": len(fit_records),
        "network_fit_real_images_by_source": source_image_counts,
        "audit_real_image_count": len(audit_records),
        "family": {
            "name": "conditional allocation mean and detail energy",
            "per_conditional_dimension": FORMATION_TANGENT_DIMENSION,
            "support_preserving": True,
            "conditional_p_centered": True,
        },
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
    torch.save(artifact, path)
    return frame, whitening.to(device), artifact


def load_full_manifest(args: argparse.Namespace) -> pd.DataFrame:
    frame = pd.read_csv(args.test_manifest)
    required = {"path", "label", "generator"}
    if not required.issubset(frame):
        raise ValueError(required - set(frame))
    fake = frame[frame.label.astype(str).str.lower().eq("fake")].copy()
    real = frame[frame.label.astype(str).str.lower().eq("real")].copy()
    counts = fake.groupby("generator").size()
    if len(counts) != 7 or not (counts == args.test_per_generator).all():
        raise RuntimeError(
            f"expected seven generators x {args.test_per_generator}, got {counts}"
        )
    if len(real) != args.test_real_count:
        raise RuntimeError(
            f"expected {args.test_real_count} real test images, got {len(real)}"
        )
    if frame.path.astype(str).map(normalize_path).duplicated().any():
        raise RuntimeError("duplicate test paths")
    return frame.reset_index(drop=True)


def detector_signature(
    frame: MinimaxNeuralBarkerFrame,
    whitening: torch.Tensor,
    artifact: dict,
    manifest: pd.DataFrame,
    args: argparse.Namespace,
) -> str:
    digest = hashlib.sha256(artifact["signature"].encode())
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


def read_completed(path: Path) -> dict[str, dict]:
    output = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    output[normalize_path(row["path"])] = row
    return output


@torch.no_grad()
def score_manifest(
    detector: P8BaseDetector,
    manifest: pd.DataFrame,
    signature: str,
    output: Path,
    device: torch.device,
) -> pd.DataFrame:
    log_path = output / "formation_scores.jsonl"
    signature_path = output / "formation_scores.signature.json"
    expected = {
        "format": "p8-formation-full-score-v1",
        "signature": signature,
    }
    if signature_path.is_file():
        observed = json.loads(signature_path.read_text(encoding="utf-8"))
        if observed != expected:
            raise RuntimeError(f"score signature mismatch: {log_path}")
    elif log_path.is_file() and log_path.stat().st_size:
        raise RuntimeError(f"unsigned score cache: {log_path}")
    else:
        signature_path.write_text(
            json.dumps(expected, indent=2), encoding="utf-8"
        )

    completed = read_completed(log_path)
    with log_path.open("a", encoding="utf-8", buffering=1) as handle:
        progress = tqdm(
            manifest.to_dict("records"),
            desc="formation P8 GenImage full",
            unit="image",
            dynamic_ncols=True,
        )
        for position, metadata in enumerate(progress, start=1):
            key = normalize_path(metadata["path"])
            if key in completed:
                continue
            row = {**metadata, "error": ""}
            try:
                value = detector.score_path(metadata["path"], device)
                row.update(
                    {
                        SCORE: value.score,
                        "fold_0": value.fold_scores[0],
                        "fold_1": value.fold_scores[1],
                        "stationarity_error": value.stationarity_error,
                        "normalization_error": value.normalization_error,
                        "scored_condition_count": value.scored_condition_count,
                    }
                )
                completed[key] = row
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"[:500]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if position % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    ordered = [
        completed[normalize_path(path)]
        for path in manifest.path.astype(str)
        if normalize_path(path) in completed
    ]
    if len(ordered) != len(manifest):
        raise RuntimeError(
            f"incomplete scores {len(ordered)}/{len(manifest)}; rerun same script"
        )
    return pd.DataFrame(ordered)


def metric(frame: pd.DataFrame) -> dict:
    target = frame.label.astype(str).str.lower().eq("fake").to_numpy(int)
    score = frame[SCORE].to_numpy(np.float64)
    return {
        "auroc": float(roc_auc_score(target, score)),
        "ap": float(average_precision_score(target, score)),
    }


def summarize(scores: pd.DataFrame, artifact: dict) -> dict:
    real = scores[scores.label.astype(str).str.lower().eq("real")]
    fake = scores[scores.label.astype(str).str.lower().eq("fake")]
    per_generator = {}
    for generator, part in fake.groupby("generator", sort=True):
        per_generator[str(generator)] = metric(
            pd.concat((real, part), ignore_index=True)
        )
    return {
        "status": "COMPLETE",
        "score": SCORE,
        "real_only_gate": {
            "network_fit_real_image_count": artifact[
                "network_fit_real_image_count"
            ],
            "fit_fake_count": artifact["fit_fake_count"],
            "fake_rows_read_before_freeze": artifact[
                "fake_rows_read_before_freeze"
            ],
        },
        "test_count": len(scores),
        "test_real_count": len(real),
        "test_fake_count": len(fake),
        "test_fake_by_generator": {
            str(key): int(value)
            for key, value in fake.groupby("generator").size().sort_index().items()
        },
        "overall": metric(scores),
        "per_generator": per_generator,
        "maximum_errors": {
            "stationarity": float(scores.stationarity_error.max()),
            "normalization": float(scores.normalization_error.max()),
        },
        "training_audit": artifact["training_audit"],
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print("[1/5] Load strict real-only caches (2,048 network-fit images)", flush=True)
    fit_records = load_real_records(args.source_root / "network_fit_contexts.pt")
    audit_records = load_real_records(args.source_root / "branch_tail_contexts.pt")
    if len(fit_records) != 2048:
        raise RuntimeError(f"expected 2,048 network-fit real images, got {len(fit_records)}")

    print("[2/5] Fit/resume and freeze formation-tangent frame", flush=True)
    frame, whitening, artifact = load_or_fit_frame(
        args, device, fit_records, audit_records
    )
    del fit_records, audit_records
    gc.collect()

    # Deliberately do not open the fake-containing manifest before this point.
    print("[3/5] Audit post-freeze 500-real + 7x500-fake manifest", flush=True)
    manifest = load_full_manifest(args)
    manifest.to_csv(args.output / "test_manifest.csv", index=False)
    signature = detector_signature(frame, whitening, artifact, manifest, args)

    print("[4/5] Score formation P8 only (resumable progress below)", flush=True)
    probability_model = load_srec(device)
    detector = P8BaseDetector(
        probability_model,
        frame,
        whitening,
        macroblock_size=args.macroblock_size,
        guard_width=args.guard_width,
        context_batch=args.context_batch,
    ).to(device).eval()
    detector.requires_grad_(False)
    scores = score_manifest(detector, manifest, signature, args.output, device)
    scores.to_csv(args.output / "formation_scores.csv", index=False)

    print("[5/5] Summarize AUROC/AP", flush=True)
    report = summarize(scores, artifact)
    report["arguments"] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
