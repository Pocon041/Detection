"""Resumable manifest evaluation for the frozen P8 base detector."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
import torch
from tqdm import tqdm

from methods.p8_cross_fitted_barker import load_detector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--context-batch", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def normalize_path(value: str | Path) -> str:
    return str(value).replace("/", "\\").lower()


def signature(artifact: Path, frame: pd.DataFrame,
              threshold: float | None, context_batch: int) -> dict:
    artifact_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    canonical_manifest = frame.copy()
    canonical_manifest["path"] = canonical_manifest.path.astype(str).map(
        normalize_path
    )
    manifest_payload = canonical_manifest.to_json(
        orient="split",
        index=False,
        force_ascii=False,
        double_precision=15,
    )
    manifest_digest = hashlib.sha256(
        manifest_payload.encode("utf-8")
    ).hexdigest()
    return {
        "artifact": artifact_digest,
        "manifest": manifest_digest,
        "threshold": threshold,
        "context_batch": context_batch,
    }


def read_completed(path: Path) -> dict[str, dict]:
    answer = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    answer[normalize_path(row["path"])] = row
    return answer


def metrics(frame: pd.DataFrame, threshold: float | None) -> dict | None:
    if "label" not in frame:
        return None
    target = frame.label.astype(str).str.lower().eq("fake").to_numpy(int)
    if len(np.unique(target)) != 2:
        return None
    score = frame.p8_base_score.to_numpy(np.float64)
    output = {
        "auroc": float(roc_auc_score(target, score)),
        "ap": float(average_precision_score(target, score)),
    }
    if threshold is not None:
        prediction = score > threshold
        output.update({
            "balanced_accuracy": float(
                balanced_accuracy_score(target, prediction)
            ),
            "real_fpr": float(prediction[target == 0].mean()),
            "fake_tpr": float(prediction[target == 1].mean()),
        })
    return output


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.manifest)
    if "path" not in frame or frame.path.astype(str).map(
        normalize_path
    ).duplicated().any():
        raise ValueError("manifest requires unique paths")
    expected = signature(
        args.artifact, frame, args.threshold, args.context_batch
    )
    signature_path = args.output / "scores.signature.json"
    log_path = args.output / "scores.jsonl"
    if signature_path.is_file():
        if json.loads(signature_path.read_text(encoding="utf-8")) != expected:
            raise RuntimeError("score signature mismatch; use another output")
    elif log_path.is_file() and log_path.stat().st_size:
        raise RuntimeError("refusing an unsigned score log")
    else:
        signature_path.write_text(
            json.dumps(expected, indent=2), encoding="utf-8"
        )

    device = torch.device(args.device)
    detector = load_detector(
        args.artifact,
        device,
        args.threshold,
        args.context_batch,
    )
    completed = read_completed(log_path)
    with log_path.open("a", encoding="utf-8", buffering=1) as handle:
        for metadata in tqdm(
            frame.to_dict("records"), desc="P8 base", unit="image",
            dynamic_ncols=True,
        ):
            key = normalize_path(metadata["path"])
            if key in completed:
                continue
            row = {**metadata, "error": ""}
            try:
                result = detector.score_path(metadata["path"], device)
                row.update({
                    "p8_base_score": result.score,
                    "p8_fold0_score": result.fold_scores[0],
                    "p8_fold1_score": result.fold_scores[1],
                    "stationarity_error": result.stationarity_error,
                    "normalization_error": result.normalization_error,
                    "scored_condition_count": result.scored_condition_count,
                    "is_anomalous": (
                        None if args.threshold is None
                        else detector.is_anomalous(result)
                    ),
                })
                completed[key] = row
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"[:500]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    ordered = [
        completed[normalize_path(value)] for value in frame.path.astype(str)
        if normalize_path(value) in completed
    ]
    if len(ordered) != len(frame):
        raise RuntimeError(f"incomplete scores {len(ordered)}/{len(frame)}; rerun")
    scored = pd.DataFrame(ordered)
    scored.to_csv(args.output / "scores.csv", index=False)
    report = {
        "status": "COMPLETE",
        "fit_fake_count": 0,
        "count": len(scored),
        "threshold": args.threshold,
        "metrics": metrics(scored, args.threshold),
        "maximum_stationarity_error": float(scored.stationarity_error.max()),
        "maximum_normalization_error": float(scored.normalization_error.max()),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
