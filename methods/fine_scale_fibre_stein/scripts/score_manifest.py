"""Score an image manifest with resumable per-image JSONL output."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
import torch
from tqdm import tqdm

from ..operator import FineScaleFibreDetector, load_detector
from ..srec_backend import load_srec
from ..stein import load_landmarks


def read_successes(path: Path) -> dict[str, dict]:
    rows = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("error"):
                rows[str(row["path"])] = row
    return rows


def label_array(frame: pd.DataFrame) -> np.ndarray:
    return frame.label.astype(str).str.lower().isin(("fake", "ai", "1")).to_numpy(int)


def metric(frame: pd.DataFrame, threshold: float) -> dict:
    target = label_array(frame)
    score = frame.score.to_numpy(dtype=np.float64)
    prediction = score >= threshold
    return {
        "count": len(frame),
        "real_count": int((target == 0).sum()),
        "fake_count": int((target == 1).sum()),
        "auroc": float(roc_auc_score(target, score)),
        "ap": float(average_precision_score(target, score)),
        "balanced_accuracy": float(balanced_accuracy_score(target, prediction)),
        "real_fpr": float(prediction[target == 0].mean()),
        "fake_tpr": float(prediction[target == 1].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--landmarks",
        type=Path,
        help="Optional newly fitted landmark artifact instead of the frozen release",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Threshold paired with --landmarks; use inf while scoring calibration real",
    )
    args = parser.parse_args()
    frame = pd.read_csv(args.manifest)
    if "path" not in frame:
        raise ValueError("manifest requires a path column")
    if frame.path.astype(str).duplicated().any():
        raise ValueError("duplicate manifest path")
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "scores.jsonl"
    completed = read_successes(log_path)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if args.landmarks is None:
        detector = load_detector(device)
    else:
        landmarks, _ = load_landmarks(args.landmarks)
        detector = FineScaleFibreDetector(
            load_srec(device),
            landmarks,
            float("inf") if args.threshold is None else args.threshold,
        ).to(device).eval()
    with log_path.open("a", encoding="utf-8", buffering=1) as handle:
        for record in tqdm(frame.to_dict("records"), desc="FS-FCS", unit="image"):
            path = str(record["path"])
            if path in completed:
                continue
            row = {**record, "error": ""}
            try:
                with Image.open(path) as image:
                    row["original_width"], row["original_height"] = image.size
                    row["actual_format"] = str(image.format or "UNKNOWN").upper()
                result = detector.score_path(path, device)
                row.update(asdict(result))
                row["threshold"] = detector.threshold
                row["is_anomalous"] = detector.is_anomalous(result)
                completed[path] = row
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"[:500]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    ordered = [completed[path] for path in frame.path.astype(str) if path in completed]
    if len(ordered) != len(frame):
        raise RuntimeError(
            f"score cache incomplete: {len(ordered)}/{len(frame)}; rerun to retry"
        )
    scores = pd.DataFrame(ordered)
    scores.to_csv(args.output / "scores.csv", index=False)
    if "label" in scores and scores.label.astype(str).nunique() >= 2:
        report = {
            "pooled": metric(scores, detector.threshold),
            "per_generator": {},
        }
        if "generator" in scores:
            for generator, part in scores.groupby("generator", sort=True):
                if part.label.astype(str).nunique() >= 2:
                    report["per_generator"][str(generator)] = metric(
                        part, detector.threshold
                    )
        (args.output / "metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
