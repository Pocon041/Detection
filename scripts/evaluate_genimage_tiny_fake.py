"""Score every fake image in GenImage-Tiny with the frozen p4 detector.

The run is resumable.  Each completed image is appended immediately to
``scores.jsonl``; restarting the same command skips successful paths and
retries failed paths.  Because the requested manifest contains fake images
only, the report contains score distributions and fake TPR at the frozen
real-only threshold, but intentionally does not report AUROC/AP/bACC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from p4_detector import load_p4_detector
from p4_detector.preprocessing import canonical_tensor, native_tensor


HERE = REPOSITORY_ROOT
DEFAULT_ROOT = Path(r"D:\Genimage-Tiny")
DEFAULT_OUTPUT = HERE / "outputs/p4_genimage_tiny_all_fake"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
GENERATOR_DIRECTORIES = {
    "imagenet_ai_0419_biggan": "biggan",
    "imagenet_ai_0419_vqdm": "vqdm",
    "imagenet_ai_0424_sdv5": "sdv5",
    "imagenet_ai_0424_wukong": "wukong",
    "imagenet_ai_0508_adm": "adm",
    "imagenet_glide": "glide",
    "imagenet_midjourney": "midjourney",
}


def image_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path.resolve()
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def build_manifest(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for directory_name, generator in GENERATOR_DIRECTORIES.items():
        generator_root = root / directory_name
        for split in ("train", "val"):
            for path in image_paths(generator_root / split / "ai"):
                rows.append({
                    "path": str(path),
                    "label": "fake",
                    "generator": generator,
                    "split": split,
                    "top_directory": directory_name,
                })
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"no fake images found under {root}")
    if frame.path.astype(str).duplicated().any():
        duplicates = frame.loc[frame.path.astype(str).duplicated(), "path"].head().tolist()
        raise RuntimeError(f"duplicate fake paths in manifest: {duplicates}")
    return frame.sort_values(["generator", "split", "path"]).reset_index(drop=True)


def load_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and row.get("path"):
                    rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("path", keep="last").reset_index(drop=True)


def successful_paths(log: pd.DataFrame) -> set[str]:
    if log.empty or "error" not in log:
        return set()
    valid = log.error.fillna("").astype(str).eq("")
    return set(log.loc[valid, "path"].astype(str))


def prepare_views(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    return canonical_tensor(path, 256), native_tensor(path, 256)


@torch.inference_mode()
def score_prepared(operator, prepared: list[tuple[torch.Tensor, torch.Tensor]],
                   device: torch.device) -> list[float]:
    canonical = torch.stack([item[0] for item in prepared]).to(device, non_blocking=True)
    native = torch.stack([item[1] for item in prepared]).to(device, non_blocking=True)
    score = operator(canonical, native)
    return [float(value) for value in score.detach().cpu().reshape(-1)]


def chunks(records: list[dict], size: int) -> Iterable[list[dict]]:
    for start in range(0, len(records), size):
        yield records[start : start + size]


def score_one(operator, record: dict, device: torch.device) -> dict:
    row = dict(record)
    try:
        prepared = [prepare_views(str(row["path"]))]
        row["score_p4"] = score_prepared(operator, prepared, device)[0]
        row["error"] = ""
    except Exception as error:  # Preserve the path and continue the long run.
        row["score_p4"] = None
        row["error"] = f"{type(error).__name__}: {error}"[:500]
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return row


def batch_equivalence_audit(operator, records: list[dict], device: torch.device,
                            tolerance: float = 1e-5) -> dict:
    """Prove batching does not change p4 scores before the full run."""

    if len(records) < 2:
        return {"status": "SKIPPED", "reason": "fewer than two records"}
    prepared = [prepare_views(str(records[index]["path"])) for index in range(2)]
    individual = [score_prepared(operator, [item], device)[0] for item in prepared]
    batched = score_prepared(operator, prepared, device)
    maximum_error = float(np.max(np.abs(np.asarray(individual) - np.asarray(batched))))
    report = {
        "status": "PASSED" if maximum_error <= tolerance else "FAILED",
        "tolerance": tolerance,
        "maximum_absolute_error": maximum_error,
        "individual": individual,
        "batched": batched,
    }
    return report


def distribution_summary(frame: pd.DataFrame, threshold: float) -> dict:
    score = frame.score_p4.to_numpy(np.float64)
    return {
        "count": int(len(frame)),
        "mean": float(np.mean(score)),
        "standard_deviation": float(np.std(score)),
        "minimum": float(np.min(score)),
        "q05": float(np.quantile(score, 0.05)),
        "q25": float(np.quantile(score, 0.25)),
        "median": float(np.median(score)),
        "q75": float(np.quantile(score, 0.75)),
        "q95": float(np.quantile(score, 0.95)),
        "maximum": float(np.max(score)),
        "frozen_threshold": float(threshold),
        "fake_tpr_at_frozen_real95": float((score >= threshold).mean()),
    }


def write_reports(output: Path, manifest: pd.DataFrame, log_path: Path,
                  threshold: float, checkpoint: object,
                  batch_audit: dict, requested_batch_size: int,
                  effective_batch_size: int, started_at: float) -> dict:
    log = load_jsonl(log_path)
    if log.empty:
        valid = pd.DataFrame(columns=[*manifest.columns, "score_p4", "error"])
        errors = valid.copy()
    else:
        merged = manifest.merge(
            log[[column for column in ("path", "score_p4", "error") if column in log]],
            on="path", how="left", validate="one_to_one",
        )
        error_text = merged.error.fillna("").astype(str)
        valid = merged[error_text.eq("") & merged.score_p4.notna()].copy()
        errors = merged[error_text.ne("")].copy()
    valid.to_csv(output / "scores.csv", index=False)
    errors.to_csv(output / "errors.csv", index=False)

    metrics = {
        "status": "COMPLETE" if len(valid) == len(manifest) else "INCOMPLETE",
        "scope": "all fake images currently present in GenImage-Tiny",
        "auroc": None,
        "auroc_note": "fake-only evaluation; real images are required for AUROC/AP/bACC",
        "threshold": float(threshold),
        "overall": distribution_summary(valid, threshold) if len(valid) else None,
        "per_generator": {},
        "per_split": {},
    }
    for generator, part in valid.groupby("generator", sort=True):
        metrics["per_generator"][str(generator)] = distribution_summary(part, threshold)
    for split, part in valid.groupby("split", sort=True):
        metrics["per_split"][str(split)] = distribution_summary(part, threshold)
    with (output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    expected = {
        f"{generator}/{split}": 2000 if split == "train" else 500
        for generator in sorted(GENERATOR_DIRECTORIES.values())
        for split in ("train", "val")
    }
    observed = {
        f"{generator}/{split}": int(count)
        for (generator, split), count in manifest.groupby(["generator", "split"]).size().items()
    }
    audit = {
        "status": metrics["status"],
        "manifest_count": int(len(manifest)),
        "expected_current_count": 17500,
        "manifest_matches_expected_current_layout": observed == expected,
        "expected_generator_split_counts": expected,
        "observed_generator_split_counts": observed,
        "successful_count": int(len(valid)),
        "error_count": int(len(errors)),
        "remaining_count": int(len(manifest) - len(valid)),
        "fit_fake_count": 0,
        "method_selection_used_fake": False,
        "checkpoint": str(checkpoint),
        "requested_batch_size": int(requested_batch_size),
        "effective_batch_size": int(effective_batch_size),
        "batch_equivalence": batch_audit,
        "elapsed_seconds_current_invocation": float(time.time() - started_at),
    }
    with (output / "audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0,
                        help="Score only the first N paths; intended for smoke tests.")
    parser.add_argument("--manifest-only", action="store_true",
                        help="Build and audit the manifest without loading p4.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    started_at = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args.root.resolve())
    full_manifest_count = len(manifest)
    if args.limit > 0:
        manifest = manifest.head(args.limit).copy()
    manifest.to_csv(args.output / "manifest.csv", index=False)
    print(json.dumps({
        "root": str(args.root.resolve()),
        "full_fake_manifest_count": full_manifest_count,
        "current_run_manifest_count": len(manifest),
        "counts": {
            f"{generator}/{split}": int(count)
            for (generator, split), count in manifest.groupby(["generator", "split"]).size().items()
        },
    }, ensure_ascii=False, indent=2))
    if args.manifest_only:
        return

    log_path = args.output / "scores.jsonl"
    existing = load_jsonl(log_path)
    done = successful_paths(existing)
    remaining = manifest[~manifest.path.astype(str).isin(done)].to_dict("records")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    operator = load_p4_detector(device)
    checkpoint = HERE / "weights/p4_adapted_state.pt"
    batch_audit = batch_equivalence_audit(operator, remaining or manifest.to_dict("records"), device)
    effective_batch_size = args.batch_size
    if args.batch_size > 1 and batch_audit.get("status") != "PASSED":
        # Historical p4 full evaluation is explicitly bs1.  SReC can exhibit
        # small cross-item batch dependence, so fidelity takes precedence over
        # throughput and the full run falls back automatically.
        effective_batch_size = 1
    threshold = float(operator.calibration.threshold)
    print(json.dumps({
        "device": str(device),
        "checkpoint": str(checkpoint),
        "frozen_threshold": threshold,
        "already_complete": len(done & set(manifest.path.astype(str))),
        "remaining": len(remaining),
        "requested_batch_size": args.batch_size,
        "effective_batch_size": effective_batch_size,
        "batch_equivalence": batch_audit,
    }, ensure_ascii=False, indent=2))

    success = error_count = 0
    with log_path.open("a", encoding="utf-8", buffering=1) as handle:
        progress = tqdm(total=len(remaining), desc="p4 GenImage-Tiny all fake", unit="image")
        for batch_records in chunks(remaining, effective_batch_size):
            try:
                prepared = [prepare_views(str(record["path"])) for record in batch_records]
                scores = score_prepared(operator, prepared, device)
                rows = []
                for record, score in zip(batch_records, scores):
                    row = dict(record)
                    row.update({"score_p4": score, "error": ""})
                    rows.append(row)
                    success += 1
            except Exception:
                # Isolate corrupt/small files and recover automatically from a
                # possible CUDA OOM without discarding the whole batch.
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                rows = [score_one(operator, record, device) for record in batch_records]
                success += sum(not row["error"] for row in rows)
                error_count += sum(bool(row["error"]) for row in rows)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            progress.update(len(batch_records))
            elapsed = max(time.time() - started_at, 1e-9)
            progress.set_postfix(
                rate=f"{(success + error_count) / elapsed:.2f}/s",
                errors=error_count,
            )
        progress.close()

    audit = write_reports(
        args.output, manifest, log_path, threshold, checkpoint,
        batch_audit, args.batch_size, effective_batch_size, started_at,
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
