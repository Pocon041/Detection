"""Fit P7 on 2,048 real images and evaluate 500 fake images per generator."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
import torch
from tqdm import tqdm

from methods.fine_scale_fibre_stein.operator import extract_fine_scale_blocks
from methods.fine_scale_fibre_stein.preprocessing import evaluation_tensor
from methods.fine_scale_fibre_stein.srec_backend import load_srec
from methods.fine_scale_fibre_stein.stein import (
    channel_log_probabilities,
    deterministic_position_indices,
    load_landmarks,
    truncate_log_probability,
)

from ..analytic_bank import (
    DEFAULT_BRANCHES,
    fit_bank_from_records,
)
from ..calibration import (
    ANALYTIC_SCORE,
    BRANCH_COLUMNS,
    FINE_SCORE,
    NEURAL_RAW,
    PRIMARY_SCORE,
    attach_scores,
    fpr_report,
    source_threshold,
)
from ..frame import MinimaxBarkerFrameConfig, MinimaxNeuralBarkerFrame
from ..operator import P7Detector
from ..training import TrainingConfig, train_frame


METHOD_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = METHOD_ROOT.parents[1]
SOURCES = ("coco_train", "div2k_train_hr", "flickr2k_hr", "imagenet")
LOCAL_GENERATORS = {
    "imagenet_ai_0419_biggan": "biggan",
    "imagenet_ai_0419_vqdm": "vqdm",
    "imagenet_ai_0424_sdv5": "sdv5",
    "imagenet_ai_0424_wukong": "wukong",
    "imagenet_ai_0508_adm": "adm",
    "imagenet_glide": "glide",
    "imagenet_midjourney": "midjourney",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-pool", type=Path, required=True)
    parser.add_argument("--genimage-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fine-landmarks", type=Path,
        default=REPOSITORY_ROOT / (
            "methods/fine_scale_fibre_stein/artifacts/fine_scale_landmarks.pt"
        ),
    )
    parser.add_argument("--fit-per-source", type=int, default=512)
    parser.add_argument("--tail-per-source", type=int, default=128)
    parser.add_argument("--calibration-per-source", type=int, default=96)
    parser.add_argument("--heldout-per-source", type=int, default=64)
    parser.add_argument("--landmark-per-source", type=int, default=8)
    parser.add_argument("--positions-per-group", type=int, default=2)
    parser.add_argument("--train-contexts-per-source", type=int, default=4096)
    parser.add_argument("--audit-contexts-per-source", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--per-source-batch", type=int, default=16)
    parser.add_argument("--context-batch", type=int, default=1024)
    parser.add_argument("--test-per-generator", type=int, default=500)
    parser.add_argument("--test-real-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026083031)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--freeze-only", action="store_true")
    return parser.parse_args()


def stable_rank(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{value.lower()}".encode()).hexdigest()


def training_signature(roles: dict[str, pd.DataFrame], args) -> str:
    payload = {
        "fit": roles["network_fit"].path.astype(str).map(normalize_path).tolist(),
        "audit": roles["branch_tail"].path.astype(str).map(normalize_path).tolist(),
        "positions_per_group": args.positions_per_group,
        "train_contexts_per_source": args.train_contexts_per_source,
        "audit_contexts_per_source": args.audit_contexts_per_source,
        "epochs": args.epochs,
        "per_source_batch": args.per_source_batch,
        "seed": args.seed,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def detector_signature(neural, training_signature_value: str,
                       fine_landmarks: Path, context_batch: int) -> str:
    digest = hashlib.sha256(training_signature_value.encode())
    for name, value in sorted(neural.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    digest.update(str(fine_landmarks.resolve()).encode())
    digest.update(str(context_batch).encode())
    return digest.hexdigest()


def normalize_path(value: str | Path) -> str:
    return str(value).replace("/", "\\").lower()


def split_real_pool(frame: pd.DataFrame, args: argparse.Namespace):
    required = {"path", "source"}
    if not required.issubset(frame):
        raise ValueError(required - set(frame))
    frame = frame[frame.source.astype(str).isin(SOURCES)].copy()
    if "label" in frame and not frame.label.astype(str).str.lower().eq("real").all():
        raise ValueError("real pool contains non-real rows")
    if frame.path.astype(str).map(normalize_path).duplicated().any():
        raise ValueError("duplicate real paths")
    specifications = (
        ("network_fit", args.fit_per_source),
        ("branch_tail", args.tail_per_source),
        ("calibration", args.calibration_per_source),
        ("heldout", args.heldout_per_source),
    )
    required_count = sum(count for _, count in specifications)
    output = {role: [] for role, _ in specifications}
    for source in SOURCES:
        part = frame[frame.source.astype(str).eq(source)].copy()
        part["_rank"] = part.path.astype(str).map(
            lambda value: stable_rank(value, args.seed)
        )
        part = part.sort_values("_rank", kind="stable").reset_index(drop=True)
        if len(part) < required_count:
            raise RuntimeError(f"{source}: need {required_count}, found {len(part)}")
        start = 0
        for role, count in specifications:
            selected = part.iloc[start:start + count].drop(columns="_rank").copy()
            selected = selected.assign(
                role=role, label="real", generator="real",
                dataset="expanded_real_gate",
            )
            output[role].append(selected)
            start += count
    output = {
        role: pd.concat(parts, ignore_index=True) for role, parts in output.items()
    }
    paths = [normalize_path(path) for frame in output.values()
             for path in frame.path.astype(str)]
    if len(paths) != len(set(paths)):
        raise RuntimeError("real role overlap")
    if len(output["network_fit"]) < 2048:
        raise RuntimeError("P7 requires at least 2,048 network-fit real images")
    return output


def files_for(root: Path, local_name: str, directory: str) -> list[Path]:
    files = []
    for split in ("train", "val"):
        folder = root / local_name / split / directory
        if folder.is_dir():
            files.extend(path for path in folder.iterdir() if path.is_file())
    return files


def select_paths(paths: list[Path], count: int, seed: int) -> list[Path]:
    paths = sorted(paths, key=lambda path: stable_rank(str(path.resolve()), seed))
    if len(paths) < count:
        raise RuntimeError(f"requested {count} from {len(paths)}")
    return paths[:count]


def build_test_manifest(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    real_candidates = []
    for index, (local_name, generator) in enumerate(LOCAL_GENERATORS.items()):
        real_candidates.extend(files_for(args.genimage_root, local_name, "nature"))
        fake = select_paths(
            files_for(args.genimage_root, local_name, "ai"),
            args.test_per_generator, args.seed + 1000 + index,
        )
        rows.extend({
            "path": str(path.resolve()), "label": "fake",
            "generator": generator, "source": f"genimage_{generator}",
            "role": "test", "dataset": "genimage_tiny",
        } for path in fake)
    unique_real = {
        path.name.lower(): path.resolve()
        for path in sorted(real_candidates, key=normalize_path)
    }
    real = select_paths(
        list(unique_real.values()), args.test_real_count, args.seed + 2000
    )
    rows.extend({
        "path": str(path), "label": "real", "generator": "shared_real",
        "source": "genimage_shared_real", "role": "test",
        "dataset": "genimage_tiny",
    } for path in real)
    frame = pd.DataFrame(rows)
    if frame.path.astype(str).map(normalize_path).duplicated().any():
        raise RuntimeError("duplicate test paths")
    return frame


@torch.no_grad()
def extract_contexts(model, path: str, device: torch.device,
                     positions: int, seed: int):
    image = evaluation_tensor(path, 256).unsqueeze(0).to(device)
    blocks = extract_fine_scale_blocks(model, image)
    output = {name: [] for name in (
        "probability", "observed", "lower", "upper", "stage", "channel"
    )}
    for stage, block in enumerate(blocks):
        for channel in range(3):
            logp = channel_log_probabilities(
                model.loss_fn, block.target, block.logits, channel, 32
            )
            truncated, _, _ = truncate_log_probability(
                logp, block.lower, block.upper, channel
            )
            probability = truncated.exp().permute(0, 2, 3, 1).reshape(-1, 256)
            observed = block.target[:, channel].reshape(-1).long()
            lower = block.lower[:, channel].reshape(-1).long()
            upper = block.upper[:, channel].reshape(-1).long()
            index = deterministic_position_indices(
                len(observed), positions,
                f"{seed}|{path.lower()}|{stage}|{channel}",
            ).to(device)
            output["probability"].append(probability[index].half().cpu())
            output["observed"].append(observed[index].short().cpu())
            output["lower"].append(lower[index].short().cpu())
            output["upper"].append(upper[index].short().cpu())
            output["stage"].append(torch.full((positions,), stage, dtype=torch.int8))
            output["channel"].append(torch.full((positions,), channel, dtype=torch.int8))
    return {name: torch.cat(value) for name, value in output.items()}


def load_or_extract(model, frame, device, positions, seed, cache, description):
    paths = frame.path.astype(str).tolist()
    partial = cache.with_suffix(".partial.pt")
    records = []
    for candidate in (cache, partial):
        if candidate.is_file():
            saved = torch.load(candidate, map_location="cpu", weights_only=False)
            if (saved.get("paths") == paths and saved.get("positions") == positions
                    and saved.get("seed") == seed):
                records = saved["records"]
                if candidate == cache:
                    return records
                break
    for position, metadata in enumerate(tqdm(
        frame.iloc[len(records):].to_dict("records"), initial=len(records),
        total=len(frame), desc=description, unit="image", dynamic_ncols=True,
    ), start=len(records)):
        records.append({
            "metadata": metadata,
            "tensors": extract_contexts(
                model, str(metadata["path"]), device, positions, seed
            ),
        })
        if (position + 1) % 4 == 0 or position + 1 == len(frame):
            torch.save({
                "paths": paths, "positions": positions, "seed": seed,
                "records": records,
            }, partial)
    torch.save({
        "paths": paths, "positions": positions, "seed": seed,
        "records": records,
    }, cache)
    partial.unlink(missing_ok=True)
    return records


def choose_landmark_records(records, count, seed):
    output = []
    for source in SOURCES:
        part = [record for record in records
                if str(record["metadata"]["source"]) == source]
        part = sorted(part, key=lambda record: stable_rank(
            str(record["metadata"]["path"]), seed
        ))
        output.extend(part[:count])
    return output


def read_successes(path: Path):
    output = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    output[normalize_path(row["path"])] = row
    return output


@torch.no_grad()
def score_manifest(detector, frame, device, log_path, signature, description):
    signature_path = log_path.with_suffix(".signature.json")
    manifest_signature = hashlib.sha256(
        "|".join(frame.path.astype(str).map(normalize_path)).encode()
    ).hexdigest()
    expected = {"detector": signature, "manifest": manifest_signature}
    if signature_path.is_file():
        if json.loads(signature_path.read_text(encoding="utf-8")) != expected:
            raise RuntimeError(f"score signature mismatch: {log_path}")
    elif log_path.is_file() and log_path.stat().st_size:
        raise RuntimeError(f"unsigned existing score log: {log_path}")
    else:
        signature_path.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    completed = read_successes(log_path)
    with log_path.open("a", encoding="utf-8", buffering=1) as handle:
        for position, metadata in enumerate(tqdm(
            frame.to_dict("records"), desc=description, unit="image",
            dynamic_ncols=True,
        )):
            key = normalize_path(metadata["path"])
            if key in completed:
                continue
            row = {**metadata, "error": ""}
            try:
                with Image.open(metadata["path"]) as image:
                    row["original_width"], row["original_height"] = image.size
                    row["actual_format"] = str(image.format or "UNKNOWN").upper()
                result = detector.score_path(metadata["path"], device)
                row.update({
                    FINE_SCORE: result.fine_scale_score,
                    NEURAL_RAW: result.neural_u_statistic,
                    **{f"U_BARKER_{name}": value
                       for name, value in result.analytic_branch_scores.items()},
                    "stationarity_error": result.stationarity_error,
                    "normalization_error": result.normalization_error,
                    "conditional_count": result.conditional_count,
                })
                completed[key] = row
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"[:500]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (position + 1) % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    ordered = [completed[normalize_path(path)] for path in frame.path.astype(str)
               if normalize_path(path) in completed]
    if len(ordered) != len(frame):
        raise RuntimeError(f"incomplete scores {len(ordered)}/{len(frame)}; rerun")
    return pd.DataFrame(ordered)


def source_metric(frame, column, threshold=None):
    target = frame.label.astype(str).str.lower().eq("fake").to_numpy(int)
    score = frame[column].to_numpy(np.float64)
    report = {
        "auroc": float(roc_auc_score(target, score)),
        "ap": float(average_precision_score(target, score)),
    }
    if threshold is not None:
        prediction = score >= threshold
        report.update({
            "balanced_accuracy": float(balanced_accuracy_score(target, prediction)),
            "real_fpr": float(prediction[target == 0].mean()),
            "fake_tpr": float(prediction[target == 1].mean()),
        })
    return report


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print("[P7 1/7] Build four-source real-only roles", flush=True)
    roles = split_real_pool(pd.read_csv(args.real_pool), args)
    for role, frame in roles.items():
        frame.to_csv(args.output / f"{role}_manifest.csv", index=False)

    print("[P7 2/7] Extract/resume contexts and train neural frame", flush=True)
    probability_model = load_srec(device)
    fit_records = load_or_extract(
        probability_model, roles["network_fit"], device,
        args.positions_per_group, args.seed + 1,
        args.output / "network_fit_contexts.pt", "P7 network-fit real",
    )
    audit_records = load_or_extract(
        probability_model, roles["branch_tail"], device,
        args.positions_per_group, args.seed + 2,
        args.output / "branch_tail_contexts.pt", "P7 audit real",
    )
    training_config = TrainingConfig(
        epochs=args.epochs,
        contexts_per_source=args.train_contexts_per_source,
        audit_contexts_per_source=args.audit_contexts_per_source,
        per_source_batch=args.per_source_batch,
        seed=args.seed,
    )
    signature_value = training_signature(roles, args)
    model_path = args.output / "trained_frame.pt"
    if model_path.is_file():
        saved = torch.load(model_path, map_location="cpu", weights_only=False)
        if saved.get("signature") != signature_value:
            raise RuntimeError(
                "training artifact signature mismatch; choose a new output directory"
            )
        neural = MinimaxNeuralBarkerFrame(
            MinimaxBarkerFrameConfig(**saved["config"])
        ).to(device)
        neural.load_state_dict(saved["model"])
        bank = saved["bank"]
        training_audit = saved["training_audit"]
    else:
        neural, sources, before, after, history = train_frame(
            fit_records, audit_records, device, training_config
        )
        bank = fit_bank_from_records(
            choose_landmark_records(
                fit_records, args.landmark_per_source, args.seed + 3
            ), args.seed + 4,
        )
        training_audit = {
            "sources": sources, "before": before, "after": after,
            "history": history, "network_fit_image_count": len(fit_records),
            "audit_image_count": len(audit_records),
        }
        torch.save({
            "signature": signature_value,
            "config": neural.config.__dict__, "model": neural.state_dict(),
            "bank": bank, "training_audit": training_audit,
        }, model_path)
    fine_landmarks, _ = load_landmarks(args.fine_landmarks)
    detector = P7Detector(
        probability_model, fine_landmarks, bank, neural, args.context_batch
    ).to(device).eval()
    score_signature = detector_signature(
        neural, signature_value, args.fine_landmarks, args.context_batch
    )

    real_scores = {}
    for phase, role in enumerate(("branch_tail", "calibration", "heldout"), 3):
        print(f"[P7 {phase}/7] Score/resume {role} real", flush=True)
        real_scores[role] = score_manifest(
            detector, roles[role], device,
            args.output / f"{role}_scores.jsonl", score_signature,
            f"P7 {role} real",
        )
    reference = real_scores["branch_tail"]
    for role, frame in real_scores.items():
        attach_scores(frame, reference)
        frame.to_csv(args.output / f"{role}_scores.csv", index=False)
    threshold, source_thresholds = source_threshold(
        real_scores["calibration"], PRIMARY_SCORE
    )
    fine_threshold, _ = source_threshold(real_scores["calibration"], FINE_SCORE)
    heldout_fpr = fpr_report(real_scores["heldout"], PRIMARY_SCORE, threshold)
    before = training_audit["before"]
    after = training_audit["after"]
    maximum_stationarity = max(
        float(frame.stationarity_error.max()) for frame in real_scores.values()
    )
    gates = {
        "network_fit_at_least_2048": len(roles["network_fit"]) >= 2048,
        "audit_objective_improved": after["objective"] > before["objective"],
        "audit_weakest_power_improved": (
            after["weakest_eigenvalue"] > before["weakest_eigenvalue"]
        ),
        "stationarity_at_most_1e_12": maximum_stationarity <= 1e-12,
        "heldout_total_fpr_at_most_0_10": heldout_fpr["total"] <= 0.10,
        "heldout_each_source_fpr_at_most_0_20": (
            max(heldout_fpr["by_source"].values()) <= 0.20
        ),
    }
    status = "REAL_ONLY_GATE_PASSED" if all(gates.values()) else "REAL_ONLY_GATE_FAILED"
    protocol = {
        "status": status, "fit_fake_count": 0,
        "fake_rows_read_before_freeze": 0,
        "real_role_counts": {role: len(frame) for role, frame in roles.items()},
        "training_audit": training_audit,
        "trainable_parameter_count": sum(p.numel() for p in neural.parameters()),
        "threshold": threshold, "source_thresholds": source_thresholds,
        "fine_scale_threshold": fine_threshold,
        "heldout_fpr": heldout_fpr,
        "maximum_stationarity_error": maximum_stationarity,
        "gates": gates,
    }
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    if status != "REAL_ONLY_GATE_PASSED":
        print(json.dumps(protocol, indent=2))
        raise SystemExit("real-only gate failed before fake access")
    if args.freeze_only:
        print(json.dumps(protocol, indent=2)); return

    print("[P7 6/7] Real gate passed; build 500-shared-real test", flush=True)
    test = build_test_manifest(args)
    test.to_csv(args.output / "test_manifest.csv", index=False)
    print(f"[P7 7/7] Score/resume {len(test)} unique test images", flush=True)
    scores = score_manifest(
        detector, test, device, args.output / "test_scores.jsonl",
        score_signature,
        "P7 GenImage-Tiny",
    )
    attach_scores(scores, reference)
    scores.to_csv(args.output / "test_scores.csv", index=False)
    shared_real = scores[scores.label.astype(str).str.lower().eq("real")]
    columns = (PRIMARY_SCORE, NEURAL_RAW, ANALYTIC_SCORE, FINE_SCORE)
    metrics = {
        "per_generator": {},
        "shared_real_count": len(shared_real),
        "fake_count": int(scores.label.astype(str).str.lower().eq("fake").sum()),
    }
    for generator, fake in scores[
        scores.label.astype(str).str.lower().eq("fake")
    ].groupby("generator", sort=True):
        part = pd.concat([shared_real, fake], ignore_index=True)
        metrics["per_generator"][str(generator)] = {
            column: source_metric(
                part, column,
                threshold if column == PRIMARY_SCORE else (
                    fine_threshold if column == FINE_SCORE else None
                ),
            ) for column in columns
        }
    report = {
        "status": "COMPLETE_REAL_GATED", "fit_fake_count": 0,
        "real_only_freeze": protocol, "test_count": len(scores),
        "metrics": metrics,
        "development_disclosure": (
            "GenImage-Tiny real/fake formats and preprocessing supports remain "
            "confounded; use a matched untouched cohort for confirmation."
        ),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
