"""Real-only paired-scale calibration of SReC's conditional probability law.

The objective changes the probability model itself rather than fitting a
downstream anomaly classifier.  Two views derived from each real image share
one decoder.  Real source means of NLL-H are driven toward zero and paired
view gaps are made consistent while likelihood is preserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from p4_detector.operator import P4Calibration as PairedScaleCalibration
from p4_detector.srec_backend import load_srec


HERE = REPOSITORY_ROOT
BASE_WEIGHTS = HERE / "weights/srec_openimages.pth"


def load_openimages_srec(device: torch.device,
                         adapted_checkpoint: Path | None = None):
    model = load_srec(device, BASE_WEIGHTS, adapted_checkpoint)
    return model, adapted_checkpoint or BASE_WEIGHTS


def stable_rank(path: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{Path(path).resolve()}".encode()).hexdigest()


def source_split(frame: pd.DataFrame, train_per_source: int,
                 val_per_source: int, seed: int):
    train, validation = [], []
    for _, group in frame.groupby("source", sort=True):
        ranked = group.assign(
            _rank=group.path.map(lambda value: stable_rank(str(value), seed))
        ).sort_values("_rank").drop(columns="_rank")
        train.append(ranked.iloc[:train_per_source])
        validation.append(
            ranked.iloc[train_per_source:train_per_source + val_per_source]
        )
    return pd.concat(train, ignore_index=True), pd.concat(validation, ignore_index=True)


def safe_entropy_variance(loss, target, logits, symbol_chunk: int = 32):
    """Differentiable exact entropy for the sampled training distributions."""
    _, weights, means, log_scales, _ = loss._extract_non_shared(target, logits)
    log_weights = torch.log_softmax(weights, dim=2).unsqueeze(3)
    means = means.unsqueeze(3)
    log_scales = log_scales.unsqueeze(3)
    entropy = torch.zeros_like(target)
    second = torch.zeros_like(target)
    for start in range(0, 256, symbol_chunk):
        symbols = torch.arange(
            start, min(256, start + symbol_chunk),
            device=target.device, dtype=target.dtype,
        ).view(1, 1, 1, -1, 1, 1)
        log_probability = torch.logsumexp(
            log_weights + loss.log_cdf(symbols, symbols, means, log_scales),
            dim=2,
        )
        probability = log_probability.exp()
        information = -log_probability
        entropy += (probability * information).sum(dim=2)
        second += (probability * information.square()).sum(dim=2)
    return entropy, (second - entropy.square()).clamp_min(0)


class PairedRealDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, field_size: int, view_size: int,
                 seed: int) -> None:
        self.frame = frame.reset_index(drop=True)
        self.field_size = field_size
        self.view_size = view_size
        self.seed = seed
        self.epoch = 0
        names = sorted(self.frame.source.astype(str).unique())
        self.source_index = {name: index for index, name in enumerate(names)}

    def __len__(self) -> int:
        return len(self.frame)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int):
        record = self.frame.iloc[index]
        with Image.open(record.path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if min(image.size) < self.field_size:
            scale = self.field_size / min(image.size)
            image = image.resize((round(image.width * scale), round(image.height * scale)),
                                 Image.Resampling.LANCZOS)
        rng = random.Random(self.seed + self.epoch * len(self) + index)
        left = rng.randrange(image.width - self.field_size + 1)
        top = rng.randrange(image.height - self.field_size + 1)
        field = image.crop((left, top, left + self.field_size, top + self.field_size))
        offset = (self.field_size - self.view_size) // 2
        native = field.crop((offset, offset, offset + self.view_size, offset + self.view_size))
        canonical = field.resize((self.view_size, self.view_size), Image.Resampling.LANCZOS)
        if rng.random() < .5:
            native = ImageOps.mirror(native); canonical = ImageOps.mirror(canonical)
        def tensor(value: Image.Image) -> Tensor:
            array = np.asarray(value, dtype=np.float32) / 255.0
            return torch.from_numpy(array.copy()).permute(2, 0, 1)
        return tensor(canonical), tensor(native), self.source_index[str(record.source)]


class BalancedSourceBatchSampler(Sampler[list[int]]):
    """Yield one real image from every source in each optimization batch."""

    def __init__(self, dataset: PairedRealDataset, seed: int) -> None:
        self.groups: list[list[int]] = []
        for source in sorted(dataset.source_index.values()):
            indices = [index for index, value in enumerate(dataset.frame.source.astype(str))
                       if dataset.source_index[value] == source]
            self.groups.append(indices)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return min(map(len, self.groups))

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups = [group.copy() for group in self.groups]
        for group in groups:
            rng.shuffle(group)
        for position in range(len(self)):
            yield [group[position] for group in groups]


def sampled_multiscale_gap(model, image: Tensor, spatial_samples: int,
                           generator: torch.Generator, scale_count: int):
    bits = model(image * 255.0)
    bpsp = bits.get_total_bpsp(image.numel())
    entries = []
    for target, probability, _ in bits.probs:
        if probability is None:
            continue
        match = re.search(r"/(\d+)_\d+$", probability.name)
        if match is not None:
            entries.append((int(match.group(1)), target, probability.probs))
    selected = sorted({scale for scale, _, _ in entries}, reverse=True)[:scale_count]
    gaps = []
    for selected_scale in selected:
        gap_sum = torch.zeros(len(image), device=image.device, dtype=torch.float32)
        count = 0
        for scale, target, logits in entries:
            if scale != selected_scale:
                continue
            flat_target = target.flatten(2)
            flat_logits = logits.flatten(2)
            positions = torch.randperm(
                flat_target.shape[-1], generator=generator, device=image.device
            )[:min(spatial_samples, flat_target.shape[-1])]
            sampled_target = flat_target[:, :, positions].unsqueeze(2).float()
            sampled_logits = flat_logits[:, :, positions].unsqueeze(2).float()
            observed = model.loss_fn(sampled_target, sampled_logits)
            entropy, _ = safe_entropy_variance(
                model.loss_fn, sampled_target, sampled_logits, symbol_chunk=32)
            gap_sum = gap_sum + (observed - entropy).sum((1, 2, 3))
            count += observed[0].numel()
        gaps.append(gap_sum / max(count, 1))
    if len(gaps) != scale_count:
        raise RuntimeError(f"requested {scale_count} scales, found {len(gaps)}")
    slope01 = gaps[0] - gaps[1] if len(gaps) > 1 else torch.zeros_like(gaps[0])
    return bpsp, gaps[0], slope01


def grouped_calibration_loss(gap: Tensor, source: Tensor, reduction: str) -> Tensor:
    values = [gap[source == index].mean().square() for index in source.unique()]
    stacked = torch.stack(values)
    return stacked.max() if reduction == "max" else stacked.mean()


def sampled_frozen_p4_score(c_gap: Tensor, c_slope: Tensor,
                            n_slope: Tensor,
                            calibration: PairedScaleCalibration) -> Tensor:
    """Apply the exact frozen p4 scalar readout to sampled SReC moments."""

    canonical_score = (
        ((c_gap - calibration.canonical_gap_center)
         / calibration.canonical_gap_scale).abs()
        + ((c_slope - calibration.canonical_slope_center)
           / calibration.canonical_slope_scale).abs()
    )
    canonical_response = (
        canonical_score - calibration.canonical_score_center
    ) / calibration.canonical_score_scale
    native_response = (
        n_slope - calibration.native_slope_center
    ) / calibration.native_slope_scale
    return .5 * (canonical_response + native_response)


@torch.no_grad()
def teacher_p4_drift_gate(model, teacher, loader, device, spatial_samples: int,
                          seed: int, score_scales: int,
                          calibration: PairedScaleCalibration,
                          max_batches: int = 24) -> dict:
    """Measure full frozen-readout drift with aligned stochastic positions."""

    model.eval(); teacher.eval(); model_scores = []; teacher_scores = []
    generator = torch.Generator(device=device).manual_seed(seed)
    for batch, (canonical, native, _) in enumerate(loader):
        if batch >= max_batches:
            break
        canonical = canonical.to(device); native = native.to(device)
        state = generator.get_state()
        _, c_gap, c_slope = sampled_multiscale_gap(
            model, canonical, spatial_samples, generator, score_scales)
        _, n_gap, n_slope = sampled_multiscale_gap(
            model, native, spatial_samples, generator, score_scales)
        teacher_generator = torch.Generator(device=device)
        teacher_generator.set_state(state)
        _, tc_gap, tc_slope = sampled_multiscale_gap(
            teacher, canonical, spatial_samples, teacher_generator, score_scales)
        _, tn_gap, tn_slope = sampled_multiscale_gap(
            teacher, native, spatial_samples, teacher_generator, score_scales)
        model_scores.append(sampled_frozen_p4_score(
            c_gap, c_slope, n_slope, calibration).cpu())
        teacher_scores.append(sampled_frozen_p4_score(
            tc_gap, tc_slope, tn_slope, calibration).cpu())
    model_score = torch.cat(model_scores)
    teacher_score = torch.cat(teacher_scores)
    rmse = torch.sqrt(torch.mean((model_score - teacher_score).square()))
    teacher_scale = torch.std(teacher_score, unbiased=False).clamp_min(1e-6)
    return {
        "rmse": float(rmse),
        "teacher_scale": float(teacher_scale),
        "relative_rmse": float(rmse / teacher_scale),
        "score_correlation": float(np.corrcoef(
            model_score.numpy(), teacher_score.numpy())[0, 1]),
        "count": len(model_score),
    }


@torch.no_grad()
def real_gate(model, loader, device, spatial_samples: int, seed: int,
              scale_count: int,
              max_batches: int = 24) -> dict:
    model.eval(); nll, canonical_gap, native_gap, canonical_slope, native_slope, sources = [], [], [], [], [], []
    generator = torch.Generator(device=device).manual_seed(seed)
    for batch, (canonical, native, source) in enumerate(loader):
        if batch >= max_batches: break
        canonical = canonical.to(device); native = native.to(device)
        c_nll, c_gap, c_slope = sampled_multiscale_gap(
            model, canonical, spatial_samples, generator, scale_count)
        n_nll, n_gap, n_slope = sampled_multiscale_gap(
            model, native, spatial_samples, generator, scale_count)
        nll.append(float(.5 * (c_nll + n_nll))); canonical_gap.append(c_gap.cpu())
        native_gap.append(n_gap.cpu()); canonical_slope.append(c_slope.cpu())
        native_slope.append(n_slope.cpu()); sources.append(source)
    c = torch.cat(canonical_gap); n = torch.cat(native_gap)
    cs = torch.cat(canonical_slope); ns = torch.cat(native_slope); s = torch.cat(sources)
    means = {}
    for index in s.unique():
        mask = s == index
        means[str(int(index))] = {"canonical": float(c[mask].mean()),
                                  "native": float(n[mask].mean()),
                                  "canonical_slope": float(cs[mask].mean()),
                                  "native_slope": float(ns[mask].mean())}
    return {"mean_bpsp": float(np.mean(nll)),
            "worst_source_abs_gap": max(abs(item[key]) for item in means.values()
                                         for key in ("canonical", "native")),
            "worst_source_abs_slope": max(abs(item[key]) for item in means.values()
                                           for key in ("canonical_slope", "native_slope")),
            "paired_gap_rmse": float(torch.sqrt(torch.mean((c - n).square()))),
            "paired_slope_rmse": float(torch.sqrt(torch.mean((cs - ns).square()))),
            "source_gap_means": means}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "outputs/srec_paired_adapt_p0")
    parser.add_argument("--real-manifest", type=Path, required=True,
                        help="CSV with path, source and real-only rows")
    parser.add_argument("--train-role", default="",
                        help="Optional manifest role used only for training.")
    parser.add_argument("--validation-role", default="",
                        help="Optional disjoint manifest role used only for validation.")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Optional real-only SReC checkpoint to continue calibrating.")
    parser.add_argument("--train-per-source", type=int, default=128)
    parser.add_argument("--val-per-source", type=int, default=32)
    parser.add_argument("--field-size", type=int, default=256)
    parser.add_argument("--view-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--spatial-samples", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--calibration-weight", type=float, default=10.0)
    parser.add_argument("--pair-weight", type=float, default=5.0)
    parser.add_argument("--teacher-pair-weight", type=float, default=0.0,
                        help="Preserve the parent model's signed paired response.")
    parser.add_argument("--teacher-p4-weight", type=float, default=0.0,
                        help="Preserve the complete frozen p4 scalar response.")
    parser.add_argument("--teacher-pair-drift-fraction", type=float, default=.10,
                        help="Maximum validation response drift as a fraction of parent RMSE.")
    parser.add_argument("--slope-weight", type=float, default=1.0)
    parser.add_argument("--train-scales", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--score-scales", type=int, choices=(0, 1, 2, 3), default=0,
                        help="Scales used by calibration/trust scores; 0 uses train-scales.")
    parser.add_argument("--source-balanced", action="store_true")
    parser.add_argument("--calibration-reduction", choices=("mean", "max"), default="mean")
    parser.add_argument("--seed", type=int, default=20260816)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, parent = load_openimages_srec(device, args.checkpoint)
    score_scales = args.score_scales or args.train_scales
    if score_scales < args.train_scales:
        raise ValueError("score-scales cannot be smaller than train-scales")
    if args.teacher_p4_weight > 0 and score_scales < 2:
        raise ValueError("complete p4 trust requires at least two score scales")
    teacher = None
    if args.teacher_pair_weight > 0 or args.teacher_p4_weight > 0:
        if args.checkpoint is None:
            raise ValueError("teacher pair preservation requires --checkpoint")
        teacher, _ = load_openimages_srec(device, args.checkpoint)
        teacher.requires_grad_(False).eval()
    model.requires_grad_(False)
    for decoder in model.decs[-args.train_scales:]:
        decoder.requires_grad_(True)
    for upsampler in model.ctx_upsamplers[-args.train_scales:]:
        upsampler.requires_grad_(True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]

    real = pd.read_csv(args.real_manifest)
    real = real[real.path.map(lambda value: Path(str(value)).is_file())]
    if bool(args.train_role) != bool(args.validation_role):
        raise ValueError("train-role and validation-role must be specified together")
    if args.train_role:
        if "role" not in real:
            raise ValueError("role-based split requested but manifest has no role column")
        train = (real[real.role.astype(str) == args.train_role]
                 .groupby("source", sort=True, group_keys=False)
                 .head(args.train_per_source).reset_index(drop=True))
        validation = (real[real.role.astype(str) == args.validation_role]
                      .groupby("source", sort=True, group_keys=False)
                      .head(args.val_per_source).reset_index(drop=True))
    else:
        train, validation = source_split(
            real, args.train_per_source, args.val_per_source, args.seed)
    if set(train.path.astype(str)) & set(validation.path.astype(str)):
        raise RuntimeError("real training and validation paths overlap")
    train_counts = train.groupby("source").size()
    validation_counts = validation.groupby("source").size()
    if (len(train_counts) < 2 or not train_counts.nunique() == 1 or
            set(train_counts.index) != set(validation_counts.index) or
            not validation_counts.nunique() == 1):
        raise RuntimeError(
            f"unbalanced real split: train={train_counts.to_dict()}, "
            f"validation={validation_counts.to_dict()}")
    train.to_csv(args.output / "train_real.csv", index=False)
    validation.to_csv(args.output / "validation_real.csv", index=False)
    train_data = PairedRealDataset(train, args.field_size, args.view_size, args.seed)
    val_data = PairedRealDataset(validation, args.field_size, args.view_size, args.seed + 1)
    train_sampler = (BalancedSourceBatchSampler(train_data, args.seed)
                     if args.source_balanced else None)
    if train_sampler is None:
        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                                  num_workers=2, pin_memory=True, drop_last=True)
    else:
        train_loader = DataLoader(train_data, batch_sampler=train_sampler,
                                  num_workers=2, pin_memory=True)
    # ``source_split`` concatenates sources.  A sequential loader combined
    # with ``real_gate(max_batches=24)`` silently audited only the first source
    # whenever validation had more than 24 batches.  Balance validation just
    # like training so every audited batch contains every natural source.
    val_sampler = BalancedSourceBatchSampler(val_data, args.seed + 1)
    val_loader = DataLoader(val_data, batch_sampler=val_sampler,
                            num_workers=2, pin_memory=True)
    before = real_gate(model, val_loader, device, args.spatial_samples,
                       args.seed + 2, score_scales)
    frozen_p4 = PairedScaleCalibration.load()
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=1e-5)
    generator = torch.Generator(device=device).manual_seed(args.seed + 3)
    history = []; step = 0
    for epoch in range(args.epochs):
        train_data.set_epoch(epoch)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        bar = tqdm(train_loader, desc=f"paired real calibration {epoch + 1}/{args.epochs}")
        for canonical, native, source in bar:
            if step >= args.max_steps: break
            canonical = canonical.to(device); native = native.to(device); source = source.to(device)
            optimizer.zero_grad(set_to_none=True)
            sample_state = generator.get_state() if teacher is not None else None
            c_nll, c_gap, c_slope = sampled_multiscale_gap(
                model, canonical, args.spatial_samples, generator, score_scales)
            n_nll, n_gap, n_slope = sampled_multiscale_gap(
                model, native, args.spatial_samples, generator, score_scales)
            teacher_pair = torch.zeros((), device=device)
            teacher_p4 = torch.zeros((), device=device)
            if teacher is not None:
                teacher_generator = torch.Generator(device=device)
                teacher_generator.set_state(sample_state)
                with torch.no_grad():
                    _, tc_gap, tc_slope = sampled_multiscale_gap(
                        teacher, canonical, args.spatial_samples,
                        teacher_generator, score_scales)
                    _, tn_gap, tn_slope = sampled_multiscale_gap(
                        teacher, native, args.spatial_samples,
                        teacher_generator, score_scales)
                teacher_pair = (
                    ((c_gap - n_gap) - (tc_gap - tn_gap)).square().mean() +
                    args.slope_weight *
                    ((c_slope - n_slope) - (tc_slope - tn_slope)).square().mean())
                if args.teacher_p4_weight > 0:
                    student_score = sampled_frozen_p4_score(
                        c_gap, c_slope, n_slope, frozen_p4)
                    teacher_score = sampled_frozen_p4_score(
                        tc_gap, tc_slope, tn_slope, frozen_p4)
                    teacher_p4 = (student_score - teacher_score).square().mean()
            likelihood = .5 * (c_nll + n_nll)
            calibration = .5 * (
                grouped_calibration_loss(c_gap, source, args.calibration_reduction) +
                grouped_calibration_loss(n_gap, source, args.calibration_reduction))
            slope_calibration = .5 * (
                grouped_calibration_loss(c_slope, source, args.calibration_reduction) +
                grouped_calibration_loss(n_slope, source, args.calibration_reduction))
            pair = ((c_gap - n_gap).square().mean() +
                    args.slope_weight * (c_slope - n_slope).square().mean())
            calibration = calibration + args.slope_weight * slope_calibration
            loss = (likelihood + args.calibration_weight * calibration +
                    args.pair_weight * pair +
                    args.teacher_pair_weight * teacher_pair +
                    args.teacher_p4_weight * teacher_p4)
            loss.backward(); torch.nn.utils.clip_grad_norm_(trainable, 2.0); optimizer.step()
            step += 1
            history.append({"step": step, "loss": float(loss), "bpsp": float(likelihood),
                            "calibration": float(calibration), "pair": float(pair),
                            "teacher_pair": float(teacher_pair),
                            "teacher_p4": float(teacher_p4)})
            bar.set_postfix(loss=f"{float(loss):.3f}", gap=f"{float(calibration):.4f}")
        if step >= args.max_steps: break
    after = real_gate(model, val_loader, device, args.spatial_samples,
                      args.seed + 2, score_scales)
    if args.teacher_pair_weight > 0:
        relative_drift = abs(after["paired_gap_rmse"] - before["paired_gap_rmse"])
        pair_gate = relative_drift <= (
            args.teacher_pair_drift_fraction * before["paired_gap_rmse"])
    elif args.pair_weight > 0:
        pair_gate = after["paired_gap_rmse"] < before["paired_gap_rmse"]
    else:
        pair_gate = True
    p4_drift = None
    p4_gate = True
    if args.teacher_p4_weight > 0:
        p4_drift = teacher_p4_drift_gate(
            model, teacher, val_loader, device, args.spatial_samples,
            args.seed + 4, score_scales, frozen_p4)
        p4_gate = p4_drift["relative_rmse"] <= args.teacher_pair_drift_fraction
    gate = (after["mean_bpsp"] <= before["mean_bpsp"] + .01 and
            after["worst_source_abs_gap"] < before["worst_source_abs_gap"] and
            pair_gate and p4_gate and
            (score_scales == 1 or
             (after["worst_source_abs_slope"] < before["worst_source_abs_slope"] and
              (args.teacher_pair_weight <= 0 or
               abs(after["paired_slope_rmse"] - before["paired_slope_rmse"])
               <= args.teacher_pair_drift_fraction * before["paired_slope_rmse"]))))
    checkpoint = args.output / "srec_paired_adapt.pt"
    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    torch.save({"model": model.state_dict(), "parent": str(parent), "fit_fake_count": 0,
                "before": before, "after": after, "gate_passed": gate,
                "args": serializable_args}, checkpoint)
    report = {"status": "REAL_ONLY_GATE_PASSED" if gate else "REAL_ONLY_GATE_FAILED",
              "fit_fake_count": 0, "train_real_count": len(train),
              "validation_real_count": len(validation),
              "trainable_parameter_count": sum(p.numel() for p in trainable),
              "before": before, "after": after, "pair_gate": bool(pair_gate),
              "p4_gate": bool(p4_gate), "p4_drift": p4_drift,
              "history_tail": history[-10:],
              "checkpoint": str(checkpoint)}
    with (args.output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
