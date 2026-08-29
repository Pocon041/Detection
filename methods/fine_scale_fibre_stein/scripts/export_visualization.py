"""Export every visualizable fine-scale fibre Stein step as unlabelled PNGs."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F


METHOD_ROOT = Path(__file__).resolve().parents[1]

from ..operator import extract_fine_scale_blocks, load_detector, score_blocks
from ..preprocessing import evaluation_tensor
from ..stein import (
    channel_log_probabilities,
    context_kernel,
    state_kernel_generator_observed,
    truncate_log_probability,
)


DEFAULT_OUTPUT = METHOD_ROOT / "visualizations_generated"
DISPLAY_SIZE = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def pil_inputs(path: Path) -> dict[str, Image.Image]:
    with Image.open(path) as source:
        original = source.convert("RGB")
        oriented = ImageOps.exif_transpose(source).convert("RGB")
    scale = DISPLAY_SIZE / min(oriented.size)
    resized = oriented.resize(
        (
            max(DISPLAY_SIZE, round(oriented.width * scale)),
            max(DISPLAY_SIZE, round(oriented.height * scale)),
        ),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - DISPLAY_SIZE) // 2
    top = (resized.height - DISPLAY_SIZE) // 2
    canonical = resized.crop(
        (left, top, left + DISPLAY_SIZE, top + DISPLAY_SIZE)
    )
    return {
        "original": original,
        "oriented": oriented,
        "resized": resized,
        "canonical": canonical,
    }


def tensor_rgb_image(tensor: torch.Tensor) -> Image.Image:
    value = tensor.detach().cpu().float().clamp(0, 255)
    if value.ndim == 4:
        value = value[0]
    array = value.permute(1, 2, 0).numpy().round().astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def display_rgb(image: Image.Image, size: int = DISPLAY_SIZE) -> Image.Image:
    if image.size == (size, size):
        return image
    return image.resize((size, size), Image.Resampling.NEAREST)


def resize_field(array: np.ndarray, size: int = DISPLAY_SIZE) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(array, dtype=np.float32))[None, None]
    return F.interpolate(
        tensor, size=(size, size), mode="bilinear", align_corners=False
    )[0, 0].numpy()


def save_heatmap(array: np.ndarray, path: Path, cmap: str,
                 lower: float, upper: float) -> None:
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        upper = lower + 1e-12
    normalized = np.clip((resize_field(array) - lower) / (upper - lower), 0, 1)
    rgba = colormaps.get_cmap(cmap)(normalized, bytes=True)
    Image.fromarray(rgba[..., :3], mode="RGB").save(path)


def save_scalar(value: float, path: Path, lower: float, upper: float,
                cmap: str = "coolwarm") -> None:
    normalized = float(np.clip((value - lower) / (upper - lower), 0, 1))
    rgb = np.asarray(
        colormaps.get_cmap(cmap)(normalized, bytes=True)[:3], dtype=np.uint8
    )
    array = np.empty((DISPLAY_SIZE, DISPLAY_SIZE, 3), dtype=np.uint8)
    array[:] = rgb
    Image.fromarray(array, mode="RGB").save(path)


@torch.inference_mode()
def channel_local_maps(model, block, channel: int, channel_landmarks,
                       config) -> dict:
    logp = channel_log_probabilities(
        model.loss_fn, block.target, block.logits, channel,
        config.symbol_chunk,
    )
    truncated, invalid_mass, width = truncate_log_probability(
        logp, block.lower, block.upper, channel
    )
    height, image_width = truncated.shape[-2:]
    probability = truncated.exp().permute(0, 2, 3, 1).reshape(-1, 256)
    observed = block.target[:, channel].reshape(-1).long()
    observed_probability = probability.gather(1, observed[:, None]).squeeze(1)
    surprisal = -observed_probability.clamp_min(1e-300).log()

    whitened_parts = []
    raw_energy_parts = []
    inverse_root = channel_landmarks.inverse_root.to(probability.device).double()
    for start in range(0, len(observed), config.position_chunk):
        end = min(len(observed), start + config.position_chunk)
        pc = probability[start:end]
        yc = observed[start:end]
        generator = state_kernel_generator_observed(
            pc, yc, channel_landmarks.states,
            channel_landmarks.state_scale_squared,
        )
        context = context_kernel(pc.sqrt(), channel_landmarks)
        joint = generator * context
        raw_energy_parts.append(joint.square().sum(1).sqrt().float().cpu())
        whitened_parts.append((joint @ inverse_root).float().cpu())

    whitened = torch.cat(whitened_parts).double()
    total = whitened.sum(0)
    count = len(whitened)
    contribution = (
        whitened * (total[None] - whitened)
    ).sum(1) / (count * (count - 1.0))
    return {
        "invalid_mass": invalid_mass.reshape(height, image_width).float().cpu().numpy(),
        "width": width.reshape(height, image_width).float().cpu().numpy(),
        "surprisal": surprisal.reshape(height, image_width).float().cpu().numpy(),
        "raw_witness_energy": torch.cat(raw_energy_parts).reshape(
            height, image_width
        ).numpy(),
        "u_contribution": contribution.reshape(height, image_width).numpy(),
        "u_statistic": float(contribution.sum()),
    }


@torch.inference_mode()
def extract_sample(model, landmarks, path: Path, device: torch.device,
                   threshold: float) -> dict:
    image = evaluation_tensor(str(path), DISPLAY_SIZE).unsqueeze(0).to(device)
    blocks = extract_fine_scale_blocks(model, image)
    official = score_blocks(model, blocks, landmarks)

    input_255 = (image * 255.0).round()
    coarse = F.avg_pool2d(input_255, 2)
    phases = (
        input_255[:, :, 0::2, 0::2],
        input_255[:, :, 0::2, 1::2],
        input_255[:, :, 1::2, 0::2],
        input_255[:, :, 1::2, 1::2],
    )
    for stage in range(3):
        if not torch.equal(phases[stage], blocks[stage].target):
            raise RuntimeError(f"phase target mismatch at stage {stage}")
    reconstructed_fourth = 4.0 * coarse - sum(phases[:3])
    if not torch.equal(reconstructed_fourth, phases[3]):
        raise RuntimeError("deterministic fourth phase does not conserve block sum")

    stages = []
    for stage, (block, stage_landmarks) in enumerate(
        zip(blocks, landmarks.stages)
    ):
        channel_maps = [
            channel_local_maps(
                model, block, channel,
                stage_landmarks.channels[channel], landmarks.config,
            )
            for channel in range(3)
        ]
        stage_u = float(sum(item["u_statistic"] for item in channel_maps))
        if not np.isclose(
            stage_u, official.stage_u_statistics[stage], rtol=1e-5, atol=1e-14
        ):
            raise RuntimeError((stage, stage_u, official.stage_u_statistics[stage]))
        stages.append({
            "target": tensor_rgb_image(block.target),
            "lower": tensor_rgb_image(block.lower),
            "upper": tensor_rgb_image(block.upper),
            "width": np.mean([item["width"] for item in channel_maps], axis=0),
            "invalid_mass": np.mean(
                [item["invalid_mass"] for item in channel_maps], axis=0
            ),
            "surprisal": np.mean(
                [item["surprisal"] for item in channel_maps], axis=0
            ),
            "raw_witness_energy": np.mean(
                [item["raw_witness_energy"] for item in channel_maps], axis=0
            ),
            "u_contribution": np.sum(
                [item["u_contribution"] for item in channel_maps], axis=0
            ),
            "u_statistic": stage_u,
        })
        del channel_maps
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aligned = np.zeros((DISPLAY_SIZE, DISPLAY_SIZE), dtype=np.float64)
    aligned[0::2, 0::2] = stages[0]["u_contribution"]
    aligned[0::2, 1::2] = stages[1]["u_contribution"]
    aligned[1::2, 0::2] = stages[2]["u_contribution"]
    score = float(sum(stage["u_statistic"] for stage in stages))
    if not np.isclose(score, official.score, rtol=1e-5, atol=1e-14):
        raise RuntimeError((score, official.score))
    return {
        "inputs": pil_inputs(path),
        "pyramid_256": tensor_rgb_image(input_255),
        "condition_128": tensor_rgb_image(coarse),
        "phases": [tensor_rgb_image(value) for value in phases],
        "stages": stages,
        "aligned_u_contribution": aligned,
        "score": score,
        "threshold": threshold,
        "margin": score - threshold,
        "is_anomalous": bool(score >= threshold),
        "normalization_error": official.normalization_error,
        "stationarity_error": official.stationarity_error,
        "invalid_mass_mean": official.invalid_mass_mean,
        "invalid_mass_maximum": official.invalid_mass_maximum,
        "feasible_width_mean": official.feasible_width_mean,
        "feasible_width_minimum": official.feasible_width_minimum,
    }


def shared_bounds(samples: dict) -> dict:
    output = {}
    for key in ("width", "invalid_mass", "surprisal", "raw_witness_energy"):
        arrays = [
            stage[key].reshape(-1)
            for sample in samples.values() for stage in sample["stages"]
        ]
        values = np.concatenate(arrays)
        if key == "invalid_mass":
            lower, upper = 0.0, float(np.quantile(values, 0.99))
        else:
            lower, upper = np.quantile(values, [0.01, 0.99])
        output[key] = [float(lower), max(float(upper), float(lower) + 1e-12)]
    contributions = np.concatenate([
        stage["u_contribution"].reshape(-1)
        for sample in samples.values() for stage in sample["stages"]
    ] + [
        sample["aligned_u_contribution"].reshape(-1)
        for sample in samples.values()
    ])
    magnitude = max(float(np.quantile(np.abs(contributions), 0.995)), 1e-15)
    output["u_contribution"] = [-magnitude, magnitude]
    return output


def export_sample(name: str, sample: dict, bounds: dict,
                  output: Path) -> list[dict]:
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    files = []

    def save(step: int, slug: str, image: Image.Image, description: str) -> int:
        path = directory / f"{step:02d}_{slug}.png"
        image.save(path)
        files.append({"step": step, "file": path.name, "description": description})
        return step + 1

    inputs = sample["inputs"]
    step = 0
    step = save(step, "original_rgb", inputs["original"], "原始文件转换为 RGB")
    step = save(step, "exif_rgb", inputs["oriented"], "EXIF 方向修正后的 RGB")
    step = save(step, "lanczos_resized", inputs["resized"], "短边 Lanczos 缩放")
    step = save(step, "canonical_256", inputs["canonical"], "256×256 中心裁剪")
    step = save(step, "pyramid_256", sample["pyramid_256"], "SReC 256 输入层")
    step = save(
        step, "condition_128", display_rgb(sample["condition_128"]),
        "最细尺度的 128×128 条件层，最近邻放大显示",
    )
    phase_names = ("top_left", "top_right", "bottom_left", "bottom_right")
    for index, image in enumerate(sample["phases"]):
        description = (
            f"2×2 phase {index} 观察值"
            if index < 3 else "由块总和守恒确定的第四 phase"
        )
        step = save(
            step, f"phase{index}_{phase_names[index]}", display_rgb(image), description
        )

    for index, stage in enumerate(sample["stages"]):
        step = save(
            step, f"stage{index}_feasible_lower", display_rgb(stage["lower"]),
            f"阶段 {index} RGB 可行下界",
        )
        step = save(
            step, f"stage{index}_feasible_upper", display_rgb(stage["upper"]),
            f"阶段 {index} RGB 可行上界",
        )
        for key, cmap, label in (
            ("width", "viridis", "RGB 平均可行宽度"),
            ("invalid_mass", "magma", "RGB 平均 fibre 外概率质量"),
            ("surprisal", "magma", "RGB 平均可行条件惊讶"),
            ("raw_witness_energy", "viridis", "白化前 Stein witness 能量"),
            ("u_contribution", "coolwarm", "白化后局部 U 贡献"),
        ):
            lower, upper = bounds[key]
            path = directory / f"{step:02d}_stage{index}_{key}.png"
            save_heatmap(stage[key], path, cmap, lower, upper)
            files.append({
                "step": step,
                "file": path.name,
                "description": f"阶段 {index} {label}",
            })
            step += 1

    lower, upper = bounds["u_contribution"]
    path = directory / f"{step:02d}_aligned_u_contribution.png"
    save_heatmap(sample["aligned_u_contribution"], path, "coolwarm", lower, upper)
    files.append({
        "step": step,
        "file": path.name,
        "description": "三个预测 phase 对齐到 256 网格后的局部 U 贡献",
    })
    step += 1

    threshold = float(sample["threshold"])
    scalar_items = [
        ("stage0_u", sample["stages"][0]["u_statistic"], -threshold, threshold),
        ("stage1_u", sample["stages"][1]["u_statistic"], -threshold, threshold),
        ("stage2_u", sample["stages"][2]["u_statistic"], -threshold, threshold),
        ("fine_scale_score", sample["score"], -threshold, 2 * threshold),
        ("fine_scale_threshold", threshold, -threshold, 2 * threshold),
        ("threshold_margin", sample["margin"], -threshold, threshold),
    ]
    for slug, value, scalar_lower, scalar_upper in scalar_items:
        path = directory / f"{step:02d}_{slug}.png"
        save_scalar(float(value), path, scalar_lower, scalar_upper)
        files.append({"step": step, "file": path.name, "description": slug})
        step += 1

    decision = np.empty((DISPLAY_SIZE, DISPLAY_SIZE, 3), dtype=np.uint8)
    decision[:] = (
        np.asarray([220, 38, 38], dtype=np.uint8)
        if sample["is_anomalous"] else np.asarray([22, 163, 74], dtype=np.uint8)
    )
    step = save(
        step, "decision", Image.fromarray(decision, mode="RGB"),
        "Fine-Scale 真实阈值判断",
    )
    return files


def main() -> None:
    args = parse_args()
    for path in (args.fake, args.real):
        if not path.is_file():
            raise FileNotFoundError(path)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    detector = load_detector(device)
    model = detector.probability_model
    landmarks = detector.landmarks
    threshold = detector.threshold

    samples = {
        name: extract_sample(model, landmarks, path, device, threshold)
        for name, path in (("fake", args.fake), ("real", args.real))
    }
    bounds = shared_bounds(samples)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "fine-scale-feasible-fibre-complete-visualization-v1",
        "method": "Fine-Scale Feasible-Fibre Characteristic Stein",
        "device": str(device),
        "probability_checkpoint": "../../../weights/p4_adapted_state.pt",
        "landmarks": "../artifacts/fine_scale_landmarks.pt",
        "fine_scale_threshold": threshold,
        "shared_map_bounds": bounds,
        "samples": {},
    }
    paths = {"fake": args.fake, "real": args.real}
    for name, sample in samples.items():
        files = export_sample(name, sample, bounds, args.output)
        manifest["samples"][name] = {
            "source_path": str(paths[name].resolve()),
            "score": sample["score"],
            "threshold": sample["threshold"],
            "margin": sample["margin"],
            "is_anomalous": sample["is_anomalous"],
            "stage_u_statistics": [
                stage["u_statistic"] for stage in sample["stages"]
            ],
            "normalization_error": sample["normalization_error"],
            "stationarity_error": sample["stationarity_error"],
            "invalid_mass_mean": sample["invalid_mass_mean"],
            "invalid_mass_maximum": sample["invalid_mass_maximum"],
            "feasible_width_mean": sample["feasible_width_mean"],
            "feasible_width_minimum": sample["feasible_width_minimum"],
            "files": files,
        }
    (args.output / "metadata.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Fine-Scale Feasible-Fibre 可视化步骤索引",
        "",
        "_所有 PNG 都是单图无字输出；文字只保存在本索引中。_",
        "",
    ]
    for name in ("fake", "real"):
        lines.extend((f"## {name}", ""))
        for item in manifest["samples"][name]["files"]:
            lines.append(f"- `{name}/{item['file']}`：{item['description']}")
        lines.append("")
    (args.output / "STEPS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output.resolve()),
        "files_per_sample": len(manifest["samples"]["fake"]["files"]),
        "fake_score": manifest["samples"]["fake"]["score"],
        "real_score": manifest["samples"]["real"]["score"],
        "threshold": threshold,
        "fake_decision": manifest["samples"]["fake"]["is_anomalous"],
        "real_decision": manifest["samples"]["real"]["is_anomalous"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
