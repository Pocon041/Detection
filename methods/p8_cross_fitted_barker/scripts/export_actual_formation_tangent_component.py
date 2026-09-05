"""Export an annotation-free formation-tangent component from actual P8 data.

Every raster and curve in the output is deterministic: the source crop, 2x2
RGB block, three conditional PMFs, observed states, feasible supports, and the
post-orthogonalization mean/energy tangents all come from the audited Flickr2K
harbour example used by the P8 overview.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / (
    "methods/p8_cross_fitted_barker/visualizations_method_overview_actual/"
    "srec_figure_data.json"
)
DEFAULT_OUTPUT = ROOT / (
    "methods/p8_cross_fitted_barker/visualizations_method_overview_clean/"
    "formation_tangent_actual_component"
)

VIOLET = "#6F4DD5"
VIOLET_LIGHT = "#B9A7EC"
BLUE = "#0072B2"
AMBER = "#E69F00"
TEAL = "#2A8A84"
INK = "#26313D"
PMF_FILL = "#CBC5E8"
GRID = "#FFFFFF"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def evaluation_array(path: str | Path, size: int = 256) -> np.ndarray:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    scale = size / min(width, height)
    resized = image.resize(
        (max(size, round(width * scale)), max(size, round(height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - size) // 2
    top = (resized.height - size) // 2
    return np.asarray(
        resized.crop((left, top, left + size, top + size)),
        dtype=np.float64,
    ) / 255.0


def actual_formation_tangent(
    probability: np.ndarray, lower: int, upper: int
) -> np.ndarray:
    p = np.asarray(probability, dtype=np.float64)
    p = p / max(float(p.sum()), 1e-300)
    state = np.arange(256, dtype=np.float64)
    coordinate = 2.0 * (state - lower) / max(upper - lower, 1) - 1.0
    raw = np.stack((coordinate, coordinate**2), axis=1)
    support = p > 0
    raw[~support] = 0.0
    raw -= np.sum(p[:, None] * raw, axis=0, keepdims=True)
    first = raw[:, 0]
    first_scale = np.sqrt(np.sum(p * first**2))
    first_basis = first / max(first_scale, 1e-20)
    if first_scale <= 1e-12:
        first_basis[:] = 0.0
    second = raw[:, 1]
    projection = np.sum(p * first_basis * second)
    second_residual = second - projection * first_basis
    second_scale = np.sqrt(np.sum(p * second_residual**2))
    second_basis = second_residual / max(second_scale, 1e-20)
    if second_scale <= 1e-12:
        second_basis[:] = 0.0
    basis = np.stack((first_basis, second_basis), axis=1)
    basis[~support] = 0.0
    return basis


def add_arrow(fig: plt.Figure, start: tuple[float, float], end: tuple[float, float]):
    arrow = FancyArrowPatch(
        start,
        end,
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.35,
        color=VIOLET,
        alpha=0.9,
        zorder=20,
    )
    fig.add_artist(arrow)


def draw_actual_block(ax: plt.Axes, block: np.ndarray, stage: int) -> None:
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    active = ((0, 0), (0, 1), (1, 0))[stage]
    completed = set(((0, 0), (0, 1), (1, 0))[:stage])
    for row in range(2):
        for column in range(2):
            color = np.clip(block[row, column] / 255.0, 0.0, 1.0)
            ax.add_patch(Rectangle(
                (column, row), 1, 1,
                facecolor=color,
                edgecolor=GRID,
                linewidth=2.2,
                joinstyle="round",
                zorder=2,
            ))
            if (row, column) in completed:
                ax.add_patch(Rectangle(
                    (column + 0.035, row + 0.035), 0.93, 0.93,
                    fill=False,
                    edgecolor=VIOLET_LIGHT,
                    linewidth=2.0,
                    alpha=0.8,
                    zorder=3,
                ))
            if (row, column) == active:
                ax.add_patch(Rectangle(
                    (column + 0.025, row + 0.025), 0.95, 0.95,
                    facecolor=VIOLET,
                    alpha=0.23,
                    edgecolor=VIOLET,
                    linewidth=3.4,
                    zorder=4,
                ))
            if (row, column) == (1, 1):
                ax.add_patch(Rectangle(
                    (column + 0.055, row + 0.055), 0.89, 0.89,
                    fill=False,
                    edgecolor=TEAL,
                    linewidth=2.1,
                    linestyle=(0, (3.0, 2.0)),
                    alpha=0.9,
                    zorder=5,
                ))


def draw_actual_tangent(
    ax: plt.Axes,
    probability: np.ndarray,
    tangent: np.ndarray,
    observed: int,
    color: str,
    global_limit: float,
) -> None:
    state = np.arange(256)
    support = probability > 0
    ax.set_xlim(0, 255)
    ax.set_ylim(-1.10 * global_limit, 1.10 * global_limit)
    ax.axis("off")
    ax.axhline(0.0, color=INK, linewidth=0.65, alpha=0.20, zorder=1)
    scaled_probability = probability / max(float(probability.max()), 1e-30)
    pmf_height = 0.52 * global_limit
    ax.fill_between(
        state,
        0.0,
        scaled_probability * pmf_height,
        where=support,
        color=PMF_FILL,
        alpha=0.42,
        linewidth=0.0,
        zorder=2,
    )
    masked = np.where(support, tangent, np.nan)
    ax.plot(
        state,
        masked,
        color=color,
        linewidth=2.15,
        solid_capstyle="round",
        zorder=4,
    )
    if support[observed] and np.isfinite(masked[observed]):
        ax.scatter(
            [observed], [masked[observed]],
            s=24,
            facecolor="white",
            edgecolor=color,
            linewidth=1.5,
            zorder=5,
        )


def save_figure(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        base.with_suffix(".png"),
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.025,
    )
    fig.savefig(
        base.with_suffix(".pdf"),
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.025,
    )
    fig.savefig(
        base.with_suffix(".svg"),
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.025,
    )


def export_individual_components(
    output: Path,
    block: np.ndarray,
    probabilities: list[np.ndarray],
    tangents: list[np.ndarray],
    stages: list[dict],
    mean_limit: float,
    energy_limit: float,
) -> dict:
    files = {"blocks": [], "functions": []}
    for stage_index in range(3):
        block_base = output / "blocks" / (
            f"{stage_index + 1:02d}_stage{stage_index + 1}_actual_2x2_no_text"
        )
        fig = plt.figure(figsize=(2.0, 2.0), facecolor="none")
        ax = fig.add_axes((0.015, 0.015, 0.97, 0.97))
        draw_actual_block(ax, block, stage_index)
        save_figure(fig, block_base)
        plt.close(fig)
        files["blocks"].append(str(block_base.with_suffix(".png")))

        for tangent_index, (name, color, limit) in enumerate((
            ("mean", BLUE, mean_limit),
            ("energy", AMBER, energy_limit),
        )):
            function_base = output / "functions" / (
                f"{2 * stage_index + tangent_index + 1:02d}_stage"
                f"{stage_index + 1}_{name}_actual_no_text"
            )
            fig = plt.figure(figsize=(3.4, 1.55), facecolor="none")
            ax = fig.add_axes((0.015, 0.04, 0.97, 0.92))
            draw_actual_tangent(
                ax,
                probabilities[stage_index],
                tangents[stage_index][:, tangent_index],
                int(stages[stage_index]["observed"]),
                color,
                limit,
            )
            save_figure(fig, function_base)
            plt.close(fig)
            files["functions"].append(str(function_base.with_suffix(".png")))
    return files


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.data.read_text(encoding="utf-8"))
    image = evaluation_array(data["image"], 256)
    row, column = map(int, data["spatial_index_128"])
    block = np.asarray(data["fine_block_rgb"], dtype=np.float64)

    probabilities = []
    tangents = []
    for stage in data["stages"]:
        probability = np.asarray(stage["probability"], dtype=np.float64)
        tangent = actual_formation_tangent(
            probability, int(stage["lower"]), int(stage["upper"])
        )
        probabilities.append(probability)
        tangents.append(tangent)
    mean_limit = max(float(np.abs(value[:, 0]).max()) for value in tangents)
    energy_limit = max(float(np.abs(value[:, 1]).max()) for value in tangents)

    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.8,
    })
    component_files = export_individual_components(
        args.output,
        block,
        probabilities,
        tangents,
        data["stages"],
        mean_limit,
        energy_limit,
    )
    fig = plt.figure(figsize=(12.0, 4.4), facecolor="none")

    # Actual harbour crop and the exact block locator.
    source_ax = fig.add_axes((0.018, 0.205, 0.225, 0.61), zorder=2)
    source_ax.imshow(image)
    source_ax.axis("off")
    locator = Rectangle(
        (2 * column - 5.5, 2 * row - 5.5),
        13.0,
        13.0,
        fill=False,
        edgecolor=AMBER,
        linewidth=2.2,
        zorder=5,
    )
    source_ax.add_patch(locator)
    for spine in source_ax.spines.values():
        spine.set_visible(False)

    centers = (0.375, 0.625, 0.875)
    add_arrow(fig, (0.245, 0.69), (0.302, 0.69))
    add_arrow(fig, (0.455, 0.79), (0.535, 0.79))
    add_arrow(fig, (0.705, 0.79), (0.785, 0.79))
    for stage_index, center in enumerate(centers):
        block_ax = fig.add_axes((center - 0.062, 0.635, 0.124, 0.285), zorder=4)
        draw_actual_block(block_ax, block, stage_index)
        mean_ax = fig.add_axes((center - 0.092, 0.345, 0.184, 0.205), zorder=3)
        energy_ax = fig.add_axes((center - 0.092, 0.075, 0.184, 0.205), zorder=3)
        stage = data["stages"][stage_index]
        draw_actual_tangent(
            mean_ax,
            probabilities[stage_index],
            tangents[stage_index][:, 0],
            int(stage["observed"]),
            BLUE,
            mean_limit,
        )
        draw_actual_tangent(
            energy_ax,
            probabilities[stage_index],
            tangents[stage_index][:, 1],
            int(stage["observed"]),
            AMBER,
            energy_limit,
        )

    base = args.output / "P8_ACTUAL_FORMATION_TANGENTS_NO_TEXT"
    save_figure(fig, base)
    plt.close(fig)

    metadata = {
        "protocol": "actual-formation-tangent-component-v1",
        "annotation_free": True,
        "source_image": data["image"],
        "scale_transition": data["scale_transition"],
        "spatial_index_128": data["spatial_index_128"],
        "fine_block_rgb": data["fine_block_rgb"],
        "channel": data["channel"],
        "predicted_phases": data["predicted_phases"],
        "derived_phase": data["derived_phase"],
        "stages": [
            {
                "stage": stage["stage"],
                "observed": stage["observed"],
                "lower": stage["lower"],
                "upper": stage["upper"],
                "probability": stage["probability"],
                "formation_tangent_post_orthogonalization": tangents[index].tolist(),
            }
            for index, stage in enumerate(data["stages"])
        ],
        "display": {
            "mean_global_abs_limit": mean_limit,
            "energy_global_abs_limit": energy_limit,
            "pmf_fill_normalized_per_stage_for_display_only": True,
            "all_tangent_curves_share_global_row_scale": True,
            "transparent_background": True,
        },
        "component_files": component_files,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(base.with_suffix(".png"))


if __name__ == "__main__":
    main()
