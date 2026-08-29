"""Freeze a source-balanced threshold and audit held-out real scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.scores)
    required = {"score", "source", "role"}
    if not required.issubset(frame.columns):
        raise ValueError(f"scores require {sorted(required)}")
    if "label" in frame and not frame.label.astype(str).str.lower().eq("real").all():
        raise ValueError("real calibration contains non-real rows")
    fit = frame.role.astype(str).eq("fit")
    calibration = frame.role.astype(str).eq("calibration")
    heldout = frame.role.astype(str).eq("heldout")
    source_thresholds = {
        str(source): float(np.quantile(part.score, 0.95, method="higher"))
        for source, part in frame.loc[calibration].groupby("source", sort=True)
    }
    threshold = max(source_thresholds.values())
    source_fpr = {
        str(source): float((part.score >= threshold).mean())
        for source, part in frame.loc[heldout].groupby("source", sort=True)
    }
    values = frame.loc[fit, "score"].to_numpy(dtype=np.float64)
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)) + 1e-8)
    source_medians = {
        str(source): float(np.median(part.score))
        for source, part in frame.loc[fit].groupby("source", sort=True)
    }
    spread = (max(source_medians.values()) - min(source_medians.values())) / scale
    heldout_fpr = float((frame.loc[heldout, "score"] >= threshold).mean())
    numerical = {
        "finite_scores": bool(np.isfinite(frame.score.to_numpy()).all()),
        "max_normalization_error": float(frame.normalization_error.max()),
        "max_stationarity_error": float(frame.stationarity_error.max()),
    }
    gates = {
        "finite_scores": numerical["finite_scores"],
        "normalization_at_most_1e_12": numerical["max_normalization_error"] <= 1e-12,
        "stationarity_at_most_1e_12": numerical["max_stationarity_error"] <= 1e-12,
        "heldout_fpr_at_most_0_10": heldout_fpr <= 0.10,
        "each_source_fpr_at_most_0_20": max(source_fpr.values()) <= 0.20,
        "fit_source_spread_at_most_2_mad": spread <= 2.0,
    }
    report = {
        "status": "REAL_GATE_PASSED" if all(gates.values()) else "REAL_GATE_FAILED",
        "fit_fake_count": 0,
        "threshold_fake_count": 0,
        "threshold": threshold,
        "source_thresholds": source_thresholds,
        "heldout_fpr": heldout_fpr,
        "heldout_source_fpr": source_fpr,
        "fit_source_medians": source_medians,
        "fit_source_spread_mad": spread,
        "numerical": numerical,
        "gates": gates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
