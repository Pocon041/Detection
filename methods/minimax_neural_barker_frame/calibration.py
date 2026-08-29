"""Composite-real tail calibration and score aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analytic_bank import DEFAULT_BRANCHES


BRANCH_COLUMNS = tuple(f"U_BARKER_{branch.name}" for branch in DEFAULT_BRANCHES)
FINE_SCORE = "T_SCALE2_FIBRE_KSD_U"
ANALYTIC_SCORE = "T_P6_ANALYTIC_FISHER"
NEURAL_RAW = "U_MINIMAX_NEURAL_BARKER"
ANALYTIC_EVIDENCE = "T_P7_ANALYTIC_GROUP_EVIDENCE"
NEURAL_EVIDENCE = "T_P7_NEURAL_GROUP_EVIDENCE"
PRIMARY_SCORE = "T_P7_GROUP_FISHER"


def empirical_tail(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    return (1.0 + (reference[None] >= values[:, None]).sum(1)) / (
        len(reference) + 1.0
    )


def composite_tail(reference: pd.DataFrame, column: str,
                   values: np.ndarray) -> np.ndarray:
    tails = [
        empirical_tail(part[column].to_numpy(np.float64), values)
        for _, part in reference.groupby("source", sort=True)
    ]
    if not tails:
        raise ValueError("empty composite-real reference")
    return np.stack(tails, axis=1).max(1)


def attach_scores(frame: pd.DataFrame, reference: pd.DataFrame) -> None:
    analytic = np.zeros(len(frame), dtype=np.float64)
    for column in BRANCH_COLUMNS:
        analytic += -2.0 * np.log(composite_tail(
            reference, column, frame[column].to_numpy(np.float64)
        ))
    frame[ANALYTIC_SCORE] = analytic
    frame[ANALYTIC_EVIDENCE] = -2.0 * np.log(composite_tail(
        reference, ANALYTIC_SCORE, analytic
    ))
    frame[NEURAL_EVIDENCE] = -2.0 * np.log(composite_tail(
        reference, NEURAL_RAW, frame[NEURAL_RAW].to_numpy(np.float64)
    ))
    frame[PRIMARY_SCORE] = frame[ANALYTIC_EVIDENCE] + frame[NEURAL_EVIDENCE]


def source_threshold(frame: pd.DataFrame, column: str,
                     quantile: float = 0.95) -> tuple[float, dict[str, float]]:
    values = {
        str(source): float(np.quantile(
            part[column].to_numpy(np.float64), quantile, method="higher"
        ))
        for source, part in frame.groupby("source", sort=True)
    }
    if not values:
        raise ValueError("empty calibration frame")
    return max(values.values()), values


def fpr_report(frame: pd.DataFrame, column: str, threshold: float) -> dict:
    return {
        "total": float((frame[column] >= threshold).mean()),
        "by_source": {
            str(source): float((part[column] >= threshold).mean())
            for source, part in frame.groupby("source", sort=True)
        },
    }
