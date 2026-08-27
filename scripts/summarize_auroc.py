"""Compute p4 AUROC from a scored fake CSV and a scored real CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-scores", type=Path, required=True)
    parser.add_argument("--real-scores", type=Path, required=True)
    parser.add_argument("--fake-score-column", default="score_p4")
    parser.add_argument("--real-score-column", default="score_p4")
    parser.add_argument("--group-column", default="generator")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fake = pd.read_csv(args.fake_scores)
    real = pd.read_csv(args.real_scores)
    real_score = real[args.real_score_column].to_numpy(np.float64)

    def auc(values) -> float:
        values = np.asarray(values, dtype=np.float64)
        labels = np.r_[np.zeros(len(real_score)), np.ones(len(values))]
        return float(roc_auc_score(labels, np.r_[real_score, values]))

    report = {
        "real_count": int(len(real)),
        "fake_count": int(len(fake)),
        "pooled_auroc": auc(fake[args.fake_score_column]),
        "per_group": {},
    }
    for group, part in fake.groupby(args.group_column, sort=True):
        report["per_group"][str(group)] = {
            "fake_count": int(len(part)),
            "auroc": auc(part[args.fake_score_column]),
        }
    report["macro_auroc"] = float(np.mean([
        item["auroc"] for item in report["per_group"].values()
    ]))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

