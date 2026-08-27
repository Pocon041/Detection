"""Resumably score every image path in a CSV manifest with frozen p4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from p4_detector import load_p4_detector


def read_log(path: Path) -> pd.DataFrame:
    rows = []
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("path"):
                    rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["path", "score_p4", "error"])
    return pd.DataFrame(rows).drop_duplicates("path", keep="last")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    if args.path_column not in manifest:
        raise ValueError(f"missing path column: {args.path_column}")
    manifest = manifest.rename(columns={args.path_column: "path"})
    manifest["path"] = manifest.path.map(lambda value: str(Path(str(value)).resolve()))
    manifest = manifest.drop_duplicates("path").reset_index(drop=True)
    if args.limit > 0:
        manifest = manifest.head(args.limit).copy()
    manifest.to_csv(args.output / "manifest.csv", index=False)

    log_path = args.output / "scores.jsonl"
    old = read_log(log_path)
    done = set(old.loc[old.error.fillna("").eq(""), "path"].astype(str))
    remaining = manifest[~manifest.path.isin(done)].to_dict("records")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    detector = load_p4_detector(device)
    with log_path.open("a", encoding="utf-8", buffering=1) as handle:
        for record in tqdm(remaining, desc="p4 manifest", unit="image"):
            row = {"path": str(record["path"])}
            try:
                row["score_p4"] = detector.score_path(row["path"], device)
                row["error"] = ""
            except Exception as error:
                row["score_p4"] = None
                row["error"] = f"{type(error).__name__}: {error}"[:500]
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    scored = read_log(log_path)
    output = manifest.merge(scored, on="path", how="left", validate="one_to_one")
    output.to_csv(args.output / "scores.csv", index=False)
    error = output.error.fillna("").ne("")
    audit = {
        "manifest_count": int(len(output)),
        "success_count": int((~error & output.score_p4.notna()).sum()),
        "error_count": int(error.sum()),
        "remaining_count": int(output.score_p4.isna().sum() - error.sum()),
        "threshold": detector.calibration.threshold,
    }
    (args.output / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

