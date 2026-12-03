"""Summarize TSA-MVC main-result records using population standard deviation."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def summarize(raw_path: Path, output_path: Path) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") == "success":
            grouped[record["dataset"]].append(record["metrics"])

    rows = []
    for dataset, records in sorted(grouped.items()):
        row = {"dataset": dataset, "num_seeds": len(records)}
        for label, field in (("acc", "final_acc"), ("nmi", "final_nmi"), ("ari", "final_ari")):
            values = np.asarray([float(record[field]) for record in records], dtype=float)
            row[f"{label}_mean"] = float(values.mean())
            row[f"{label}_std_ddof0"] = float(values.std(ddof=0))
        rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["dataset", "num_seeds"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.raw, args.output)


if __name__ == "__main__":
    main()
