"""Reproduce TSA-MVC main results for the available benchmark datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ONCE = ROOT / "scripts" / "run_once.py"
SUMMARIZE = ROOT / "scripts" / "summarize_main_results.py"


def load_settings() -> dict:
    return json.loads((ROOT / "configs" / "main_results.json").read_text(encoding="utf-8"))


def job_key(dataset: str, seed: int) -> str:
    return f"{dataset}:{seed}"


def completed_jobs(raw_path: Path) -> set[str]:
    if not raw_path.exists():
        return set()
    completed = set()
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "success":
            completed.add(row["job_key"])
    return completed


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(output_dir: Path, settings: dict) -> None:
    manifest = output_dir / "manifest.json"
    if manifest.exists():
        return
    tracked = [
        Path(__file__).resolve(),
        ROOT / "scripts" / "run_once.py",
        ROOT / "configs" / "main_results.json",
        ROOT / "TSA-MVC" / "train.py",
        ROOT / "TSA-MVC" / "models" / "etf.py",
        ROOT / "TSA-MVC" / "models" / "navigator.py",
        ROOT / "TSA-MVC" / "models" / "graph.py",
        ROOT / "TSA-MVC" / "losses" / "col_loss.py",
        ROOT / "TSA-MVC" / "utils" / "loader_ext.py",
    ]
    payload = {
        "protocol": "six-dataset TSA-MVC main results",
        "datasets": list(settings["datasets"]),
        "dataset_selection": "Configured files present in data/ at the start of each run",
        "seeds": settings["seeds"],
        "summary": "final epoch, mean and population standard deviation (ddof=0)",
        "code_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in tracked},
    }
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "reproduced_main")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    datasets = [
        name for name, spec in settings["datasets"].items()
        if (ROOT / "data" / spec["file_name"]).is_file()
    ]
    if not datasets:
        parser.error("No configured benchmark data files found in data/.")
    print(f"Datasets to run: {', '.join(datasets)}", flush=True)

    output_dir = args.output_dir.resolve()
    raw_path = output_dir / "main_raw.jsonl"
    summary_path = output_dir / "main_results_ddof0.csv"
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_manifest(output_dir, settings)
    completed = completed_jobs(raw_path)

    for dataset in datasets:
        for seed in settings["seeds"]:
            key = job_key(dataset, seed)
            if key in completed:
                print(f"SKIP {key}")
                continue
            command = [sys.executable, str(RUN_ONCE), "--dataset", dataset, "--seed", str(seed)]
            print("RUN", " ".join(command))
            if args.dry_run:
                continue
            completed_process = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            row = {
                "job_key": key,
                "dataset": dataset,
                "seed": int(seed),
                "status": "success" if completed_process.returncode == 0 else "failed",
                "returncode": completed_process.returncode,
            }
            for line in completed_process.stdout.splitlines():
                if line.startswith("FINAL_METRICS "):
                    row["metrics"] = json.loads(line.split(" ", 1)[1])
            with raw_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            if completed_process.returncode != 0:
                raise RuntimeError(f"Job failed: {key}\n{completed_process.stderr}")
            if "metrics" not in row:
                raise RuntimeError(f"Job did not emit final metrics: {key}")
            subprocess.run(
                [sys.executable, str(SUMMARIZE), "--raw", str(raw_path), "--output", str(summary_path)],
                cwd=ROOT,
                check=True,
            )

    if not args.dry_run and raw_path.exists():
        subprocess.run(
            [sys.executable, str(SUMMARIZE), "--raw", str(raw_path), "--output", str(summary_path)],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
