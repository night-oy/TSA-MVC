"""Run one TSA-MVC main-result job with a fixed dataset configuration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "TSA-MVC"
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

import train


def load_settings() -> dict:
    return json.loads((ROOT / "configs" / "main_results.json").read_text(encoding="utf-8"))


def build_config(dataset: str, seed: int):
    settings = load_settings()
    try:
        spec = settings["datasets"][dataset]
    except KeyError as exc:
        available = ", ".join(settings["datasets"])
        raise ValueError(f"Unsupported dataset '{dataset}'. Available: {available}") from exc

    cfg = train.get_config(spec["profile"])
    cfg.seed = int(seed)
    cfg.data_path = str((ROOT / "data" / spec["file_name"]).resolve())
    cfg.n_clusters = int(spec["n_clusters"])
    cfg.expected_n_samples = int(spec["n_samples"])
    for key, value in spec["overrides"].items():
        setattr(cfg, key, value)
    cfg.batch_size = min(int(cfg.batch_size), int(cfg.expected_n_samples))
    cfg.k_graph = min(int(cfg.k_graph), int(cfg.expected_n_samples) - 1)
    return cfg, spec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--print-config", action="store_true", help="Print the effective configuration without training.")
    args = parser.parse_args()

    cfg, spec = build_config(args.dataset, args.seed)
    if args.print_config:
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "seed": int(args.seed),
                    "data_path": str(cfg.data_path),
                    "n_clusters": int(cfg.n_clusters),
                    "n_samples": int(cfg.expected_n_samples),
                    "feature_dim": int(cfg.feature_dim),
                    "encoder_hidden": list(cfg.encoder_hidden),
                    "batch_size": int(cfg.batch_size),
                    "k_graph": int(cfg.k_graph),
                    "tau_c": float(cfg.tau_c),
                    "tau2": float(cfg.tau2),
                    "alpha": float(cfg.alpha),
                    "lambda2": float(cfg.lambda2),
                    "epsilon": float(cfg.epsilon),
                },
                sort_keys=True,
            )
        )
        return
    _, _, _, metrics = train.train(dataset_name=args.dataset, seed=args.seed, config_obj=cfg)
    metrics.update(
        {
            "dataset": args.dataset,
            "seed": int(args.seed),
            "n_clusters": int(spec["n_clusters"]),
            "n_samples": int(spec["n_samples"]),
            "final_clustering_mode": "nearest_anchor",
        }
    )
    print("FINAL_METRICS " + json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
