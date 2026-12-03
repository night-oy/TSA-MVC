from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from utils.mask import generate_missing_mask
from utils.random import set_seed

from data_loader import (
    apply_preprocess_profile,
    load_evaluation_labels as _load_evaluation_labels,
    load_mat_views,
    should_apply_standardization,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIRS = [
    ROOT_DIR / "data",
]
def _resolve_data_path(file_path: str | Path) -> Path:
    path = Path(file_path)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    for base_dir in DEFAULT_DATA_DIRS:
        candidate = base_dir / path.name
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Dataset not found: {file_path}")


def load_mat_data(
    file_path,
    expected_n_samples: int,
    max_samples=None,
    seed=None,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Load feature views only; labels are reserved for post-fit evaluation."""
    resolved_path = _resolve_data_path(file_path)
    x_list, sample_indices = load_mat_views(
        resolved_path,
        expected_n_samples=expected_n_samples,
        max_samples=max_samples,
        seed=seed,
    )
    print(f"Loaded {len(x_list)} label-free views with {x_list[0].shape[0]} samples from {resolved_path}")
    for index, data in enumerate(x_list, start=1):
        print(f"  View {index}: {tuple(data.shape)}")
    return x_list, sample_indices


def prepare_data(cfg):
    set_seed(cfg.seed)
    resolved_path = _resolve_data_path(cfg.data_path)
    is_prepared_npz = resolved_path.suffix.lower() == ".npz"
    expected_n_samples = getattr(cfg, "expected_n_samples", None)
    if expected_n_samples is None:
        raise ValueError(
            "cfg.expected_n_samples must be supplied as benchmark metadata; "
            "the training loader must not inspect labels for sample alignment."
        )
    x_list, sample_indices = load_mat_data(
        resolved_path,
        expected_n_samples=int(expected_n_samples),
        max_samples=cfg.max_samples,
        seed=cfg.seed,
    )
    if not is_prepared_npz:
        x_list = apply_preprocess_profile(x_list, data_path=cfg.data_path)

    n_samples = x_list[0].shape[0]
    n_views = len(x_list)

    if cfg.missing_rate > 0:
        missing_mask = generate_missing_mask(
            n_samples,
            n_views,
            cfg.missing_rate,
            ensure_one=cfg.ensure_one,
            seed=cfg.seed,
        )
    else:
        missing_mask = np.ones((n_samples, n_views), dtype=bool)

    for view_index in range(n_views):
        x_list[view_index][~missing_mask[:, view_index]] = 0.0

    if (not is_prepared_npz) and should_apply_standardization(cfg.data_path):
        for view_index in range(n_views):
            x = np.asarray(x_list[view_index], dtype=np.float32)
            mask = missing_mask[:, view_index]
            valid_x = x[mask]
            if len(valid_x) > 1:
                scaler = StandardScaler().fit(valid_x)
                normed = np.zeros_like(x, dtype=np.float32)
                normed[mask] = scaler.transform(valid_x).astype(np.float32)
                x_list[view_index] = normed
            else:
                x_list[view_index] = x
    else:
        x_list = [np.asarray(x, dtype=np.float32) for x in x_list]

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    x_tensors = [torch.FloatTensor(x).to(device) for x in x_list]
    missing_tensor = torch.BoolTensor(missing_mask).to(device)

    n_clusters = getattr(cfg, "n_clusters", None)
    if n_clusters is None:
        raise ValueError(
            "cfg.n_clusters must be supplied as task metadata; "
            "the training loader must not derive K from ground-truth labels."
        )

    evaluation_context = {
        "data_path": str(resolved_path),
        "expected_n_samples": int(expected_n_samples),
        "sample_indices": sample_indices,
    }
    return x_tensors, missing_tensor, int(n_clusters), evaluation_context


def load_evaluation_labels(evaluation_context: dict[str, Any], device: torch.device) -> torch.Tensor:
    """Read labels after fitting, using the feature-loader sample order."""
    labels = _load_evaluation_labels(
        evaluation_context["data_path"],
        expected_n_samples=int(evaluation_context["expected_n_samples"]),
        sample_indices=evaluation_context["sample_indices"],
    )
    return torch.LongTensor(labels).to(device)
