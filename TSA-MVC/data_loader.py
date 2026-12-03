"""Feature loading for the TSA-MVC main-result protocol.

The training path loads only feature views. Labels are read by
``load_evaluation_labels`` after training has completed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None


LABEL_KEYS = ("Y", "label", "labels", "gt", "truth", "y", "truelabel")
META_KEYS = {
    "categories", "lenSmp", "feanames", "cateset", "class_meaning",
    "data_name", "view_meaning", "rand_num_test", "rand_num_train",
    "seedCV", "seedSynthetic3d8", "MissingStatus", "index", "feas",
    "coracites", "coracontent", "corainbound", "coraoutbound",
}


def _flatten_view_array(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 0:
        raise ValueError("A scalar cannot be used as a view.")
    if array.ndim == 1:
        return array.reshape(-1, 1)
    if array.ndim > 2:
        return array.reshape(array.shape[0], -1)
    return array


def _unwrap_object_scalar(array: np.ndarray) -> np.ndarray:
    current = np.asarray(array)
    while current.dtype == object and current.size == 1:
        current = np.asarray(current.reshape(-1)[0])
    return current


def _extract_labels(payload: dict[str, Any]) -> np.ndarray | None:
    for key in LABEL_KEYS:
        if key not in payload:
            continue
        raw = np.asarray(payload[key])
        if raw.dtype == object and raw.size > 1:
            raw = np.asarray(raw.reshape(-1)[0])
        return _unwrap_object_scalar(raw).reshape(-1)
    return None


def _extract_views(payload: dict[str, Any]) -> list[np.ndarray]:
    if "coracontent" in payload and "coracites" in payload and "corainbound" in payload:
        return [
            _flatten_view_array(np.asarray(payload["coracontent"])),
            _flatten_view_array(np.asarray(payload["coracites"])),
            _flatten_view_array(np.asarray(payload["corainbound"])),
        ]

    if "X" in payload:
        container = np.asarray(payload["X"])
        if container.dtype == object:
            return [_flatten_view_array(_unwrap_object_scalar(np.asarray(cell))) for cell in container.reshape(-1)]
        return [_flatten_view_array(container)]

    numbered = sorted(key for key in payload if key.startswith("X") and key[1:].isdigit())
    keys = numbered or [
        key for key in payload
        if key not in LABEL_KEYS and key not in META_KEYS and not key.startswith("__")
    ]
    views: list[np.ndarray] = []
    for key in keys:
        array = np.asarray(payload[key])
        if array.dtype == object and array.size > 1:
            views.extend(
                _flatten_view_array(_unwrap_object_scalar(np.asarray(cell)))
                for cell in array.reshape(-1)
            )
        elif array.ndim >= 2 and not (array.ndim == 2 and array.shape[0] <= 1):
            views.append(_flatten_view_array(array))
    return views


def _read_h5py_node(node: Any, handle: "h5py.File") -> Any:
    if isinstance(node, h5py.Dataset):
        data = node[()]
        if getattr(data, "dtype", None) == object:
            flat = data.reshape(-1)
            values = np.empty(flat.shape[0], dtype=object)
            for index, reference in enumerate(flat):
                values[index] = _read_h5py_node(handle[reference], handle)
            return values.reshape(data.shape)
        data = np.asarray(data)
        return data.T if data.ndim >= 2 else data
    if isinstance(node, h5py.Group):
        return {key: _read_h5py_node(value, handle) for key, value in node.items()}
    return node


def _load_mat_mapping(path: Path) -> dict[str, Any]:
    try:
        return sio.loadmat(path)
    except NotImplementedError:
        if h5py is None:
            raise
        with h5py.File(path, "r") as handle:
            return {key: _read_h5py_node(value, handle) for key, value in handle.items()}


def _orient_views(views: list[np.ndarray], expected_n_samples: int) -> list[np.ndarray]:
    oriented = []
    for index, view in enumerate(views, start=1):
        array = _flatten_view_array(view)
        if array.shape[0] == expected_n_samples:
            oriented.append(array)
        elif array.ndim == 2 and array.shape[1] == expected_n_samples:
            oriented.append(array.T)
        else:
            raise ValueError(
                f"View {index} has shape {array.shape}; expected {expected_n_samples} samples."
            )
    return oriented


def load_mat_views(
    data_path: str | Path,
    expected_n_samples: int,
    max_samples: int | None = None,
    seed: int | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Load and orient feature views without reading labels."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() == ".npz":
        payload = np.load(path, allow_pickle=False)
        keys = sorted(key for key in payload.files if key.startswith("view_"))
        if not keys:
            raise ValueError(f"Prepared dataset has no view arrays: {path}")
        views = [np.asarray(payload[key]) for key in keys]
    else:
        views = _extract_views(_load_mat_mapping(path))
    if not views:
        raise ValueError(f"Could not parse feature views from {path}")

    views = _orient_views(views, expected_n_samples)
    indices = np.arange(expected_n_samples, dtype=np.int64)
    if max_samples is not None and expected_n_samples > max_samples:
        generator = np.random.default_rng(seed)
        indices = generator.choice(expected_n_samples, max_samples, replace=False)
        views = [view[indices] for view in views]
    return views, indices


def load_evaluation_labels(
    data_path: str | Path,
    expected_n_samples: int,
    sample_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Read labels for post-training evaluation only."""
    path = Path(data_path)
    if path.suffix.lower() == ".npz":
        payload = np.load(path, allow_pickle=False)
        if "labels" not in payload:
            raise ValueError(f"Prepared dataset has no labels: {path}")
        labels = np.asarray(payload["labels"]).reshape(-1)
    else:
        labels = _extract_labels(_load_mat_mapping(path))
    if labels is None:
        raise ValueError(f"Evaluation labels are missing: {path}")
    if labels.shape[0] != expected_n_samples:
        raise ValueError("Evaluation label count does not match the fixed dataset metadata.")
    if sample_indices is not None:
        labels = labels[np.asarray(sample_indices, dtype=np.int64)]
    unique = np.unique(labels)
    mapping = {old: new for new, old in enumerate(unique)}
    return np.asarray([mapping[label] for label in labels], dtype=np.int64)


def apply_preprocess_profile(views: list[np.ndarray], data_path: str | Path) -> list[np.ndarray]:
    """The reported main-result protocol applies no dataset-specific profile."""
    return [np.asarray(view, dtype=np.float32) for view in views]


def should_apply_standardization(data_path: str | Path) -> bool:
    return True
