"""Utility functions for reproducibility and checkpointing."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return the best available torch device."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: Path) -> None:
    """Create a directory if it does not exist."""

    path.mkdir(parents=True, exist_ok=True)


def save_checkpoint(path: Path, state: Dict[str, Any]) -> None:
    """Save a model checkpoint."""

    ensure_dir(path.parent)
    torch.save(state, path)


def load_checkpoint(path: Path, map_location: torch.device | None = None) -> Dict[str, Any]:
    """Load a model checkpoint."""

    return torch.load(path, map_location=map_location)


def split_indices(
    n: int,
    ratios: Tuple[float, float, float],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices into train/val/test arrays."""

    if len(ratios) != 3:
        raise ValueError("split_ratios must have three values (train, val, test).")
    train_ratio, val_ratio, test_ratio = ratios
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError("split_ratios must sum to 1.0.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    train_end = int(train_ratio * n)
    val_end = train_end + int(val_ratio * n)
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    return train_idx, val_idx, test_idx


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    """Save a JSON file with indentation."""

    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def flatten_dict(prefix: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a nested dict for logging or saving."""

    flat: Dict[str, Any] = {}
    for key, value in data.items():
        label = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten_dict(label, value))
        else:
            flat[label] = value
    return flat

