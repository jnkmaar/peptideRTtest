"""Evaluation metrics and plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from peptide_rt.utils import ensure_dir


def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate predictions and targets from a loader."""

    model.eval()
    preds = []
    targets = []
    with torch.no_grad():
        for features, batch_targets in loader:
            features = features.to(device)
            outputs = model(features).cpu().numpy()
            preds.append(outputs)
            targets.append(batch_targets.numpy())

    return np.concatenate(preds), np.concatenate(targets)


def compute_metrics(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """Compute MSE and Pearson correlation."""

    mse = float(np.mean((preds - targets) ** 2))
    if preds.size < 2:
        pearson = float("nan")
    else:
        pearson = float(np.corrcoef(preds, targets)[0, 1])
    return {"mse": mse, "pearson": pearson}


def plot_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    path: Path,
    title: str = "Predicted vs True Retention Time",
) -> None:
    """Save a scatter plot of predictions vs targets."""

    ensure_dir(path.parent)
    plt.figure(figsize=(6, 6))
    plt.scatter(targets, preds, alpha=0.7, edgecolor="k")
    min_val = min(targets.min(), preds.min())
    max_val = max(targets.max(), preds.max())
    plt.plot([min_val, max_val], [min_val, max_val], "--", color="gray")
    plt.xlabel("True retention time")
    plt.ylabel("Predicted retention time")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

