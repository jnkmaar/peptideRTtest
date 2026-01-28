"""Training utilities for peptide retention time prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader

from peptide_rt.utils import save_checkpoint


@dataclass
class TrainingHistory:
    """Container for training metrics across epochs."""

    train_loss: List[float]
    val_loss: List[float]


def _epoch_step(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> float:
    """Run a single epoch over a data loader."""

    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_count = 0

    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)

        if is_train:
            optimizer.zero_grad()

        outputs = model(features)
        loss = criterion(outputs, targets)

        if is_train:
            loss.backward()
            optimizer.step()

        batch_size = features.size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size

    return total_loss / max(total_count, 1)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    checkpoint_path: Path,
) -> TrainingHistory:
    """Train a model with early stopping and best-checkpoint saving."""

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    best_val_loss = float("inf")
    epochs_without_improve = 0
    history = TrainingHistory(train_loss=[], val_loss=[])

    for epoch in range(1, epochs + 1):
        train_loss = _epoch_step(model, train_loader, criterion, optimizer, device)
        val_loss = _epoch_step(model, val_loader, criterion, None, device)

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improve = 0
            save_checkpoint(
                checkpoint_path,
                {
                    "model_state": model.state_dict(),
                    "val_loss": best_val_loss,
                    "epoch": epoch,
                },
            )
        else:
            epochs_without_improve += 1

        if epochs_without_improve >= patience:
            break

    return history

